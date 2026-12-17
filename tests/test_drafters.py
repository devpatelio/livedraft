"""The packed, batched losses must equal a slow version that drafts one position at a time."""

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from livedraft.drafters import DFlash, Eagle3
from livedraft.drafters.common import Example, apply_rope, collate

CFG = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=48,
           rms_norm_eps=1e-6, rope_theta=10000.0, vocab_size=50)


def example(drafter, width, L, prompt, start, end, seed):
    g = torch.Generator().manual_seed(seed)
    return Example(ids=torch.randint(0, 50, (L,), generator=g).numpy(), prompt=prompt, start=start, end=end,
                   feats=torch.randn(L, width, generator=g))


def attend(q, k, v, nh, nkv, d):
    """q [1, nh*d], k/v [n, nkv*d] already rotated."""
    q = q.view(1, nh, d).transpose(0, 1)
    k, v = (x.view(-1, nkv, d).transpose(0, 1).repeat_interleave(nh // nkv, 0) for x in (k, v))
    p = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), -1)
    return (p @ v).transpose(0, 1).reshape(1, -1)


def rot(m, x, heads, pos):
    return apply_rope(m.inv_freq, x.view(-1, heads, m.D), torch.as_tensor(pos)).reshape(x.shape)


def eagle_slow(m, ex):
    ids, L, a = torch.tensor(ex.ids), len(ex.ids), m.layers[0].self_attn
    t2d, tot, n = m.target_to_draft, 0.0, 0
    for p in range(ex.start, ex.end):
        anchor = ex.prompt - 2 + p  # reads features here; the first draft predicts token anchor + 2
        if anchor >= L - 1:
            break
        keys, vals, hid = [], [], None
        for s in range(1, m.steps + 1):
            if s == 1:
                at = torch.arange(anchor + 1)
                x, res = m.layer_input(ids[at + 1], m.fc(ex.feats[at]))
            else:
                at = torch.tensor([anchor + s - 1])
                x, res = m.layer_input(ids[min(anchor + s, L - 1)][None], hid)
            keys.append(rot(m, a.k_proj(x), m.NKV, at))
            vals.append(a.v_proj(x))
            q = rot(m, a.q_proj(x[-1:]), m.NH, at[-1:])
            hid = m.layer_output(res[-1:], attend(q, torch.cat(keys), torch.cat(vals), m.NH, m.NKV, m.D))
            t = anchor + s + 1
            if t < L and t2d[ids[t]] >= 0:
                tot = tot + F.cross_entropy(m.lm_head(m.norm(hid)), t2d[ids[t]][None])
                n += 1
    return tot, n


def dflash_slow(m, ex, starts):
    ids, L, k = torch.tensor(ex.ids), len(ex.ids), m.k
    tot, n = 0.0, 0.0
    for s in starts:
        x = m.embed[torch.tensor([ex.ids[s]] + [m.mask_token] * k)]
        ctx = m.hidden_norm(m.fc(ex.feats[:s]))
        pos = torch.arange(s, s + k + 1)
        for l in m.layers:
            t, z = l.self_attn, l.input_layernorm(x)
            kk = torch.cat([rot(m, t.k_norm(t.k_proj(y).view(-1, m.NKV, m.D)).reshape(len(y), -1), m.NKV, q)
                            for y, q in ((ctx, torch.arange(s)), (z, pos))])
            vv = torch.cat([t.v_proj(ctx), t.v_proj(z)])
            out = torch.cat([attend(rot(m, t.q_norm(t.q_proj(z[i:i + 1]).view(-1, m.NH, m.D)).reshape(1, -1), m.NH, pos[i:i + 1]),
                                    kk, vv, m.NH, m.NKV, m.D) for i in range(k + 1)])
            x = x + t.o_proj(out)
            x = x + l.mlp(l.post_attention_layernorm(x))
        x = m.norm(x)[1:]
        w = 1.0  # the chance that all drafts so far are accepted
        for i in range(k):
            if s + 1 + i < L:
                ce = F.cross_entropy(x[i:i + 1] @ m.unembed.T, ids[s + 1 + i][None])
                tot = tot + w * ce
                n += w
                w *= math.exp(-ce.item())
    return tot, n


def make(kind):
    torch.manual_seed(0)
    if kind == "eagle3":
        m = Eagle3(CFG, aux_layers=3, draft_vocab=20)
        m.set_vocab_map(torch.arange(20) * 2)  # draft id i is target id 2i, so odd tokens cannot be drafted
        with torch.no_grad():
            m.embed_tokens.weight.normal_()
        return m, 3 * 32
    m = DFlash({**CFG, "num_hidden_layers": 2, "block_size": 8}, aux_layers=2, k=4, mask_token=49)
    m.set_target(torch.randn(50, 32), torch.randn(50, 32))
    return m, 2 * 32


EXAMPLES = [(40, 10, 0, 16), (25, 5, 4, 20), (30, 8, 16, 22)]  # the last two run into the end of the sequence


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_packed_loss_and_gradients_match_the_slow_version(kind):
    m, width = make(kind)
    exs = [example(m, width, *e, seed=i) for i, e in enumerate(EXAMPLES)]
    plans = [m.plan(e, np.random.default_rng(i)) for i, e in enumerate(exs)]
    loss, n = m.loss(collate(exs, plans, "cpu"))
    loss.backward()
    fast = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    m.zero_grad()
    slow = [eagle_slow(m, e) if kind == "eagle3" else dflash_slow(m, e, p.starts) for e, p in zip(exs, plans)]
    total = sum(s[0] for s in slow)
    total.backward()
    assert n == pytest.approx(sum(s[1] for s in slow))
    assert loss.item() == pytest.approx(total.item(), rel=1e-5)
    assert fast.keys() == {k for k, p in m.named_parameters() if p.grad is not None}
    for k, p in m.named_parameters():
        if p.grad is not None:
            assert torch.allclose(fast[k], p.grad, rtol=1e-3, atol=1e-5), k


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_splitting_a_batch_does_not_change_the_loss(kind):
    m, width = make(kind)
    exs = [example(m, width, *e, seed=i) for i, e in enumerate(EXAMPLES)]
    plans = [m.plan(e, np.random.default_rng(i)) for i, e in enumerate(exs)]
    whole, _ = m.loss(collate(exs, plans, "cpu"))
    parts = sum(m.loss(collate([e], [p], "cpu"))[0] for e, p in zip(exs, plans))
    assert whole.item() == pytest.approx(parts.item(), rel=1e-5)


def test_eagle3_residual_is_the_normed_features_only_with_norm_before_residual():
    torch.manual_seed(0)
    tokens, hidden = torch.tensor([1, 2, 3]), torch.randn(3, 32) * 5
    for flag in (True, False):
        m = Eagle3(CFG, aux_layers=3, draft_vocab=20, norm_before_residual=flag)
        with torch.no_grad():
            m.layers[0].hidden_norm.weight.uniform_(0.5, 2)
        x, res = m.layer_input(tokens, hidden)
        normed = m.layers[0].hidden_norm(hidden)
        assert torch.equal(x[:, 32:], normed)  # the attention input is normed either way
        assert torch.equal(res, normed if flag else hidden)


def _save_eagle3(tmp_path, norm_before_residual):
    from safetensors.torch import save_file

    m = Eagle3(CFG, aux_layers=3, draft_vocab=20)
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    sd["d2t"] = torch.arange(20)  # draft id i is target id 2i
    layer = {**CFG, "num_hidden_layers": 1}
    conf = {"draft_vocab_size": 20, "transformer_layer_config": layer, "speculators_model_type": "eagle3"}
    if norm_before_residual is not None:
        conf["norm_before_residual"] = norm_before_residual
    d = tmp_path / "drafter"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(conf))
    save_file(sd, str(d / "model.safetensors"))
    t = tmp_path / "target"
    t.mkdir()
    save_file({"lm_head.weight": torch.randn(50, 32)}, str(t / "model.safetensors"))
    return d, t


@pytest.mark.parametrize("flag", [True, False, None])
def test_eagle3_checkpoint_sets_norm_before_residual_from_its_config(tmp_path, flag):
    d, t = _save_eagle3(tmp_path, flag)
    m = Eagle3.from_checkpoint(d, t, "cpu")
    assert m.norm_before_residual is (flag is not False)  # vLLM reads a missing flag in a speculators eagle3 config as True
