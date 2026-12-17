"""EAGLE-3 (speculators format, one Llama layer, with or without norm_before_residual), matching vLLM's llama_eagle3.

Draft step 1 at anchor position a reads the target's hidden states at a and token a+1, attends to all earlier positions,
and predicts token a+2. Step s reads its predecessor's output and token a+s, additionally attends to the anchor's own
earlier steps, and predicts token a+s+1. Trained with cross-entropy on `steps` teacher-forced steps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import MLP, Batch, Example, Plan, RMSNorm, apply_rope, inv_freq, pad, target_tensor


class _Attention(nn.Module):
    def __init__(self, H, NH, NKV, D):
        super().__init__()
        self.q_proj = nn.Linear(2 * H, NH * D, bias=False)
        self.k_proj = nn.Linear(2 * H, NKV * D, bias=False)
        self.v_proj = nn.Linear(2 * H, NKV * D, bias=False)
        self.o_proj = nn.Linear(NH * D, H, bias=False)


class _Layer(nn.Module):
    def __init__(self, H, NH, NKV, D, inner, eps):
        super().__init__()
        self.self_attn, self.mlp = _Attention(H, NH, NKV, D), MLP(H, inner)
        self.input_layernorm, self.hidden_norm = RMSNorm(H, eps), RMSNorm(H, eps)
        self.post_attention_layernorm = RMSNorm(H, eps)


class Eagle3(nn.Module):
    steps = 3
    target_head = None  # the target's output layer: where rows for new words come from
    lookahead = steps + 1  # tokens after a piece that its last drafts still predict

    def __init__(self, cfg: dict, aux_layers: int, draft_vocab: int, norm_before_residual: bool = True):
        super().__init__()
        self.norm_before_residual = norm_before_residual  # residual = normed features (speculators) or raw ones (EAGLE-3)
        H, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.NH, self.NKV, self.D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], H).requires_grad_(False)
        self.fc = nn.Linear(aux_layers * H, H, bias=False)
        self.layers = nn.ModuleList([_Layer(H, self.NH, self.NKV, self.D, cfg["intermediate_size"], eps)])
        self.norm, self.lm_head = RMSNorm(H, eps), nn.Linear(H, draft_vocab, bias=False)
        self.register_buffer("target_to_draft", torch.full((cfg["vocab_size"],), -1), persistent=False)
        self.register_buffer("words", torch.zeros(draft_vocab, dtype=torch.long), persistent=False)  # of each output row
        self.register_buffer("inv_freq", inv_freq(self.D, cfg["rope_theta"]), persistent=False)

    @classmethod
    def from_checkpoint(cls, path, target_dir, device):
        from safetensors.torch import load_file

        conf = json.loads((Path(path) / "config.json").read_text())
        layer = conf.get("transformer_layer_config")
        if layer is None or layer["num_hidden_layers"] != 1:
            raise ValueError("only one-layer EAGLE-3 checkpoints in the speculators format are supported")
        sd = load_file(str(Path(path) / "model.safetensors"))
        offsets = sd.pop("d2t")
        sd.pop("t2d", None)
        with torch.device("meta"):
            m = cls(layer, sd["fc.weight"].shape[1] // layer["hidden_size"], conf["draft_vocab_size"],
                    bool(conf.get("norm_before_residual", True)))  # vLLM's default for speculators eagle3
        m.to_empty(device="cpu")
        m.inv_freq.copy_(inv_freq(m.D, layer["rope_theta"]))
        m.load_state_dict(sd)
        m.set_vocab_map(torch.arange(len(offsets)) + offsets)
        embed = m.embed_tokens.weight.data.bfloat16()
        m = m.to(device).float()
        m.embed_tokens.weight.data = embed.to(device)
        head = target_tensor(target_dir, "lm_head.weight")
        m.target_head = target_tensor(target_dir, "model.embed_tokens.weight") if head is None else head
        return m

    def set_vocab_map(self, target_ids):
        target_ids = torch.as_tensor(target_ids).to(self.words.device)
        self.words.copy_(target_ids)
        self.target_to_draft.fill_(-1)
        self.target_to_draft[target_ids] = torch.arange(len(target_ids), device=target_ids.device)

    @torch.no_grad()
    def swap(self, pairs, rows, opt) -> None:
        """Let output rows stand for other words: `pairs` of (row, word), and the weights those rows start from."""
        at, words = torch.tensor(pairs, device=self.words.device).T
        self.target_to_draft[self.words[at]] = -1
        self.words[at] = words
        self.target_to_draft[words] = at
        head = self.lm_head.weight
        head[at] = rows.to(head)
        for x in opt.state.get(head, {}).values():
            if torch.is_tensor(x) and x.shape == head.shape:
                x[at] = 0

    def trainable(self) -> dict[str, nn.Parameter]:
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    def plan(self, ex: Example, rng) -> Plan:
        lo, hi = ex.prompt - 2 + ex.start, min(ex.prompt - 2 + ex.end, len(ex.ids) - 1)
        return Plan(rows=hi, starts=np.arange(lo, hi))

    def layer_input(self, tokens, hidden):
        l = self.layers[0]
        h = l.hidden_norm(hidden)
        return torch.cat([l.input_layernorm(self.embed_tokens(tokens).to(h.dtype)), h], -1), h if self.norm_before_residual else hidden

    def layer_output(self, residual, attended):
        l = self.layers[0]
        h = residual + l.self_attn.o_proj(attended)
        return h + l.mlp(l.post_attention_layernorm(h))

    def loss(self, b: Batch):
        """Summed cross-entropy and the number of tokens it is over."""
        att, dev, n = self.layers[0].self_attn, b.feats.device, len(b.rows)
        counts = [len(s) for s in b.starts]
        A, C = max(b.rows), max(counts)
        to = lambda x: torch.as_tensor(x).to(dev)
        at = to(np.concatenate(b.starts))  # anchor positions, packed
        ex = to(np.repeat(np.arange(n), counts))
        col = to(np.concatenate([np.arange(c) for c in counts]))
        ids0, end = b.id_start[ex], b.id_len[ex]

        def kv(x, pos):
            k = apply_rope(self.inv_freq, att.k_proj(x).view(-1, self.NKV, self.D), pos)
            return k, att.v_proj(x).view(-1, self.NKV, self.D)

        x, res = self.layer_input(b.ids[b.id_start[b.row_of] + b.row_pos + 1], self.fc(b.feats))
        keys, vals = ([pad(n, A, b.row_of, b.row_pos, t)] for t in kv(x, b.row_pos))
        row = to(np.cumsum([0] + b.rows[:-1]))[ex] + at
        x, res = x[row], res[row]

        anchor = torch.full((n, C), -1, device=dev).index_put((ex, col), at)
        mask = torch.arange(A, device=dev)[None, None] <= anchor[:, :, None]
        mask[:, :, 0] |= anchor < 0  # padding rows must attend to something
        own = torch.eye(C, dtype=torch.bool, device=dev)[None].expand(n, C, C)
        total, count = 0.0, 0
        for s in range(1, self.steps + 1):
            if s > 1:
                x, res = self.layer_input(b.ids[ids0 + torch.minimum(at + s, end - 1)], hid)
                for acc, t in zip((keys, vals), kv(x, at + s - 1)):
                    acc.append(pad(n, C, ex, col, t))
            q = pad(n, C, ex, col, apply_rope(self.inv_freq, att.q_proj(x).view(-1, self.NH, self.D), at + s - 1))
            k, v = (torch.cat(t, 1).transpose(1, 2).repeat_interleave(self.NH // self.NKV, 1).to(q.dtype) for t in (keys, vals))
            m = torch.cat([mask] + [own] * (s - 1), -1)[:, None]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=m).transpose(1, 2)
            hid = self.layer_output(res, o[ex, col].reshape(len(at), -1))
            t = at + s + 1
            want = self.target_to_draft[b.ids[ids0 + torch.minimum(t, end - 1)]]
            ok = ((t < end) & (want >= 0)).nonzero()[:, 0]
            total = total + F.cross_entropy(self.lm_head(self.norm(hid[ok])).float(), want[ok], reduction="sum")
            count += len(ok)
        return total, count
