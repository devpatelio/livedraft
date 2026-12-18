"""DFlash (block diffusion), matching vLLM's DFlash model.

A block at position s is [token s, mask x k] at positions s..s+k. It attends to the target's hidden states at positions
below s and to itself in both directions, and predicts tokens s+1..s+k at once. Trained with cross-entropy on up to
`blocks` random blocks per example. A draft only counts if those before it are accepted, so each position is weighted by the
drafter's own estimate of the chance of that.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .common import MLP, Batch, Example, Plan, RMSNorm, apply_rope, inv_freq, pad, target_tensor


class _Attention(nn.Module):
    def __init__(self, H, NH, NKV, D, eps):
        super().__init__()
        self.q_proj = nn.Linear(H, NH * D, bias=False)
        self.k_proj = nn.Linear(H, NKV * D, bias=False)
        self.v_proj = nn.Linear(H, NKV * D, bias=False)
        self.o_proj = nn.Linear(NH * D, H, bias=False)
        self.q_norm, self.k_norm = RMSNorm(D, eps), RMSNorm(D, eps)


class _Layer(nn.Module):
    def __init__(self, H, NH, NKV, D, inner, eps):
        super().__init__()
        self.self_attn, self.mlp = _Attention(H, NH, NKV, D, eps), MLP(H, inner)
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(H, eps), RMSNorm(H, eps)


class DFlash(nn.Module):
    blocks = 32

    def __init__(self, cfg: dict, aux_layers: int, k: int, mask_token: int):
        super().__init__()
        H, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.H, self.k, self.mask_token = H, k, mask_token
        self.lookahead = k + 1  # tokens after a piece that its last blocks still predict
        self.NH, self.NKV, self.D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.layers = nn.ModuleList(
            [_Layer(H, self.NH, self.NKV, self.D, cfg["intermediate_size"], eps) for _ in range(cfg["num_hidden_layers"])]
        )
        self.norm, self.hidden_norm = RMSNorm(H, eps), RMSNorm(H, eps)
        self.fc = nn.Linear(aux_layers * H, H, bias=False)
        self.register_buffer("inv_freq", inv_freq(self.D, cfg["rope_theta"]), persistent=False)

    @classmethod
    def from_checkpoint(cls, path, target_dir, k, device):
        from safetensors.torch import load_file

        conf = json.loads((Path(path) / "config.json").read_text())
        sd = load_file(str(Path(path) / "model.safetensors"))
        with torch.device("meta"):
            m = cls(conf, sd["fc.weight"].shape[1] // conf["hidden_size"], k, conf["dflash_config"]["mask_token_id"])
        m.to_empty(device="cpu")
        m.inv_freq.copy_(inv_freq(m.D, conf["rope_theta"]))
        m.load_state_dict(sd)
        m = m.to(device).float()
        embed, head = target_tensor(target_dir, "model.embed_tokens.weight").to(device), target_tensor(target_dir, "lm_head.weight")
        m.set_target(embed, embed if head is None else head.to(device))
        return m

    def set_target(self, embed, unembed):
        """The target's own embedding and output head. Not trained, and not part of the drafter's weights."""
        self.__dict__["embed"], self.__dict__["unembed"] = embed, unembed

    def trainable(self) -> dict[str, nn.Parameter]:
        return dict(self.named_parameters())

    focus = "uniform"

    def plan(self, ex: Example, rng) -> Plan:
        lo, hi = ex.prompt - 1 + ex.start, min(ex.prompt - 1 + ex.end, len(ex.ids) - 1)
        c = np.arange(lo, hi)
        starts = None
        if self.focus == "rejected" and ex.drafts is not None:
            # train where the served drafts were rejected, weighted by how many drafted tokens were lost; drafts cut by the answer's end do not count
            at, acc = ex.drafts
            lost = np.minimum(self.k, len(ex.ids) - 1 - at) - acc
            bad = (at >= lo) & (at < hi) & (lost > 0)
            if bad.any():
                w = lost[bad].astype(float)
                starts = np.sort(rng.choice(at[bad], min(self.blocks, int(bad.sum())), replace=False, p=w / w.sum()))
        if starts is None:
            starts = np.sort(rng.choice(c, min(self.blocks, len(c)), replace=False))
        return Plan(rows=int(starts[-1]), starts=starts)

    def _cross_entropy(self, h, t):
        return F.cross_entropy(F.linear(h, self.unembed).float(), t, reduction="none")

    def loss(self, b: Batch):
        """Summed weighted cross-entropy and the total weight."""
        dev, n, w, R = b.feats.device, len(b.rows), self.k + 1, self.NH // self.NKV
        M, A = max(len(s) for s in b.starts), max(b.rows)
        st = np.full((n, M), -1)
        for i, s in enumerate(b.starts):
            st[i, : len(s)] = s
        st = torch.as_tensor(st).to(dev)
        real, s0 = st >= 0, st.clamp(min=0)
        tok = torch.full((n, M, w), self.mask_token, device=dev)
        tok[:, :, 0] = b.ids[b.id_start[:, None] + s0]
        ctx = self.hidden_norm(self.fc(b.feats))
        x = self.embed[tok].view(n, M * w, self.H)
        pos = (s0[:, :, None] + torch.arange(w, device=dev)).view(-1)
        before = (torch.arange(A, device=dev)[None, None] < s0[:, :, None]).repeat_interleave(w, 1)
        own = torch.eye(M, dtype=torch.bool, device=dev).repeat_interleave(w, 0).repeat_interleave(w, 1)
        mask = torch.cat([before, own[None].expand(n, -1, -1)], -1)[:, None]
        for l in self.layers:
            t, z = l.self_attn, l.input_layernorm(x)

            def heads(proj, norm, y, k, p):
                return apply_rope(self.inv_freq, norm(proj(y).view(-1, k, self.D)), p)

            q = heads(t.q_proj, t.q_norm, z, self.NH, pos).view(n, M * w, self.NH, self.D)
            k = torch.cat([
                pad(n, A, b.row_of, b.row_pos, heads(t.k_proj, t.k_norm, ctx, self.NKV, b.row_pos)).to(q.dtype),
                heads(t.k_proj, t.k_norm, z, self.NKV, pos).view(n, M * w, self.NKV, self.D).to(q.dtype),
            ], 1)
            v = torch.cat([
                pad(n, A, b.row_of, b.row_pos, t.v_proj(ctx).view(-1, self.NKV, self.D)).to(q.dtype),
                t.v_proj(z).view(n, M * w, self.NKV, self.D).to(q.dtype),
            ], 1)
            k, v = (y.transpose(1, 2).repeat_interleave(R, 1) for y in (k, v))
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask)
            x = x + t.o_proj(o.transpose(1, 2).reshape(n, M * w, -1))
            x = x + l.mlp(l.post_attention_layernorm(x))
        x = self.norm(x).view(n, M, w, self.H)[:, :, 1:]
        want = s0[:, :, None] + 1 + torch.arange(self.k, device=dev)
        end = b.id_len[:, None, None]
        ids = b.ids[b.id_start[:, None, None] + torch.minimum(want, end - 1)]
        ok = (want < end) & real[:, :, None]
        ce = torch.cat([
            checkpoint(self._cross_entropy, h, t, use_reentrant=False)  # logits for a whole batch would take gigabytes
            for h, t in zip(x[ok].to(self.unembed.dtype).split(512), ids[ok].split(512))
        ])
        logp = torch.zeros(ok.shape, device=dev)
        logp[ok] = -ce.detach()
        weight = (logp.cumsum(-1) - logp).exp()[ok]
        return (ce * weight).sum(), float(weight.sum())
