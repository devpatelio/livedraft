"""Benchmark Runner 2: Novel Multi-LoRA DFlash Trainer & Architecture Suite.

Supports 3 exact benchmarks on /dev/shm/dev_patel_pool/feats5/:
  - pooled16 : 16 public adapters (matches dpart.py: all=1049M 28.3GiB +23.5%, fc_attn=294M 19.2GiB +21.1%)
  - hard10   : 10 diverse targets (5 style: json,chinese,french,pirate,terse + 5 public: remora,torch,medical,codegrpo,thinking) at B=40 or B=4
  - shift    : Exact paper Table 1 5-stage online shifting stream (chat1->math->code->style4->chat2, K=7, starts from once_dflash_k7)

Usage:
  python bench_dflash_novel.py <mode> <arm> <seed> [--bs 40] [--lr 1e-4] [--ep 3] [--max-test 128]

Arms:
  frozen | baseline_full | moe_frozen_attn | moe_frozen_all | moe_frozen_r32 |
  moe_slowtrunk | mask_anchor | future_align | margin_reach | agem_bandit |
  combo_light | combo_full
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from novel_modules import (
    BanditReplay,
    DFlashMaskAnchorInjector,
    FeatureRoutedLoRALinear,
    FeatureRouter,
    SharedPlusRoutedLoRALinear,
    SubspaceProtoRouter,
    apply_agem_projection,
    top1_margin_loss,
)

W = "/dev/shm/dev_patel_pool/"
HUB = "/mnt/work/dev_patel/lora_research/hf/hub/"
CK_PUB = glob.glob(HUB + "models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/")[0] + "model.safetensors"
CK_ONCE = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/once_dflash_k7/model.safetensors"
BASE = glob.glob(HUB + "models--Qwen--Qwen3-8B/snapshots/*/")[0]
OUT_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/out")
TSV_PATH = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/results.tsv")
OUT_DIR.mkdir(parents=True, exist_ok=True)

H, NH, NKV, D, I, NL, MASK = 4096, 32, 8, 128, 12288, 5, 151669

PUBLIC_16 = [
    "remora", "torch", "medical", "thinking", "esgpt", "reasongen", "worker", "inquirer",
    "homeomix", "homeopure", "tmf", "codegrpo", "magicoder", "ifollow", "threads", "thinksafe",
]
HALF0 = ["remora", "medical", "esgpt", "homeomix", "homeopure", "magicoder", "worker", "thinksafe"]
HARD_10 = ["remora", "torch", "medical", "codegrpo", "thinking", "json", "chinese", "french", "pirate", "terse"]
STY_4 = ["json", "chinese", "french", "pirate"]

torch.backends.cuda.enable_cudnn_sdp(False)
POOL = ThreadPoolExecutor(8)


def tau_from_acc(acc: np.ndarray) -> tuple[int, int]:
    n = len(acc)
    pos = 0
    steps = 0
    while pos < n:
        pos += int(acc[pos]) + 1
        steps += 1
    return n, steps


OOD_ARMS = ("protospec_ood", "protospec_ood_hi", "protospec_full_ood", "light_routed", "light_routed_anchor")


class PlainLoRALinear(nn.Module):
    """Frozen linear layer plus one ordinary LoRA (scale 1). Merging it into the weight is exact up to bf16 rounding."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.shared_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.shared_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.shared_A, a=math.sqrt(5))

    def merged(self) -> torch.Tensor:
        return self.base.weight.detach().float() + self.shared_B.detach().float() @ self.shared_A.detach().float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        return out + F.linear(F.linear(x, self.shared_A.to(x.dtype)), self.shared_B.to(x.dtype)).to(out.dtype)


class RMS(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight.float()).to(x.dtype)


class Att(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(H, NH * D, bias=False)
        self.k_proj = nn.Linear(H, NKV * D, bias=False)
        self.v_proj = nn.Linear(H, NKV * D, bias=False)
        self.o_proj = nn.Linear(NH * D, H, bias=False)
        self.q_norm = RMS(D)
        self.k_norm = RMS(D)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Att()
        self.mlp = MLP()
        self.input_layernorm = RMS(H)
        self.post_attention_layernorm = RMS(H)


class NovelDFlash(nn.Module):
    def __init__(
        self,
        ckpt_path: str = CK_PUB,
        moe_mode: str = "none",  # none | attn | all | r32 | slowtrunk
        num_experts: int = 8,
        use_mask_anchor: bool = False,
        use_future_align: bool = False,
        device: str = "cuda",
        load_base_emb: bool = True,
        lora_rank: int = 0,  # moe_mode "plain": rank of fc and attention; the MLP gets half
    ):
        super().__init__()
        self.moe_mode = moe_mode
        self.use_mask_anchor = use_mask_anchor
        self.use_future_align = use_future_align

        self.layers = nn.ModuleList([Layer() for _ in range(NL)])
        self.norm = RMS(H)
        self.hidden_norm = RMS(H)
        self.fc = nn.Linear(5 * H, H, bias=False)

        self.load_state_dict(load_file(ckpt_path), strict=True)

        self.router: FeatureRouter | None = None
        self.mask_anchor: DFlashMaskAnchorInjector | None = None
        self.align_proj: nn.Linear | None = None

        freeze_trunk = moe_mode in ("attn", "all", "r32", "proto_frozen", "proto_fast", "plain")
        if moe_mode == "plain":
            for p in self.parameters():
                p.requires_grad_(False)
            self.fc = PlainLoRALinear(self.fc, lora_rank)
            for layer in self.layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(layer.self_attn, name, PlainLoRALinear(getattr(layer.self_attn, name), lora_rank))
                for name in ("gate_proj", "up_proj", "down_proj"):
                    setattr(layer.mlp, name, PlainLoRALinear(getattr(layer.mlp, name), lora_rank // 2))
        elif moe_mode in ("proto_frozen", "proto_fast", "proto_full"):
            E = 12
            self.router = SubspaceProtoRouter(2 * H, num_experts=E, top_k=2, temperature=0.08, ema_lr=0.02, pca_dim=0)
            if freeze_trunk:
                for p in self.parameters():
                    p.requires_grad_(False)
            r_as = 16 if freeze_trunk else 8
            r_ae = 16
            r_ms = 8 if freeze_trunk else 4
            r_me = 8
            self.fc = SharedPlusRoutedLoRALinear(
                self.fc, num_experts=E, r_shared=r_as, r_expert=r_ae,
                alpha_shared=float(r_as), alpha_expert=float(r_ae), freeze_base=freeze_trunk,
            )
            for layer in self.layers:
                att = layer.self_attn
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(att, name, SharedPlusRoutedLoRALinear(
                        getattr(att, name), num_experts=E, r_shared=r_as, r_expert=r_ae,
                        alpha_shared=float(r_as), alpha_expert=float(r_ae), freeze_base=freeze_trunk,
                    ))
                mlp = layer.mlp
                for name in ("gate_proj", "up_proj", "down_proj"):
                    setattr(mlp, name, SharedPlusRoutedLoRALinear(
                        getattr(mlp, name), num_experts=E, r_shared=r_ms, r_expert=r_me,
                        alpha_shared=float(r_ms), alpha_expert=float(r_me), freeze_base=freeze_trunk,
                    ))
        elif moe_mode != "none":
            # Route on late-layer target features [L25; L33] (dim 2*H) where Track 1 proved 100% tenant sensitivity lives!
            self.router = FeatureRouter(2 * H, num_experts=num_experts, hidden_dim=128)
            if freeze_trunk:
                for p in self.parameters():
                    p.requires_grad_(False)
                for p in self.router.parameters():
                    p.requires_grad_(True)
            r_attn = 32 if moe_mode == "r32" else 16
            self.fc = FeatureRoutedLoRALinear(self.fc, num_experts=num_experts, rank=r_attn, alpha=2.0 * r_attn, freeze_base=freeze_trunk)
            for layer in self.layers:
                att = layer.self_attn
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(att, name, FeatureRoutedLoRALinear(getattr(att, name), num_experts=num_experts, rank=r_attn, alpha=2.0 * r_attn, freeze_base=freeze_trunk))
                if moe_mode in ("all", "slowtrunk"):
                    mlp = layer.mlp
                    r_mlp = 8
                    for name in ("gate_proj", "up_proj", "down_proj"):
                        setattr(mlp, name, FeatureRoutedLoRALinear(getattr(mlp, name), num_experts=num_experts, rank=r_mlp, alpha=2.0 * r_mlp, freeze_base=freeze_trunk))

        if use_mask_anchor:
            self.mask_anchor = DFlashMaskAnchorInjector(2 * H, H, max_k=16, rank=64)

        if use_future_align:
            # Lightweight linear head mapping final draft hidden state -> target ctx subspace (zero serving cost!)
            self.align_proj = nn.Linear(H, H, bias=False)
            nn.init.eye_(self.align_proj.weight)

        self.register_buffer("inv", 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D)), persistent=False)

        if device != "cpu":
            self.to(device)
            if freeze_trunk:
                for p in self.parameters():
                    if not p.requires_grad:
                        p.data = p.data.bfloat16()
                    else:
                        p.data = p.data.float()
            else:
                self.float()
            if load_base_emb:
                ix = json.loads(Path(BASE + "model.safetensors.index.json").read_text())["weight_map"]
                g = lambda k: safe_open(BASE + ix[k], "pt", device=device).get_tensor(k).bfloat16()
                self.E = [g("model.embed_tokens.weight")]
                self.U = [g("lm_head.weight")]

    def _lin(self, mod: nn.Module, x: torch.Tensor, gates: torch.Tensor | None) -> torch.Tensor:
        if isinstance(mod, (FeatureRoutedLoRALinear, SharedPlusRoutedLoRALinear)):
            return mod(x, gates)
        return mod(x)

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        f = pos.float()[..., None] * self.inv
        e = torch.cat([f, f], -1)[:, :, None]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return x * e.cos().to(x.dtype) + torch.cat([-b, a], -1) * e.sin().to(x.dtype)

    def blocks(self, seqs, starts, k: int, need_ctx: bool = False):
        device = self.inv.device
        B = len(seqs)
        Ls = [len(x[0]) for x in seqs]
        A = max(Ls)
        Ms = [len(x) for x in starts]
        M = max(Ms)
        b = k + 1

        h_cat = torch.cat([x[1] for x in seqs])
        if device.type == "cuda":
            h_cat = h_cat.pin_memory().to(device, non_blocking=True)
        else:
            h_cat = h_cat.to(device)
        h = h_cat.view(torch.bfloat16)  # [sum L, 5*H]

        bi = torch.from_numpy(np.repeat(np.arange(B), Ls)).to(device)
        pi = torch.from_numpy(np.concatenate([np.arange(l) for l in Ls])).to(device)
        ids = torch.full((B, A + b + 1), -1, dtype=torch.long)
        for i, x in enumerate(seqs):
            ids[i, : Ls[i]] = x[0]
        st = torch.full((B, M), -1, dtype=torch.long)
        for i, x in enumerate(starts):
            st[i, : Ms[i]] = torch.from_numpy(x)
        ids, st = ids.to(device), st.to(device)
        ok = st >= 0
        s0 = st.clamp(min=0)
        # STRICT CAUSALITY: when drafting block at s0 (known token ids[s0], predicting ids[s0+1..s0+k]),
        # target has ONLY processed tokens 0..s0-1 (mc = apos < s0). Anchor features MUST come from s0 - 1!
        s_causal = (s0 - 1).clamp(min=0)

        # Late-layer target features [L25; L33] in full [B, A, 2*H] if needed by router or mask_anchor
        bal_loss = torch.zeros((), device=device, dtype=torch.float32)
        g_flat = g_ctx = g_blk = None
        h_late_grid = None
        if self.router is not None or self.mask_anchor is not None:
            h_late_flat = h[:, 3 * H : 5 * H]  # [sum L, 2*H]
            h_late_grid = torch.zeros(B, A, 2 * H, device=device, dtype=torch.bfloat16)
            h_late_grid.index_put_((bi, pi), h_late_flat)

        if self.router is not None:
            if isinstance(self.router, SubspaceProtoRouter):
                # Strictly causal OUTPUT-ONLY running mean of [L25; L33] (88% unsupervised purity, ZERO prompt dilution!)
                P_arr = torch.tensor([x[2] for x in seqs], device=device, dtype=torch.long)  # [B]
                apos_r = torch.arange(A, device=device)[None, :]  # [1, A]
                is_out = apos_r >= (P_arr[:, None] - 1).clamp(min=0)  # [B, A]
                out_csum = (h_late_grid.float() * is_out[:, :, None].float()).cumsum(dim=1)
                out_cnt = is_out.float().cumsum(dim=1).clamp(min=1.0)[:, :, None]
                g_ctx, bal_loss = self.router(out_csum / out_cnt)  # [B, A, E]
                # Prompt positions before P-1 use zero specialist gates (pure frozen trunk + shared expert!)
                g_ctx = g_ctx * is_out[:, :, None].float()
            else:
                # Causal running prefix mean of [L25; L33] per sequence for rock-solid zero-ID tenant routing!
                csum = h_late_grid.float().cumsum(dim=1)
                denom = torch.arange(1, A + 1, device=device, dtype=torch.float32)[None, :, None]
                h_late_smooth = csum / denom  # [B, A, 2*H]
                g_ctx, bal_loss = self.router(h_late_smooth)  # [B, A, E]
            g_flat = g_ctx[bi, pi]  # [sum L, E]
            # Strictly causal anchor routing gate at s0 - 1 for each block's b tokens
            g_anc = g_ctx.gather(1, s_causal[:, :, None].expand(B, M, g_ctx.shape[-1]))  # [B, M, E]
            g_blk = g_anc.repeat_interleave(b, dim=1)  # [B, M*b, E]

        fc_out = self.hidden_norm(self._lin(self.fc, h, g_flat)).bfloat16()
        ctx = torch.zeros(B, A, H, device=device, dtype=torch.bfloat16).index_put((bi, pi), fc_out)

        tok = torch.full((B, M, b), MASK, device=device, dtype=torch.long)
        tok[:, :, 0] = ids.gather(1, s0).clamp(min=0)
        x = self.E[0][tok]  # [B, M, b, H]

        if self.mask_anchor is not None and h_late_grid is not None:
            h_anc = h_late_grid.gather(1, s_causal[:, :, None].expand(B, M, 2 * H))  # [B, M, 2*H]
            delta = self.mask_anchor(h_anc, k).to(x.dtype)  # [B, M, k, H]
            x = torch.cat([x[:, :, :1], x[:, :, 1:] + delta], dim=2)

        x = x.view(B, M * b, H)
        pos = (s0[:, :, None] + torch.arange(b, device=device)).view(B, M * b)
        apos = torch.arange(A, device=device)[None].expand(B, A)
        mc = (apos[:, None, :] < s0[:, :, None]).repeat_interleave(b, 1)
        own = torch.eye(M, dtype=torch.bool, device=device).repeat_interleave(b, 0).repeat_interleave(b, 1)[None].expand(B, M * b, M * b)
        mask = torch.cat([mc, own], -1)[:, None]
        R = NH // NKV

        for l in self.layers:
            t = l.self_attn
            z = l.input_layernorm(x)
            q = self.rope(t.q_norm(self._lin(t.q_proj, z, g_blk).view(B, M * b, NH, D)), pos)
            k_ctx = self.rope(t.k_norm(self._lin(t.k_proj, ctx, g_ctx).view(B, A, NKV, D)), apos)
            k_blk = self.rope(t.k_norm(self._lin(t.k_proj, z, g_blk).view(B, M * b, NKV, D)), pos)
            kk = torch.cat([k_ctx, k_blk], 1)
            v = torch.cat([self._lin(t.v_proj, ctx, g_ctx), self._lin(t.v_proj, z, g_blk)], 1).view(B, A + M * b, NKV, D)
            kk, v = [y.transpose(1, 2).repeat_interleave(R, 1).to(q.dtype) for y in (kk, v)]
            attn_o = F.scaled_dot_product_attention(q.transpose(1, 2), kk, v, attn_mask=mask).transpose(1, 2).reshape(B, M * b, NH * D)
            x = x + self._lin(t.o_proj, attn_o, g_blk)
            zm = l.post_attention_layernorm(x)
            mlp_o = self._lin(l.mlp.down_proj, F.silu(self._lin(l.mlp.gate_proj, zm, g_blk)) * self._lin(l.mlp.up_proj, zm, g_blk), g_blk)
            x = x + mlp_o

        x_out = self.norm(x).view(B, M, b, H)[:, :, 1:][ok]
        tp = s0[:, :, None] + 1 + torch.arange(k, device=device)
        tg = ids.gather(1, tp.view(B, -1)).view(B, M, k)[ok]

        fut_ctx = None
        if need_ctx:
            tp_clamped = tp.clamp(max=A - 1)
            fut_valid = (tp < A)
            fut_g = ctx.detach().gather(1, tp_clamped.view(B, -1, 1).expand(B, M * k, H)).view(B, M, k, H)
            fut_ctx = (fut_g[ok], fut_valid[ok])
        return x_out, tg, bal_loss, fut_ctx

    def compute_loss(
        self,
        seqs,
        starts,
        k: int = 7,
        gamma: float = 4.0,
        reach: bool = False,
        margin_w: float = 0.0,
        align_w: float = 0.0,
        bal_w: float = 0.02,
    ) -> tuple[torch.Tensor, float]:
        x, t, bal_loss, fut_ctx = self.blocks(seqs, starts, k, need_ctx=(align_w > 0.0 and self.align_proj is not None))
        v = t >= 0
        if not v.any():
            return x.new_tensor(0.0, dtype=torch.float32), 0.0

        logits = F.linear(x[v].to(torch.bfloat16), self.U[0]).float()
        ce = F.cross_entropy(logits, t[v], reduction="none")
        if reach:
            logp = torch.zeros(t.shape, device=x.device, dtype=torch.float32)
            logp[v] = -ce.detach()
            w = (logp.cumsum(-1) - logp).exp()
        else:
            w = torch.exp(-torch.arange(k, device=x.device) / gamma).expand(t.shape)
        w_sum = float(w[v].sum().item())
        tot = (ce * w[v]).sum()

        if margin_w > 0.0:
            tot = tot + margin_w * w_sum * top1_margin_loss(logits, t[v], margin=1.0, weight=w[v])

        if align_w > 0.0 and self.align_proj is not None and fut_ctx is not None:
            f_tgt, f_ok = fut_ctx
            fv = v & f_ok
            if fv.any():
                pred_c = F.normalize(self.align_proj(x[fv].float()), dim=-1)
                targ_c = F.normalize(f_tgt[fv].float(), dim=-1)
                al = ((1.0 - (pred_c * targ_c).sum(-1)) * w[fv]).sum()
                tot = tot + align_w * al

        if bal_w > 0.0 and self.router is not None:
            tot = tot + bal_w * w_sum * bal_loss
        return tot, w_sum

    @torch.no_grad()
    def acc(self, seq, k: int = 7, chunk: int = 64) -> np.ndarray:
        ids, h, P = seq
        out = []
        c = np.arange(P - 1, len(ids) - 1)
        for i in range(0, len(c), chunk):
            x, t, _, _ = self.blocks([seq], [c[i : i + chunk]], k)
            pr = F.linear(x.to(torch.bfloat16), self.U[0]).argmax(-1)
            out.append(((pr == t) & (t >= 0)).long().cumprod(1).sum(1).cpu())
        return torch.cat(out).numpy()


META, MM = {}, {}


def load_feat(n: str):
    if n not in META:
        META[n] = json.loads(Path(W + f"feats5/{n}.json").read_text())
        MM[n] = np.memmap(W + f"feats5/{n}.bin", dtype=np.uint16, mode="r", shape=(META[n]["ntok"], 5 * H))
    return META[n]


def fetch_seq(item):
    n, part, j = item
    s = load_feat(n)[part][j]
    return (
        torch.tensor(s["ids"], dtype=torch.long),
        torch.from_numpy(np.array(MM[n][s["off"] : s["off"] + s["L"]]).view(np.int16)),
        s["P"],
    )


def log_tsv(row: dict):
    header = "timestamp\tbench\tarm\tseed\tbs\tlr\tparams_m\tpeak_gib\ts_per_step\tgeomean_tau\tper_target_summary\tnote\n"
    if not TSV_PATH.exists():
        TSV_PATH.write_text(header)
    line = "\t".join(str(row[k]) for k in header.strip().split("\t")) + "\n"
    with open(TSV_PATH, "a") as f:
        f.write(line)


def build_model_and_cfg(arm: str, ckpt_path: str, device: str):
    moe_mode = "none"
    if arm in ("moe_frozen_attn",):
        moe_mode = "attn"
    elif arm in ("moe_frozen_all", "combo_light"):
        moe_mode = "all"
    elif arm in ("moe_frozen_r32",):
        moe_mode = "r32"
    elif arm in ("moe_slowtrunk",):
        moe_mode = "slowtrunk"
    elif arm in ("protospec_frozen",):
        moe_mode = "proto_frozen"
    elif arm in ("protospec_fast", "protospec_ood", "protospec_ood_hi"):
        moe_mode = "proto_fast"
    elif arm in ("protospec_full", "protospec_full_ood"):
        moe_mode = "proto_full"
    elif arm in ("light_routed", "light_routed_anchor"):  # ProtoSpec without the mask anchor, which vLLM does not serve
        moe_mode = "proto_fast"
    elif arm.startswith("light_lora_r"):
        moe_mode = "plain"

    use_mask_anchor = arm.endswith("_anchor") and arm.startswith("light_") or arm in ("mask_anchor", "combo_light", "combo_full", "protospec_frozen", "protospec_fast", "protospec_ood", "protospec_ood_hi", "protospec_full", "protospec_full_ood")
    use_future_align = arm in ("future_align", "combo_light", "combo_full", "protospec_full", "protospec_full_ood")
    margin_w = 0.25 if arm in ("margin_reach", "combo_light", "combo_full") else 0.0
    align_w = 0.25 if use_future_align else 0.0
    use_agem = arm in ("agem_bandit", "combo_light", "combo_full")

    m = NovelDFlash(
        ckpt_path=ckpt_path,
        moe_mode=moe_mode,
        num_experts=8,
        use_mask_anchor=use_mask_anchor,
        use_future_align=use_future_align,
        device=device,
        lora_rank=int(arm.split("_r")[1].split("_")[0]) if moe_mode == "plain" else 0,
    )
    return m, dict(moe_mode=moe_mode, margin_w=margin_w, align_w=align_w, use_agem=use_agem)


def make_opt(m: NovelDFlash, arm: str, lr: float, device: str):
    trunk_ps, shared_ps, spec_ps = [], [], []
    for k, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if any(x in k for x in ("lora_A", "lora_B")):
            spec_ps.append(p)
        elif any(x in k for x in ("shared_A", "shared_B", "router", "mask_anchor", "align_proj")):
            shared_ps.append(p)
        else:
            trunk_ps.append(p)
    groups = []
    if trunk_ps:
        tlr = lr * 0.3 if arm == "moe_slowtrunk" else lr
        groups.append({"params": trunk_ps, "lr": tlr, "base_lr": tlr, "weight_decay": 0.0})
    if arm.startswith("light_"):  # --lr is the LoRA rate; the routed arm's shared LoRA keeps ProtoSpec's slower ratio
        slr = lr if m.moe_mode == "plain" else 0.4 * lr
        groups.append({"params": shared_ps, "lr": slr, "base_lr": slr, "weight_decay": 0.0})
        if spec_ps:
            groups.append({"params": spec_ps, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    elif arm == "protospec_ood":
        if shared_ps:
            groups.append({"params": shared_ps, "lr": 2.5e-4, "base_lr": 2.5e-4, "weight_decay": 0.01})
        if spec_ps:
            groups.append({"params": spec_ps, "lr": 8e-4, "base_lr": 8e-4, "weight_decay": 0.01})
    elif arm == "protospec_ood_hi":
        if shared_ps:
            groups.append({"params": shared_ps, "lr": 5e-4, "base_lr": 5e-4, "weight_decay": 0.01})
        if spec_ps:
            groups.append({"params": spec_ps, "lr": 1.2e-3, "base_lr": 1.2e-3, "weight_decay": 0.01})
    elif arm == "protospec_full_ood":
        if shared_ps:
            groups.append({"params": shared_ps, "lr": 2.5e-4, "base_lr": 2.5e-4, "weight_decay": 0.01})
        if spec_ps:
            groups.append({"params": spec_ps, "lr": 6e-4, "base_lr": 6e-4, "weight_decay": 0.01})
    else:
        new_ps = shared_ps + spec_ps
        if new_ps:
            if arm == "protospec_fast":
                nlr, wd = 8e-4, 0.01
            elif arm == "protospec_frozen":
                nlr, wd = 5e-4, 0.01
            elif arm == "protospec_full":
                nlr, wd = 2e-4, 0.01
            else:
                nlr = max(lr * 5.0, 5e-4) if m.moe_mode in ("attn", "all", "r32") else max(lr * 5.0, 3e-4)
                wd = 0.0
            groups.append({"params": new_ps, "lr": nlr, "base_lr": nlr, "weight_decay": wd})
    all_ps = trunk_ps + shared_ps + spec_ps
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, fused=(device != "cpu"))
    return opt, all_ps


def run_pooled_or_hard(mode: str, arm: str, seed: int, bs: int, lr: float, ep: int, max_test: int, device: str):
    names = PUBLIC_16 if mode == "pooled16" else HARD_10
    for n in names:
        load_feat(n)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    m, cfg = build_model_and_cfg(arm, CK_PUB, device)
    opt, all_ps = make_opt(m, arm, lr, device)
    ntr = sum(p.numel() for p in all_ps)
    ntot = sum(p.numel() for p in m.parameters())
    print(f"[dflash:{mode}:{arm}] seed={seed} bs={bs} lr={lr} trainable={ntr/1e6:.1f}M/{ntot/1e6:.1f}M", flush=True)

    dt = peak = 0.0
    K = 7
    if arm != "frozen":
        rng = random.Random(seed)
        fl = []
        for _ in range(ep):
            e = [(n, "train", j) for n in names for j in range(len(load_feat(n)["train"]) // 4 * 4)]
            rng.shuffle(e)
            fl.extend(e)
        batches = [fl[i : i + bs] for i in range(0, len(fl) - bs + 1, bs)]

        if isinstance(m.router, SubspaceProtoRouter):
            w_rng = random.Random(seed + 999)
            w_items = w_rng.sample(fl[: len(fl) // ep], min(480, len(fl) // ep))
            s_means = []
            with torch.no_grad():
                for it in w_items:
                    _, h_w, P_w = fetch_seq(it)
                    h_bf = h_w.view(torch.bfloat16)[:, 3 * H : 5 * H].float()
                    s_means.append(h_bf[max(0, P_w - 1) :].mean(dim=0))
                m.router.seed_from_features(torch.stack(s_means, dim=0))
                print(f"  [SubspaceProtoRouter] Seeded {m.router.num_experts} unsupervised DFlash prototypes on {len(s_means)} seqs", flush=True)

        if device != "cpu":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        m.train()
        mb = min(8, max(1, bs))
        for step_i, batch in enumerate(batches):
            f_lr = min(1.0, (step_i + 1) / min(20, max(1, len(batches) // 10))) * (0.5 + 0.5 * math.cos(math.pi * step_i / len(batches)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f_lr

            seqs = sorted(list(POOL.map(fetch_seq, batch)), key=lambda x: len(x[0]))
            opt.zero_grad(set_to_none=True)
            n_w = 0.0
            for q in range(0, len(seqs), mb):
                sub = seqs[q : q + mb]
                starts = [np.sort(np.random.choice(np.arange(s[2] - 1, len(s[0]) - 1), min(32, len(s[0]) - s[2]), replace=False)) for s in sub]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                    loss, c = m.compute_loss(sub, starts, k=K, margin_w=cfg["margin_w"], align_w=cfg["align_w"])
                if c > 0:
                    loss.backward()
                    n_w += c
            G = [p.grad for p in all_ps if p.grad is not None]
            if G and n_w > 0:
                torch._foreach_div_(G, n_w)
                torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True)
            opt.step()
            if step_i % max(1, len(batches) // 5) == 0:
                print(f"  step {step_i}/{len(batches)} elapsed={time.time()-t0:.1f}s", flush=True)

        if device != "cpu":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
        dt = (time.time() - t0) / max(len(batches), 1)

    m.eval()
    res = {}
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
        for n in names:
            nt = min(max_test, len(load_feat(n)["test"]))
            toks = steps = 0
            for j in range(nt):
                a = m.acc(fetch_seq((n, "test", j)), k=K)
                t, st = tau_from_acc(a)
                toks += t
                steps += st
            res[n] = toks / max(steps, 1)

    gm = math.exp(sum(math.log(v) for v in res.values()) / len(res))
    summary = " ".join(f"{k}={v:.3f}" for k, v in list(res.items())[:6])
    print(f"[RESULT dflash:{mode}:{arm} b{bs} s{seed}] geomean={gm:.4f} params={ntr/1e6:.1f}M peak={peak:.2f}GiB {dt:.3f}s/step | {summary}", flush=True)

    tag = f"dflash_{mode}_{arm}_b{bs}_lr{lr:g}_s{seed}"
    payload = dict(mode=mode, arm=arm, seed=seed, bs=bs, lr=lr, trainable_m=round(ntr / 1e6, 2), peak_gib=round(peak, 2), s_per_step=round(dt, 4), geomean=gm, per_target=res)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(payload, indent=2))
    log_tsv(dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        bench=f"dflash_{mode}_b{bs}",
        arm=arm,
        seed=seed,
        bs=bs,
        lr=lr,
        params_m=round(ntr / 1e6, 1),
        peak_gib=round(peak, 2),
        s_per_step=round(dt, 3),
        geomean_tau=round(gm, 4),
        per_target_summary=summary[:120],
        note=tag,
    ))


def run_shift(arm: str, seed: int, lr: float, device: str, reach: bool = False, merge_eval: bool = False, max_ticks: int = 0):
    """Exact replica of paper Table 1 shifting-work online stream (shift.py, K=7, starts from once_dflash_k7)."""
    K, SEG, SL, HW = 7, 128, 16, 5 * H
    FD = W + "feats5/"
    mm_shift = {}
    X = []

    def add(name, kind, rows, meta):
        if name not in mm_shift:
            mm_shift[name] = np.memmap(FD + name + ".bin", dtype=np.uint16, mode="r", shape=(meta["ntok"], HW))
        out = []
        for s in rows:
            X.append(dict(a=s.get("a", name), kind=kind, ids=s["ids"], P=s["P"], L=s["L"], off=s["off"], f=name))
            out.append(len(X) - 1)
        return out

    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    ST = [[] for _ in range(5)]
    hist = []
    for n in HALF0:
        J = json.loads(Path(FD + n + ".json").read_text())
        T = J["test"]
        h = len(T) // 2
        ST[0] += add(n, "chat1", T[:h], J)
        ST[4] += add(n, "chat2", T[h:], J)
        hist += add(n, "hist", J["train"], J)
    J = json.loads(Path(FD + "shift.json").read_text())
    ST[1] += add("shift", "math", [r for r in J["r"] if r["src"] == "math"], J)
    ST[2] += add("shift", "code", [r for r in J["r"] if r["src"] == "lcb"], J)
    for n in STY_4:
        J = json.loads(Path(FD + n + ".json").read_text())
        ST[3] += add(n, "style", J["test"], J)
    for s in ST:
        rng.shuffle(s)

    N = [x["L"] - x["P"] for x in X]
    segs = lambda ix: [(i, p, min(p + SEG, N[i])) for i in ix for p in range(0, N[i], SEG) if min(p + SEG, N[i]) - p > 7]
    HS = segs(hist)

    def get_seq_prefix(i, p1):
        x = X[i]
        E = min(x["L"], x["P"] + p1 + K + 1)
        return (
            torch.tensor(x["ids"][:E], dtype=torch.long),
            torch.from_numpy(np.array(mm_shift[x["f"]][x["off"] : x["off"] + E]).view(np.int16)),
            x["P"],
        )

    ckpt = CK_PUB if arm == "frozen" else CK_ONCE
    m, cfg = build_model_and_cfg(arm, ckpt, device)
    opt, all_ps = make_opt(m, arm, lr, device)
    ntr = sum(p.numel() for p in all_ps)
    ntot = sum(p.numel() for p in m.parameters())
    print(f"[dflash:shift:{arm}] seed={seed} lr={lr} trainable={ntr/1e6:.1f}M/{ntot/1e6:.1f}M", flush=True)

    wp = [0] * len(X)
    res = []
    dual = arm.startswith("light_")  # also score the merged weights, which are what vLLM would serve
    wp_m, res_m = [0] * len(X), []
    nstep = 0
    tr = random.Random(70 + seed)
    bandit = BanditReplay(seed=70 + seed, uniform_floor=0.35, ema_decay=0.80)
    for z in HS:
        bandit.add(X[z[0]]["a"], z)
    todo = [(s, i) for s in range(5) for i in ST[s]]
    MB = 4

    gate_ema = torch.full((m.router.num_experts,), 1.0 / m.router.num_experts, device=device, dtype=torch.float32) if isinstance(m.router, SubspaceProtoRouter) else None
    merged_dirty = [True]
    merged_cache = {}

    @torch.no_grad()
    def accept_piece(i, s, p1, merged=merge_eval):
        c = np.arange(X[i]["P"] - 1 + s, X[i]["P"] - 1 + p1)
        if merged:
            saved_w = {}
            for name, mod in m.named_modules():
                if isinstance(mod, (SharedPlusRoutedLoRALinear, PlainLoRALinear)):
                    w_orig = mod.base.weight.data
                    saved_w[name] = w_orig
                    if merged_dirty[0] or name not in merged_cache:
                        if isinstance(mod, PlainLoRALinear):
                            w = mod.merged()
                        else:
                            w = w_orig.float()
                            if mod.shared_A is not None:
                                w = w + (mod.shared_B.detach().float() @ mod.shared_A.detach().float()) * mod.scale_s
                            E, r, d_in = mod.lora_A.shape
                            gw = gate_ema.detach().float().to(w.device).view(E, 1, 1)
                            a_w = (mod.lora_A.detach().float() * gw).reshape(E * r, d_in)
                            w = w + (mod.lora_B.detach().float() @ a_w) * mod.scale_e
                        merged_cache[name] = w.to(w_orig.dtype)
                    mod.base.weight.data = merged_cache[name]
            merged_dirty[0] = False
            sv_r, sv_a, sv_lin = m.router, m.mask_anchor, m._lin
            m.router = None
            if not arm.startswith("light_"):  # light_*_anchor scores merged weights with the anchor, as if vLLM served it
                m.mask_anchor = None
            m._lin = lambda mod, x_, g_: mod.base(x_) if isinstance(mod, (SharedPlusRoutedLoRALinear, PlainLoRALinear)) else sv_lin(mod, x_, g_)
            try:
                x, t, _, _ = m.blocks([get_seq_prefix(i, p1)], [c], K)
            finally:
                m.router, m.mask_anchor, m._lin = sv_r, sv_a, sv_lin
                for name, mod in m.named_modules():
                    if name in saved_w:
                        mod.base.weight.data = saved_w[name]
        else:
            x, t, _, _ = m.blocks([get_seq_prefix(i, p1)], [c], K)
        pr = torch.cat([F.linear(z.to(torch.bfloat16), m.U[0]).argmax(-1) for z in x.split(64)])
        return ((pr == t) & (t >= 0)).long().cumprod(1).sum(1).cpu().numpy()

    def score(stage, i, p0, p1, tick):
        s = wp[i]
        n = 0
        if s < p1:
            m.eval()
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                a = accept_piece(i, s, p1)
            p = s
            while p < p1:
                p += int(a[p - s]) + 1
                n += 1
            p = min(p, N[i]) if p1 >= N[i] else p
            wp[i] = p
        toks_done = wp[i] - s
        res.append([stage, i, p0, p1, toks_done, n, tick])
        if dual:
            s = p = wp_m[i]
            k = 0
            if s < p1:
                with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                    a = accept_piece(i, s, p1, merged=True)
                while p < p1:
                    p += int(a[p - s]) + 1
                    k += 1
                wp_m[i] = p = min(p, N[i]) if p1 >= N[i] else p
            res_m.append([stage, i, p0, p1, p - s, k, tick])
        if n > 0:
            # Update bandit with observed acceptance headroom (1 - tau/(K+1)) for this adapter!
            tau_obs = toks_done / n
            bandit.observe(X[i]["a"], max(0.05, (K + 1 - tau_obs) / (K + 1)))

    def accum_grads(pieces):
        opt.zero_grad(set_to_none=True)
        n_w = 0.0
        pieces = sorted(pieces, key=lambda z: X[z[0]]["P"] + z[2])
        for q in range(0, len(pieces), MB):
            sub = pieces[q : q + MB]
            sq = list(POOL.map(lambda z: get_seq_prefix(z[0], z[2]), sub))
            st = []
            for (i, p0, p1), s in zip(sub, sq):
                c = np.arange(X[i]["P"] - 1 + p0, min(X[i]["P"] - 1 + p1, len(s[0]) - 1))
                st.append(np.sort(np.random.choice(c, min(32, len(c)), replace=False)))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                l, c_w = m.compute_loss(sq, st, k=K, reach=reach, margin_w=cfg["margin_w"], align_w=cfg["align_w"])
            if c_w > 0:
                l.backward()
                n_w += c_w
        return n_w

    conflicts = 0

    def train_step(fresh, replay):
        nonlocal nstep, conflicts
        m.train()
        if cfg["use_agem"] and fresh and replay:
            nf = accum_grads(fresh)
            inv_f = 1.0 / max(nf, 1.0)
            gf = [p.grad.detach().clone().mul_(inv_f) if p.grad is not None else None for p in all_ps]

            nr = accum_grads(replay)
            inv_r = 1.0 / max(nr, 1.0)
            gr = [p.grad.detach().clone().mul_(inv_r) if p.grad is not None else None for p in all_ps]

            comb, cos = apply_agem_projection(gf, gr, fresh_weight=0.55)
            if cos < 0:
                conflicts += 1
            opt.zero_grad(set_to_none=True)
            for p, gv in zip(all_ps, comb):
                if gv is not None:
                    p.grad = gv
        else:
            b = fresh + replay
            n_w = accum_grads(b)
            G = [p.grad for p in all_ps if p.grad is not None]
            if G and n_w > 0:
                torch._foreach_div_(G, n_w)

        G = [p.grad for p in all_ps if p.grad is not None]
        if G:
            torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True)
        opt.step()
        merged_dirty[0] = True
        nstep += 1

    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_t = 0.0
    act = {}
    tick = 0
    cur = 0
    by = collections.defaultdict(list)
    for z in HS:
        by[X[z[0]]["a"]].append(z)

    spawn_thresh = 0.68
    if isinstance(m.router, SubspaceProtoRouter):
        # Seed only 4 prototypes from unlabeled Stage 1 history, leaving 8 slots to auto-spawn online
        # as Stage 2 (math), Stage 3 (code), and Stage 4 (Chinese/French/Pirate/JSON) arrive!
        with torch.no_grad():
            h_init = []
            for z in tr.sample(HS, min(200, len(HS))):
                _, hw, Pw = get_seq_prefix(z[0], z[2])
                h_init.append(hw.view(torch.bfloat16)[max(0, Pw - 1) :, 3 * H : 5 * H].float().mean(dim=0))
            X_init = torch.stack(h_init, dim=0).to(device)
            m.router.global_mean.copy_(X_init.mean(dim=0))
            m.router.n_seen.fill_(len(h_init))
            Xc = F.normalize(X_init - m.router.global_mean, dim=-1)
            n_init = 4 if arm in OOD_ARMS else 3
            for e_i in range(n_init):
                if e_i == 0:
                    m.router.prototypes[0].copy_(Xc[0])
                else:
                    md = 1.0 - (Xc @ m.router.prototypes[:e_i].T).max(dim=-1).values
                    m.router.prototypes[e_i].copy_(Xc[int(md.argmax().item())])
            for _ in range(10):
                asgn = (Xc @ m.router.prototypes[:n_init].T).argmax(dim=-1)
                for e_i in range(n_init):
                    if (asgn == e_i).any():
                        m.router.prototypes[e_i].copy_(F.normalize(Xc[asgn == e_i].mean(dim=0), dim=-1))
            m.router.n_seeded.fill_(n_init)
            if arm in OOD_ARMS:
                # Calibrate OOD spawn threshold to the 12th percentile of Stage-1 in-distribution max cosine!
                id_cos = (Xc @ m.router.prototypes[:n_init].T).max(dim=-1).values
                spawn_thresh = float(torch.quantile(id_cos, 0.12).item())
        print(f"  [SubspaceProtoRouter] Initialized {n_init} Stage-1 prototypes (spawn_thresh={spawn_thresh:.3f}, {m.router.num_experts - n_init} OOD slots ready!)", flush=True)

    stage_route = {f"s{s+1}": [0] * (m.router.num_experts if isinstance(m.router, SubspaceProtoRouter) else 1) for s in range(5)}
    adapter_route: dict[str, list[int]] = {}
    spawn_events: list[dict] = []

    while todo or act:
        while todo and len(act) < SL:
            s, i = todo.pop(0)
            if s != cur:
                cur = s
            act[i] = (s, 0)
        now = []
        for i in list(act):
            s, p = act[i]
            q = min(p + SEG, N[i])
            score(s, i, p, q, tick)
            if q - p > 7:
                now.append((i, p, q))
            act[i] = (s, q)
            if q >= N[i]:
                del act[i]
        for z in now:
            by[X[z[0]]["a"]].append(z)
            bandit.add(X[z[0]]["a"], z)
            if isinstance(m.router, SubspaceProtoRouter):
                # Unsupervised online prototype discovery on newly arrived traffic (ZERO adapter IDs!)
                _, hw, Pw = get_seq_prefix(z[0], z[2])
                sl = hw.view(torch.bfloat16)[max(0, Pw - 1 + z[1]) : max(1, Pw + z[2]), 3 * H : 5 * H].float()
                if len(sl) > 0:
                    v_mean = sl.mean(dim=0)
                    if gate_ema is not None:
                        with torch.no_grad():
                            g_now, _ = m.router(v_mean.to(device).unsqueeze(0))
                            gate_ema.mul_(0.95).add_(g_now[0], alpha=0.05)
                            gate_ema.div_(gate_ema.sum().clamp(min=1e-8))
                            merged_dirty[0] = True
                    spawned = m.router.update_online(
                        v_mean,
                        spawn_thresh=spawn_thresh,
                        cluster_min=8 if arm in OOD_ARMS else 1,
                        cluster_cos=0.48,
                    )
                    if spawned:
                        ev = dict(tick=tick, stage=cur + 1, proto=int(m.router.n_seeded.item()), adapter=X[z[0]]["a"])
                        spawn_events.append(ev)
                        print(f"  [SubspaceProtoRouter] tick={tick} stg={cur+1} AUTO-SPAWNED prototype #{ev['proto']}/{m.router.num_experts} (adapter={ev['adapter']})", flush=True)
                    with torch.no_grad():
                        g_dbg, _ = m.router(v_mean.to(device).unsqueeze(0))
                        win_e = int(g_dbg[0].argmax().item())
                        stage_route[f"s{cur+1}"][win_e] += 1
                        a_name = X[z[0]]["a"]
                        if a_name not in adapter_route:
                            adapter_route[a_name] = [0] * m.router.num_experts
                        adapter_route[a_name][win_e] += 1
        if now and arm != "frozen":
            t_tr = time.perf_counter()
            ks = list(by)
            if arm in ("protospec_fast", "protospec_ood", "protospec_ood_hi", "protospec_full_ood", "baseline_fast"):
                # Fresh-heavy 24 fresh + 8 replay!
                fresh_b = now if len(now) >= 24 else now + tr.choices(now, k=min(8, 24 - len(now)))
                k_rep = max(1, 32 - len(fresh_b))
                replay = bandit.sample(k_rep) if arm != "baseline_fast" else [tr.choice(by[a]) for a in tr.choices(ks, k=k_rep)]
                train_step(fresh_b, replay)
            else:
                k_rep = max(1, 32 - len(now))
                if cfg["use_agem"]:
                    replay = bandit.sample(k_rep)
                else:
                    replay = [tr.choice(by[a]) for a in tr.choices(ks, k=k_rep)]
                train_step(now, replay)
            train_t += time.perf_counter() - t_tr
        tick += 1
        if max_ticks and tick >= max_ticks:
            break
        if tick % 30 == 0:
            t_fn = lambda z: sum(r[4] for r in z) / max(1, sum(r[5] for r in z))
            print(f"  tick {tick} stg {cur+1} left {len(todo)} all={t_fn(res):.3f} {time.time()-t0:.0f}s", flush=True)

    peak = torch.cuda.max_memory_allocated() / 2**30 if device != "cpu" else 0.0
    s_per_step = train_t / max(nstep, 1)
    t_fn = lambda z: sum(r[4] for r in z) / max(1, sum(r[5] for r in z))
    stages = {f"s{s+1}": round(t_fn([r for r in res if r[0] == s]), 4) for s in range(5)}
    overall = t_fn(res)
    st_str = " ".join(f"{k}={v:.3f}" for k, v in stages.items())
    print(f"[RESULT dflash:shift:{arm} s{seed}] all={overall:.4f} | {st_str} | params={ntr/1e6:.1f}M peak={peak:.2f}GiB {s_per_step:.3f}s/step conflicts={conflicts}/{nstep}", flush=True)

    extra = {}
    if dual:
        extra = dict(merged_tau=t_fn(res_m), merged_stages={f"s{s+1}": round(t_fn([r for r in res_m if r[0] == s]), 4) for s in range(5)})
        print(f"[MERGED {arm} lr{lr:g} s{seed}] all={extra['merged_tau']:.4f} {extra['merged_stages']}", flush=True)
        st_str += f" merged={extra['merged_tau']:.4f}"
    if max_ticks:
        return
    tag = f"dflash_shift_{arm}{'_merge' if merge_eval else ''}{'_reach' if reach else ''}_lr{lr:g}_s{seed}"
    payload = dict(mode="shift", arm=arm + ("_merge" if merge_eval else ""), reach=reach, seed=seed, lr=lr, trainable_m=round(ntr / 1e6, 2), peak_gib=round(peak, 2), s_per_step=round(s_per_step, 4), overall_tau=overall, stages=stages, steps=nstep, conflicts=conflicts, spawn_events=spawn_events, stage_route=stage_route, adapter_route=adapter_route, **extra)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(payload, indent=2))
    log_tsv(dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        bench="dflash_shift_reach" if reach else "dflash_shift",
        arm=arm + ("_merge" if merge_eval else ""),
        seed=seed,
        bs=32,
        lr=lr,
        params_m=round(ntr / 1e6, 1),
        peak_gib=round(peak, 2),
        s_per_step=round(s_per_step, 3),
        geomean_tau=round(overall, 4),
        per_target_summary=st_str,
        note=tag,
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pooled16", "hard10", "shift"])
    ap.add_argument("arm")
    ap.add_argument("seed", type=int, default=0, nargs="?")
    ap.add_argument("--bs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ep", type=int, default=3)
    ap.add_argument("--max-test", type=int, default=128)
    ap.add_argument("--reach", action="store_true")
    ap.add_argument("--merge-eval", action="store_true")
    ap.add_argument("--max-ticks", type=int, default=0, help="shift: stop early and save nothing (smoke test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    lr = args.lr if args.lr is not None else (3e-5 if args.mode == "shift" else 1e-4)
    if args.mode == "shift":
        run_shift(args.arm, args.seed, lr, args.device, reach=args.reach, merge_eval=args.merge_eval, max_ticks=args.max_ticks)
    else:
        run_pooled_or_hard(args.mode, args.arm, args.seed, args.bs, lr, args.ep, args.max_test, args.device)


if __name__ == "__main__":
    main()
