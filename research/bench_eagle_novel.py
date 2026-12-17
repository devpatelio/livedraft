"""Benchmark Runner 1: Novel Multi-LoRA EAGLE-3 Trainer & Architecture Suite.

Evaluates on the 10-target hard interference benchmark (probe/interference/feats/:
base_g, base_r, base_t, chinese, french, json, pirate, remora, terse, torch) at B=40 or B=4.
Matches Table tab:interference (where shared trails specialists by -2.2% to -3.5%, while
Frozen + per-adapter LoRA beat specialists by +1.2%).

Usage:
  python bench_eagle_novel.py <arm> <seed> [--bs 40] [--lr 3e-5] [--ep 3] [--max-train 0] [--max-test 128]
Arms:
  frozen | shared | lmhead_debias | lmhead_frozen | state_align | anchor_inj |
  subspace_moe | subspace_moe_r32 | subspace_moe_slowtrunk | onpolicy_margin |
  pcgrad | combo_moe | combo_full
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from novel_modules import (
    EagleAnchorInjector,
    FeatureRoutedLoRALinear,
    FeatureRouter,
    SharedPlusRoutedLoRALinear,
    SubspaceProtoRouter,
    apply_agem_projection,
    debias_lm_head_grad,
    top1_margin_loss,
)

HUB = "/mnt/work/dev_patel/lora_research/hf/hub/"
EAGLE_CKPT = glob.glob(HUB + "models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/*/")[0]
INT_FEATS = "/mnt/work/dev_patel/lora_research/specdecode/probe/interference/feats/"
OUT_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/out")
TSV_PATH = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/results.tsv")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS_10 = ["base_g", "base_r", "base_t", "chinese", "french", "json", "pirate", "remora", "terse", "torch"]
H, NH, NKV, D, I, V, DV = 4096, 32, 8, 128, 12288, 151936, 32000


def tau_from_acc(acc: np.ndarray) -> tuple[int, int]:
    """Exact greedy speculative decoding tokens & steps from per-position accepted lengths."""
    n = len(acc)
    pos = 0
    steps = 0
    while pos < n:
        pos += int(acc[pos]) + 1
        steps += 1
    return n, steps


class RMS(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class NovelEagle3(nn.Module):
    def __init__(
        self,
        use_moe: bool = False,
        proto_mode: str = "none",  # none | frozen | lmhead | full | top1
        num_experts: int = 8,
        lora_rank: int = 16,
        freeze_trunk: bool = False,
        use_anchor_inj: bool = False,
        device: str = "cuda",
    ):
        super().__init__()
        self.use_moe = use_moe
        self.proto_mode = proto_mode
        self.use_anchor_inj = use_anchor_inj
        self.embed_tokens = nn.Embedding(V, H)
        self.fc = nn.Linear(3 * H, H, bias=False)
        self.input_layernorm = RMS(H)
        self.hidden_norm = RMS(H)
        self.post_attention_layernorm = RMS(H)
        self.norm = RMS(H)
        self.q_proj = nn.Linear(2 * H, NH * D, bias=False)
        self.k_proj = nn.Linear(2 * H, NKV * D, bias=False)
        self.v_proj = nn.Linear(2 * H, NKV * D, bias=False)
        self.o_proj = nn.Linear(NH * D, H, bias=False)
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)
        self.lm_head = nn.Linear(H, DV, bias=False)
        self.register_buffer("d2t", torch.zeros(DV, dtype=torch.long))
        self.register_buffer("t2dix", torch.full((V,), -1, dtype=torch.long))
        self.register_buffer("inv_freq", 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D)), persistent=False)

        self.router: FeatureRouter | None = None
        self.anchor_inj: EagleAnchorInjector | None = None

        # Load public RedHat weights
        sd = load_file(str(Path(EAGLE_CKPT) / "model.safetensors"))
        ren = {"layers.0.self_attn.": "", "layers.0.mlp.": "", "layers.0.": ""}
        mapped = {}
        for k, v in sd.items():
            if k == "t2d":
                continue
            kk = k
            for a, b in ren.items():
                kk = kk.replace(a, b)
            mapped[kk] = v
        self.load_state_dict(mapped, strict=False)
        ids = torch.arange(DV) + self.d2t
        self.t2dix[ids] = torch.arange(DV)
        self.embed_tokens.weight.requires_grad_(False)

        if proto_mode != "none":
            is_v2 = proto_mode.startswith("v2_")
            sub_mode = proto_mode[3:] if is_v2 else proto_mode
            top_k = 1 if sub_mode == "top1" else 2
            E = 10
            self.router = SubspaceProtoRouter(
                H,
                num_experts=E,
                top_k=top_k,
                temperature=0.10 if is_v2 else 0.05,
                pca_dim=16 if is_v2 else 0,
            )
            freeze_all = sub_mode in ("frozen", "top1", "lmhead")
            if freeze_all:
                for p in self.parameters():
                    p.requires_grad_(False)
            if sub_mode == "lmhead":
                self.lm_head.weight.requires_grad_(True)
            mods = ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            if sub_mode != "lmhead":
                mods = mods + ("lm_head",)
            r_s = 16 if freeze_all else 8
            r_e = 32 if freeze_all else 24
            for mod_name in mods:
                re_use = min(r_e, 16) if mod_name == "lm_head" else r_e
                rs_use = min(r_s, 16) if mod_name == "lm_head" else r_s
                wrapped = SharedPlusRoutedLoRALinear(
                    getattr(self, mod_name),
                    num_experts=E,
                    r_shared=rs_use,
                    r_expert=re_use,
                    alpha_shared=float(rs_use) if is_v2 else 2.0 * rs_use,
                    alpha_expert=float(re_use) if is_v2 else 2.0 * re_use,
                    freeze_base=freeze_all,
                )
                setattr(self, mod_name, wrapped)
        elif use_moe:
            self.router = FeatureRouter(H, num_experts=num_experts, hidden_dim=128)
            if freeze_trunk:
                for p in self.parameters():
                    p.requires_grad_(False)
                for p in self.router.parameters():
                    p.requires_grad_(True)
            for mod_name in ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"):
                r = lora_rank if mod_name != "lm_head" else min(lora_rank, 16)
                wrapped = FeatureRoutedLoRALinear(
                    getattr(self, mod_name),
                    num_experts=num_experts,
                    rank=r,
                    alpha=2.0 * r,
                    freeze_base=freeze_trunk,
                )
                setattr(self, mod_name, wrapped)

        if use_anchor_inj:
            self.anchor_inj = EagleAnchorInjector(H, rank=64, max_steps=8)

        # Keep frozen trunk in bf16 to slash VRAM if freeze_trunk=True, else fp32 master weights
        if device != "cpu":
            self.to(device)
            if freeze_trunk:
                for name, p in self.named_parameters():
                    if not p.requires_grad:
                        p.data = p.data.bfloat16()
                    else:
                        p.data = p.data.float()
            else:
                self.float()
                self.embed_tokens.weight.data = self.embed_tokens.weight.data.bfloat16()

    def _lin(self, name: str, x: torch.Tensor, gates: torch.Tensor | None) -> torch.Tensor:
        mod = getattr(self, name)
        if isinstance(mod, (FeatureRoutedLoRALinear, SharedPlusRoutedLoRALinear)):
            return mod(x, gates)
        return mod(x)

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: [heads, T, D], pos: [T]
        f = pos.float()[:, None] * self.inv_freq
        e = torch.cat([f, f], -1)[None, :, :]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return x * e.cos().to(x.dtype) + torch.cat([-b, a], -1) * e.sin().to(x.dtype)

    def _layer_in(self, tokens: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hn = self.hidden_norm(hidden)
        emb = self.input_layernorm(self.embed_tokens(tokens).to(hn.dtype))
        return torch.cat([emb, hn], -1), hn

    def draft(
        self,
        ids: torch.Tensor,
        h3: torch.Tensor,
        P: int,
        steps: int,
        own_draft_prob: float = 0.0,
    ):
        L = len(ids)
        A = L - 1
        a0 = P - 2
        a = torch.arange(a0, A, device=ids.device)
        C = len(a)
        h3_use = h3[:A]
        h33 = h3_use[:, 2 * H : 3 * H]

        bal_loss = ids.new_tensor(0.0, dtype=torch.float32)
        g_all = g_anc = None
        if self.router is not None:
            if isinstance(self.router, SubspaceProtoRouter) and self.router.pca_dim > 0:
                # Strictly causal OUTPUT-ONLY running mean (zero prompt dilution!)
                h_out = h33[a0:].float()
                denom_out = torch.arange(1, C + 1, device=ids.device, dtype=torch.float32)[:, None]
                g_anc, bal_loss = self.router(h_out.cumsum(dim=0) / denom_out)
                g_all = torch.zeros(A, self.router.num_experts, device=ids.device, dtype=torch.float32)
                g_all[a0:] = g_anc
            else:
                csum = h33.float().cumsum(dim=0)
                denom = torch.arange(1, A + 1, device=ids.device, dtype=torch.float32)[:, None]
                g_all, bal_loss = self.router(csum / denom)  # [A, E]
                g_anc = g_all[a]  # [C, E]

        z_anchor = None
        if self.anchor_inj is not None:
            z_anchor = self.anchor_inj.project(h33[a])  # [C, H]

        fused = self._lin("fc", h3_use, g_all)  # [A, H]
        hid = fused
        Ks, Vs, logits_list, hids_list = [], [], [], []
        R = NH // NKV
        sc = 1.0 / math.sqrt(D)
        pos_full = torch.arange(A, device=ids.device)

        for st in range(1, steps + 1):
            full = st == 1
            pos = pos_full if full else a + st - 1
            if full:
                tok = ids[1:]
                g_cur = g_all
            else:
                gt_tok = ids[(a + st).clamp(max=L - 1)]
                if own_draft_prob > 0.0 and self.training:
                    pr = logits_list[-1].detach().argmax(-1)
                    own_tok = pr + self.d2t[pr]
                    use_own = torch.rand(C, device=ids.device) < own_draft_prob
                    tok = torch.where(use_own, own_tok, gt_tok)
                else:
                    tok = gt_tok
                g_cur = g_anc
                if z_anchor is not None:
                    hid = self.anchor_inj.inject(hid, z_anchor, st - 2)

            x, res = self._layer_in(tok, hid)
            xq = x[a0:] if full else x
            pq = pos[a0:] if full else pos
            gq = g_anc if full else g_cur
            n = len(x)
            q = self._rope(self._lin("q_proj", xq, gq).view(C, NH, D).transpose(0, 1), pq)
            k = self._rope(self._lin("k_proj", x, g_cur).view(n, NKV, D).transpose(0, 1), pos).repeat_interleave(R, 0)
            v = self._lin("v_proj", x, g_cur).view(n, NKV, D).transpose(0, 1).repeat_interleave(R, 0)
            Ks.append(k)
            Vs.append(v)

            sco = (q @ Ks[0].transpose(1, 2)).float() * sc
            sco = sco.masked_fill((pos_full[None] > a[:, None])[None], float("-inf"))
            ex = [((q * Ks[j]).sum(-1).float() * sc)[..., None] for j in range(1, st)]
            p = torch.softmax(torch.cat([sco] + ex, -1), -1).to(q.dtype)
            o = p[..., :A] @ Vs[0]
            for j in range(1, st):
                o = o + p[..., A + j - 1 : A + j] * Vs[j]
            o = o.transpose(0, 1).reshape(C, NH * D)
            h_post = (res[a0:] if full else res) + self._lin("o_proj", o, g_anc)
            z = self.post_attention_layernorm(h_post)
            hid = h_post + self._lin("down_proj", F.silu(self._lin("gate_proj", z, g_anc)) * self._lin("up_proj", z, g_anc), g_anc)
            hids_list.append(hid)
            lg = self._lin("lm_head", self.norm(hid), g_anc).float()
            logits_list.append(lg)

        return a, fused, logits_list, hids_list, bal_loss

    def compute_loss(
        self,
        ids: torch.Tensor,
        h3: torch.Tensor,
        P: int,
        steps: int = 3,
        state_align_w: float = 0.0,
        margin_w: float = 0.0,
        own_draft_prob: float = 0.0,
        bal_w: float = 0.02,
    ) -> tuple[torch.Tensor, int]:
        L = len(ids)
        a, fused, logits_list, hids_list, bal_loss = self.draft(ids, h3, P, steps, own_draft_prob=own_draft_prob)
        tot = ids.new_tensor(0.0, dtype=torch.float32)
        n = 0
        A = len(fused)
        for st, (lg, hid) in enumerate(zip(logits_list, hids_list), 1):
            tp = a + st + 1
            t = self.t2dix[ids[tp.clamp(max=L - 1)]]
            v = (tp < L) & (t >= 0)
            if v.any():
                ce = F.cross_entropy(lg[v], t[v], reduction="sum")
                tot = tot + ce
                cnt = int(v.sum().item())
                n += cnt
                if margin_w > 0.0:
                    tot = tot + margin_w * cnt * top1_margin_loss(lg[v], t[v], margin=1.0)
            if state_align_w > 0.0:
                sp = a + st
                sv = sp < A
                if sv.any():
                    pred_h = F.normalize(hid[sv].float(), dim=-1)
                    targ_h = F.normalize(fused[sp[sv]].detach().float(), dim=-1)
                    align = (1.0 - (pred_h * targ_h).sum(-1)).sum()
                    tot = tot + state_align_w * align
        if bal_w > 0.0 and self.router is not None and n > 0:
            tot = tot + bal_w * n * bal_loss
        return tot, n

    @torch.no_grad()
    def accept_lengths(self, ids: torch.Tensor, h3: torch.Tensor, P: int, k: int = 5) -> np.ndarray:
        """Exact greedy speculative acceptance at every output position (using own drafted tokens at s>=2!)."""
        L = len(ids)
        A = L - 1
        a0 = P - 2
        a = torch.arange(a0, A, device=ids.device)
        C = len(a)
        h3_use = h3[:A]
        h33 = h3_use[:, 2 * H : 3 * H]
        g_all = g_anc = None
        if self.router is not None:
            if isinstance(self.router, SubspaceProtoRouter) and self.router.pca_dim > 0:
                h_out = h33[a0:].float()
                denom_out = torch.arange(1, C + 1, device=ids.device, dtype=torch.float32)[:, None]
                g_anc, _ = self.router(h_out.cumsum(dim=0) / denom_out)
                g_all = torch.zeros(A, self.router.num_experts, device=ids.device, dtype=torch.float32)
                g_all[a0:] = g_anc
            else:
                csum = h33.float().cumsum(dim=0)
                denom = torch.arange(1, A + 1, device=ids.device, dtype=torch.float32)[:, None]
                g_all, _ = self.router(csum / denom)
                g_anc = g_all[a]
        z_anchor = self.anchor_inj.project(h33[a]) if self.anchor_inj is not None else None

        fused = self._lin("fc", h3_use, g_all)
        hid = fused
        Ks, Vs = [], []
        R = NH // NKV
        sc = 1.0 / math.sqrt(D)
        pos_full = torch.arange(A, device=ids.device)
        ok = torch.ones(C, dtype=torch.bool, device=ids.device)
        cnt = torch.zeros(C, dtype=torch.long, device=ids.device)

        for st in range(1, k + 1):
            full = st == 1
            pos = pos_full if full else a + st - 1
            tok = ids[1:] if full else prev_tok
            g_cur = g_all if full else g_anc
            if not full and z_anchor is not None:
                hid = self.anchor_inj.inject(hid, z_anchor, st - 2)
            x, res = self._layer_in(tok, hid)
            xq = x[a0:] if full else x
            pq = pos[a0:] if full else pos
            gq = g_anc if full else g_cur
            n = len(x)
            q = self._rope(self._lin("q_proj", xq, gq).view(C, NH, D).transpose(0, 1), pq)
            k_t = self._rope(self._lin("k_proj", x, g_cur).view(n, NKV, D).transpose(0, 1), pos).repeat_interleave(R, 0)
            v_t = self._lin("v_proj", x, g_cur).view(n, NKV, D).transpose(0, 1).repeat_interleave(R, 0)
            Ks.append(k_t)
            Vs.append(v_t)
            sco = (q @ Ks[0].transpose(1, 2)).float() * sc
            sco = sco.masked_fill((pos_full[None] > a[:, None])[None], float("-inf"))
            ex = [((q * Ks[j]).sum(-1).float() * sc)[..., None] for j in range(1, st)]
            p = torch.softmax(torch.cat([sco] + ex, -1), -1).to(q.dtype)
            o = p[..., :A] @ Vs[0]
            for j in range(1, st):
                o = o + p[..., A + j - 1 : A + j] * Vs[j]
            o = o.transpose(0, 1).reshape(C, NH * D)
            h_post = (res[a0:] if full else res) + self._lin("o_proj", o, g_anc)
            z = self.post_attention_layernorm(h_post)
            hid = h_post + self._lin("down_proj", F.silu(self._lin("gate_proj", z, g_anc)) * self._lin("up_proj", z, g_anc), g_anc)
            pr = self._lin("lm_head", self.norm(hid), g_anc).float().argmax(-1)
            prev_tok = pr + self.d2t[pr]
            tp = a + st + 1
            ok = ok & (tp < L) & (prev_tok == ids[tp.clamp(max=L - 1)])
            cnt += ok.long()

        return cnt[: L - P].cpu().numpy()


META, MM = {}, {}


def load_target(name: str):
    if name not in META:
        META[name] = json.loads(Path(INT_FEATS + f"{name}.json").read_text())
        MM[name] = np.memmap(INT_FEATS + f"{name}.bin", dtype=np.uint16, mode="r", shape=(META[name]["ntok"], 3 * H))
    return META[name]


def get_seq(name: str, part: str, j: int, device: str):
    s = load_target(name)[part][j]
    raw = np.ascontiguousarray(MM[name][s["off"] : s["off"] + s["L"]])
    h = torch.from_numpy(raw.view(np.int16)).to(device).view(torch.bfloat16)
    return torch.tensor(s["ids"], device=device, dtype=torch.long), h, s["P"]


def evaluate(m: NovelEagle3, names: list[str], device: str, max_test: int = 128) -> dict[str, float]:
    m.eval()
    res = {}
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
        for n in names:
            nt = min(max_test, len(load_target(n)["test"]))
            toks = steps = 0
            for j in range(nt):
                t, st = tau_from_acc(m.accept_lengths(*get_seq(n, "test", j, device), k=5))
                toks += t
                steps += st
            res[n] = toks / max(steps, 1)
    return res


def log_tsv(row: dict):
    header = "timestamp\tbench\tarm\tseed\tbs\tlr\tparams_m\tpeak_gib\ts_per_step\tgeomean_tau\tper_target_summary\tnote\n"
    if not TSV_PATH.exists():
        TSV_PATH.write_text(header)
    line = "\t".join(str(row[k]) for k in header.strip().split("\t")) + "\n"
    with open(TSV_PATH, "a") as f:
        f.write(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("seed", type=int, default=0, nargs="?")
    ap.add_argument("--bs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ep", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    arm = args.arm
    proto_mode = "none"
    if arm == "proto_moe_frozen":
        proto_mode = "frozen"
    elif arm == "proto_moe_lmhead":
        proto_mode = "lmhead"
    elif arm == "proto_moe_full":
        proto_mode = "full"
    elif arm == "proto_moe_top1":
        proto_mode = "top1"
    elif arm == "proto_v2_full":
        proto_mode = "v2_full"
    elif arm == "proto_v2_lmhead":
        proto_mode = "v2_lmhead"
    elif arm == "proto_v2_frozen":
        proto_mode = "v2_frozen"

    use_moe = arm in ("subspace_moe", "subspace_moe_r32", "subspace_moe_slowtrunk", "combo_moe")
    freeze_trunk = arm in ("subspace_moe", "subspace_moe_r32", "combo_moe", "proto_moe_frozen", "proto_moe_top1", "proto_v2_frozen")
    lora_rank = 32 if arm == "subspace_moe_r32" else 16
    use_anchor_inj = arm in ("anchor_inj", "combo_moe", "combo_full")
    state_align_w = 0.25 if arm in ("state_align", "combo_moe", "combo_full") else 0.0
    margin_w = 0.20 if arm in ("onpolicy_margin", "combo_moe", "combo_full") else 0.0
    own_draft_prob = 0.35 if arm in ("onpolicy_margin", "combo_moe", "combo_full") else 0.0
    do_debias = arm in ("lmhead_debias", "combo_full")
    do_pcgrad = arm in ("pcgrad", "combo_moe", "combo_full")

    m = NovelEagle3(
        use_moe=use_moe,
        proto_mode=proto_mode,
        num_experts=8,
        lora_rank=lora_rank,
        freeze_trunk=freeze_trunk,
        use_anchor_inj=use_anchor_inj,
        device=args.device,
    )
    if arm == "lmhead_frozen":
        m.lm_head.weight.requires_grad_(False)

    # Parameter groups: higher LR for zero-init new modules (MoE LoRA, router, anchor_inj)
    trunk_ps, new_ps = [], []
    for k, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if any(x in k for x in ("lora_A", "lora_B", "shared_A", "shared_B", "router", "anchor_inj")):
            new_ps.append(p)
        else:
            trunk_ps.append(p)

    ntr = sum(p.numel() for p in trunk_ps) + sum(p.numel() for p in new_ps)
    ntot = sum(p.numel() for p in m.parameters())
    print(f"[eagle:{arm}] seed={args.seed} bs={args.bs} lr={args.lr} trainable={ntr/1e6:.1f}M/{ntot/1e6:.1f}M", flush=True)

    dt = 0.0
    peak = 0.0
    if arm != "frozen":
        rng = random.Random(args.seed)
        flat = []
        for e in range(args.ep):
            ep_items = []
            for n in TARGETS_10:
                N = len(load_target(n)["train"])
                if args.max_train > 0:
                    N = min(N, args.max_train)
                ep_items.extend([(n, j) for j in range(N)])
            rng.shuffle(ep_items)
            flat.extend(ep_items)
        batches = [flat[i : i + args.bs] for i in range(0, len(flat) - args.bs + 1, args.bs)]

        if isinstance(m.router, SubspaceProtoRouter):
            # Unsupervised zero-ID prototype seeding from unlabeled warmup sequences (pure L33 geometry!)
            warm_rng = random.Random(args.seed + 999)
            warm_sample = warm_rng.sample(flat[: len(flat) // args.ep], min(500, len(flat) // args.ep))
            seq_means = []
            warm_labels = []
            with torch.no_grad():
                for nm, j in warm_sample:
                    _, h_w, P_w = get_seq(nm, "train", j, args.device)
                    if m.router.pca_dim > 0:
                        seq_means.append(h_w[max(0, P_w - 2) :, 2 * H : 3 * H].float().mean(dim=0))
                    else:
                        seq_means.append(h_w[:, 2 * H : 3 * H].float().mean(dim=0))
                    warm_labels.append(nm)
                X_w = torch.stack(seq_means, dim=0)
                m.router.seed_from_features(X_w)
                # Diagnostic only: measure unsupervised emergent purity across the 10 targets!
                g_w, _ = m.router(X_w)
                top1 = g_w.argmax(dim=-1).cpu().numpy()
                purity_hits = 0
                for e_id in range(m.router.num_experts):
                    mask = top1 == e_id
                    if mask.any():
                        counts = {}
                        for lbl, hit in zip(warm_labels, mask):
                            if hit:
                                counts[lbl] = counts.get(lbl, 0) + 1
                        purity_hits += max(counts.values())
                print(f"  [SubspaceProtoRouter] Unsupervised L33 cluster purity = {purity_hits}/{len(warm_labels)} ({100*purity_hits/len(warm_labels):.1f}%)", flush=True)

        # LR: for frozen-trunk MoE, standard LoRA LR 5e-4 works best; v2 uses regularized 1.5e-4 on full, 3e-4 on frozen
        groups = []
        if trunk_ps:
            tlr = args.lr * 0.3 if arm == "subspace_moe_slowtrunk" else args.lr
            groups.append({"params": trunk_ps, "lr": tlr, "base_lr": tlr, "weight_decay": 0.0})
        if new_ps:
            if proto_mode.startswith("v2_"):
                nlr = 3e-4 if freeze_trunk else 1.5e-4
                wd = 0.01
            else:
                nlr = 5e-4 if (use_moe or proto_mode != "none" or freeze_trunk) else 3e-4
                wd = 0.0
            groups.append({"params": new_ps, "lr": nlr, "base_lr": nlr, "weight_decay": wd})
        all_ps = trunk_ps + new_ps
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, fused=(args.device != "cpu"))

        if args.device != "cpu":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        m.train()
        conflict_count = 0

        for step_i, batch in enumerate(batches):
            f_lr = min(1.0, (step_i + 1) / min(20, max(1, len(batches) // 10))) * (0.5 + 0.5 * math.cos(math.pi * step_i / len(batches)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f_lr

            if do_pcgrad and len(batch) >= 2:
                mid = len(batch) // 2
                halves = [batch[:mid], batch[mid:]]
                grads_h = []
                for h_batch in halves:
                    opt.zero_grad(set_to_none=True)
                    n_tok = 0
                    for nm, j in h_batch:
                        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"):
                            loss, k_tok = m.compute_loss(
                                *get_seq(nm, "train", j, args.device),
                                state_align_w=state_align_w,
                                margin_w=margin_w,
                                own_draft_prob=own_draft_prob,
                            )
                        if k_tok:
                            loss.backward()
                            n_tok += k_tok
                    sc_inv = 1.0 / max(n_tok, 1)
                    grads_h.append([p.grad.detach().clone().mul_(sc_inv) if p.grad is not None else None for p in all_ps])
                comb, cos = apply_agem_projection(grads_h[0], grads_h[1], fresh_weight=0.5)
                if cos < 0:
                    conflict_count += 1
                opt.zero_grad(set_to_none=True)
                for p, g_val in zip(all_ps, comb):
                    if g_val is not None:
                        p.grad = g_val
            else:
                opt.zero_grad(set_to_none=True)
                n_tok = 0
                for nm, j in batch:
                    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"):
                        loss, k_tok = m.compute_loss(
                            *get_seq(nm, "train", j, args.device),
                            state_align_w=state_align_w,
                            margin_w=margin_w,
                            own_draft_prob=own_draft_prob,
                        )
                    if k_tok:
                        loss.backward()
                        n_tok += k_tok
                if n_tok > 0:
                    for p in all_ps:
                        if p.grad is not None:
                            p.grad.div_(n_tok)

            if do_debias and isinstance(m.lm_head, nn.Linear) and m.lm_head.weight.grad is not None:
                debias_lm_head_grad(m.lm_head.weight)

            torch.nn.utils.clip_grad_norm_([p for p in all_ps if p.grad is not None], 1.0)
            opt.step()

            if step_i % max(1, len(batches) // 5) == 0:
                print(f"  step {step_i}/{len(batches)} elapsed={time.time()-t0:.1f}s", flush=True)

        if args.device != "cpu":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
        dt = (time.time() - t0) / max(len(batches), 1)
        if do_pcgrad:
            print(f"  pcgrad conflicts resolved: {conflict_count}/{len(batches)}", flush=True)

    res = evaluate(m, TARGETS_10, args.device, max_test=args.max_test)
    gm = math.exp(sum(math.log(v) for v in res.values()) / len(res))
    summary = " ".join(f"{k}={v:.3f}" for k, v in res.items())
    print(f"[RESULT eagle:{arm} bs={args.bs} s={args.seed}] geomean={gm:.4f} peak={peak:.2f}GiB {dt:.3f}s/step | {summary}", flush=True)

    tag = f"eagle10_{arm}_b{args.bs}_lr{args.lr:g}_s{args.seed}"
    payload = dict(arm=arm, seed=args.seed, bs=args.bs, lr=args.lr, trainable_m=round(ntr / 1e6, 2), peak_gib=round(peak, 2), s_per_step=round(dt, 4), geomean=gm, per_target=res)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(payload, indent=2))
    log_tsv(dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        bench=f"eagle10_b{args.bs}",
        arm=arm,
        seed=args.seed,
        bs=args.bs,
        lr=args.lr,
        params_m=round(ntr / 1e6, 1),
        peak_gib=round(peak, 2),
        s_per_step=round(dt, 3),
        geomean_tau=round(gm, 4),
        per_target_summary=f"rem={res['remora']:.3f},ch={res['chinese']:.3f},fr={res['french']:.3f},js={res['json']:.3f},pi={res['pirate']:.3f}",
        note=tag,
    ))


if __name__ == "__main__":
    main()
