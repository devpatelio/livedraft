"""Track 1 Mechanistic Audit (CPU-only, multi-threaded):
Part A: Weight-delta SVD anatomy (once_dflash_k7 - z-lab, once_eagle/adv_eagle - RedHat).
Part B: Multi-LoRA feature subspace geometry across 21 adapters + shift math/code (feats5).
Part C: DFlash internal per-head ctx-vs-own attention mass, head tenant Fisher ratio,
        and block-position (p=0..7) tenant linear-probe accuracy.
"""

from __future__ import annotations

import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

torch.set_num_threads(min(64, os.cpu_count() or 32))

HUB = "/mnt/work/dev_patel/lora_research/hf/hub/"
FEATS5 = "/dev/shm/dev_patel_pool/feats5/"
LD_DIR = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/"
OUT_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PUBLIC_16 = [
    "remora", "torch", "medical", "thinking", "esgpt", "reasongen",
    "worker", "inquirer", "homeomix", "homeopure", "tmf", "codegrpo",
    "magicoder", "ifollow", "threads", "thinksafe",
]
STYLE_5 = ["json", "chinese", "french", "pirate", "terse"]
DFLASH_LAYERS = [1, 9, 17, 25, 33]
H = 4096


def load_st(path: str) -> dict[str, torch.Tensor]:
    p = Path(path)
    files = sorted(p.glob("*.safetensors"))
    out = {}
    for f in files:
        out |= load_file(str(f))
    return out


def svd_energy_ranks(mat: torch.Tensor, ranks=(8, 16, 32, 64, 128)) -> dict[str, float]:
    # Randomized/exact SVD on CPU float32
    x = mat.float()
    if min(x.shape) > 1024:
        # Use torch.svd_lowrank for speed on huge matrices, exact energy via Frobenius norm
        q = min(256, min(x.shape))
        _, s, _ = torch.svd_lowrank(x, q=q, niter=4)
        tot = float((x * x).sum().item())
    else:
        s = torch.linalg.svdvals(x)
        tot = float((s * s).sum().item())
    if tot < 1e-20:
        return {f"r{r}": 0.0 for r in ranks}
    cs = torch.cumsum(s * s, 0) / tot
    out = {}
    for r in ranks:
        idx = min(r, len(cs)) - 1
        out[f"r{r}"] = round(float(cs[idx].item()), 4)
    # Effective rank (entropy of singular values^2)
    p = (s * s) / (tot + 1e-20)
    p = p[p > 1e-12]
    out["erank_top"] = round(float(torch.exp(-(p * p.log()).sum()).item()), 1)
    return out


def part_a_weight_deltas() -> dict:
    print("\n=== PART A: Weight-Delta SVD Anatomy ===", flush=True)
    t0 = time.time()
    results = {}

    df_pub_path = glob.glob(HUB + "models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/")[0]
    df_once_path = LD_DIR + "once_dflash_k7"
    e3_pub_path = glob.glob(HUB + "models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/*/")[0]
    e3_adv_path = LD_DIR + "adv_eagle"

    pairs = [
        ("dflash_once_vs_pub", df_pub_path, df_once_path, DFLASH_LAYERS),
        ("eagle3_adv_vs_pub", e3_pub_path, e3_adv_path, [2, 18, 33]),
    ]
    if Path(LD_DIR + "once_eagle/model.safetensors").exists():
        pairs.append(("eagle3_once_vs_pub", e3_pub_path, LD_DIR + "once_eagle", [2, 18, 33]))

    for label, pub_p, tr_p, layer_ids in pairs:
        pub = load_st(pub_p)
        tr = load_st(tr_p)
        info = {}
        print(f"\n[{label}]", flush=True)
        for k in sorted(tr):
            if k not in pub or not tr[k].is_floating_point() or "embed_tokens" in k:
                continue
            w0, w1 = pub[k].float(), tr[k].float()
            if w0.shape != w1.shape:
                continue
            dw = w1 - w0
            n0 = float(w0.norm().item())
            nd = float(dw.norm().item())
            rel = nd / (n0 + 1e-12)
            entry = {"shape": list(w0.shape), "rel_delta": round(rel, 5), "delta_norm": round(nd, 4)}
            if dw.ndim == 2 and min(dw.shape) >= 64:
                entry["svd"] = svd_energy_ranks(dw)
            if k == "fc.weight":
                # Split by target layer columns
                per_l = {}
                for idx, lid in enumerate(layer_ids):
                    sl0 = w0[:, idx * H : (idx + 1) * H]
                    sld = dw[:, idx * H : (idx + 1) * H]
                    per_l[f"L{lid}"] = {
                        "rel": round(float(sld.norm() / (sl0.norm() + 1e-12)), 5),
                        "frac_energy": round(float((sld * sld).sum() / ((dw * dw).sum() + 1e-12)), 4),
                    }
                entry["per_target_layer"] = per_l
            if any(k.endswith(s) for s in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")):
                # Per-head delta concentration (head_dim=128)
                hd = 128
                if k.endswith("o_proj.weight"):
                    nh = dw.shape[1] // hd
                    hd_norms = [float(dw[:, h * hd : (h + 1) * hd].norm().item()) for h in range(nh)]
                else:
                    nh = dw.shape[0] // hd
                    hd_norms = [float(dw[h * hd : (h + 1) * hd, :].norm().item()) for h in range(nh)]
                arr = np.array(hd_norms)
                entry["head_cv"] = round(float(arr.std() / (arr.mean() + 1e-12)), 3)
                entry["head_max_over_min"] = round(float(arr.max() / (arr.min() + 1e-12)), 2)
                entry["top4_heads"] = [int(i) for i in np.argsort(-arr)[:4]]
            info[k] = entry
            if k == "fc.weight" or k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "down_proj.weight", "lm_head.weight")):
                svd_s = f" svd={entry.get('svd', {})}" if "svd" in entry else ""
                extra = f" layers={entry['per_target_layer']}" if "per_target_layer" in entry else ""
                hinfo = f" head_cv={entry['head_cv']} max/min={entry['head_max_over_min']}" if "head_cv" in entry else ""
                print(f"  {k:40s} rel={rel:.4f}{svd_s}{hinfo}{extra}", flush=True)
        results[label] = info

    print(f"Part A done in {time.time()-t0:.1f}s", flush=True)
    return results


def ridge_probe_acc(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, n_cls: int, lam: float = 10.0) -> float:
    # Multi-class ridge regression in float64 (super fast on CPU)
    mu = Xtr.mean(0, keepdims=True)
    Xtr = Xtr - mu
    Xte = Xte - mu
    Ytr = np.zeros((len(ytr), n_cls), dtype=np.float64)
    Ytr[np.arange(len(ytr)), ytr] = 1.0
    # Dual or primal depending on N vs D
    N, D = Xtr.shape
    if N >= D:
        A = Xtr.T @ Xtr + lam * np.eye(D)
        W = np.linalg.solve(A, Xtr.T @ Ytr)
        preds = (Xte @ W).argmax(1)
    else:
        K = Xtr @ Xtr.T + lam * np.eye(N)
        alpha = np.linalg.solve(K, Ytr)
        preds = ((Xte @ Xtr.T) @ alpha).argmax(1)
    return float((preds == yte).mean())


def part_b_feature_geometry() -> dict:
    print("\n=== PART B: Multi-LoRA Feature Subspace Geometry (feats5) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(0)

    # Load up to 40 train and 40 test sequences per adapter, sample 16 answer tokens per sequence
    sources = PUBLIC_16 + STYLE_5 + ["base_g"]
    per_layer_tr = {l: [] for l in range(5)}
    per_layer_te = {l: [] for l in range(5)}
    y_tr, y_te = [], []
    seq_tr = {l: [] for l in range(5)}
    seq_te = {l: [] for l in range(5)}
    sy_tr, sy_te = [], []
    adapter_names = []

    def load_seq_feats(name: str, mm, rows: list[dict], cls_id: int, is_test: bool, max_seqs: int = 40, toks_per_seq: int = 16):
        chosen = rows[:max_seqs]
        for s in chosen:
            P, L, off = s["P"], s["L"], s["off"]
            if L - P < 8:
                continue
            pos = rng.choice(np.arange(P, L), size=min(toks_per_seq, L - P), replace=False)
            raw = np.array(mm[off + pos])  # [T, 5*H] uint16
            h = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).float().numpy().reshape(-1, 5, H)
            for l in range(5):
                hl = h[:, l, :]
                if is_test:
                    per_layer_te[l].append(hl)
                    seq_te[l].append(hl.mean(0))
                else:
                    per_layer_tr[l].append(hl)
                    seq_tr[l].append(hl.mean(0))
            if is_test:
                y_te.extend([cls_id] * len(pos))
                sy_te.append(cls_id)
            else:
                y_tr.extend([cls_id] * len(pos))
                sy_tr.append(cls_id)

    for name in sources:
        jf = Path(FEATS5 + f"{name}.json")
        if not jf.exists():
            continue
        meta = json.loads(jf.read_text())
        mm = np.memmap(FEATS5 + f"{name}.bin", dtype=np.uint16, mode="r", shape=(meta["ntok"], 5 * H))
        cls_id = len(adapter_names)
        adapter_names.append(name)
        if meta.get("train") and meta.get("test"):
            load_seq_feats(name, mm, meta["train"], cls_id, False)
            load_seq_feats(name, mm, meta["test"], cls_id, True)
        else:
            rows = meta.get("test") or meta.get("r", [])
            mid = len(rows) // 2
            load_seq_feats(name, mm, rows[:mid], cls_id, False)
            load_seq_feats(name, mm, rows[mid:], cls_id, True)

    # Also add shift math and shift code as separate regime classes
    shift_jf = Path(FEATS5 + "shift.json")
    if shift_jf.exists():
        meta = json.loads(shift_jf.read_text())
        mm = np.memmap(FEATS5 + "shift.bin", dtype=np.uint16, mode="r", shape=(meta["ntok"], 5 * H))
        for src_tag in ("math", "lcb"):
            rows = [r for r in meta["r"] if r.get("src") == src_tag]
            if len(rows) >= 10:
                cls_id = len(adapter_names)
                adapter_names.append(f"shift_{src_tag}")
                mid = len(rows) // 2
                load_seq_feats(src_tag, mm, rows[:mid], cls_id, False, max_seqs=30, toks_per_seq=24)
                load_seq_feats(src_tag, mm, rows[mid:], cls_id, True, max_seqs=30, toks_per_seq=24)

    n_cls = len(adapter_names)
    y_tr = np.array(y_tr, dtype=np.int64)
    y_te = np.array(y_te, dtype=np.int64)
    sy_tr = np.array(sy_tr, dtype=np.int64)
    sy_te = np.array(sy_te, dtype=np.int64)

    out = {"classes": adapter_names, "n_tok_train": len(y_tr), "n_tok_test": len(y_te), "layers": {}}
    base_idx = adapter_names.index("base_g") if "base_g" in adapter_names else None

    for l, lid in enumerate(DFLASH_LAYERS):
        Xtr = np.concatenate(per_layer_tr[l], 0).astype(np.float64)
        Xte = np.concatenate(per_layer_te[l], 0).astype(np.float64)
        SXtr = np.stack(seq_tr[l], 0).astype(np.float64)
        SXte = np.stack(seq_te[l], 0).astype(np.float64)

        # Fisher discriminant ratio: tr(S_B) / tr(S_W)
        gmu = Xtr.mean(0)
        centroids = np.stack([Xtr[y_tr == c].mean(0) for c in range(n_cls)], 0)
        sb = float(np.mean(np.sum((centroids - gmu) ** 2, 1)))
        sw = float(np.mean([np.mean(np.sum((Xtr[y_tr == c] - centroids[c]) ** 2, 1)) for c in range(n_cls)]))
        fisher = sb / (sw + 1e-12)

        # PCA spectrum of centroids
        cc = centroids - centroids.mean(0, keepdims=True)
        sv = np.linalg.svd(cc, compute_uv=False)
        ev = np.cumsum(sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        pca_dims = {
            "d50": int(np.searchsorted(ev, 0.50) + 1),
            "d80": int(np.searchsorted(ev, 0.80) + 1),
            "d90": int(np.searchsorted(ev, 0.90) + 1),
            "d95": int(np.searchsorted(ev, 0.95) + 1),
            "top4_var": round(float(ev[min(3, len(ev) - 1)]), 3),
            "top8_var": round(float(ev[min(7, len(ev) - 1)]), 3),
        }

        tok_acc = ridge_probe_acc(Xtr, y_tr, Xte, y_te, n_cls, lam=100.0)
        seq_acc = ridge_probe_acc(SXtr, sy_tr, SXte, sy_te, n_cls, lam=10.0)

        # Also test compressed low-rank PCA routing (dims 16, 32, 64) on seq means
        _, _, vt = np.linalg.svd(SXtr - SXtr.mean(0, keepdims=True), full_matrices=False)
        lowrank_acc = {}
        for d in (16, 32, 64):
            Pmat = vt[:d].T
            lowrank_acc[f"d{d}"] = round(ridge_probe_acc(SXtr @ Pmat, sy_tr, SXte @ Pmat, sy_te, n_cls, lam=1.0), 4)

        layer_entry = {
            "fisher_ratio": round(fisher, 4),
            "tok_probe_acc": round(tok_acc, 4),
            "seq_probe_acc": round(seq_acc, 4),
            "centroid_pca": pca_dims,
            "seq_lowrank_probe": lowrank_acc,
        }

        if lid == 33 and base_idx is not None:
            # Cosine similarity of adapter shifts relative to base_g
            shifts = centroids - centroids[base_idx : base_idx + 1]
            norms = np.linalg.norm(shifts, axis=1, keepdims=True) + 1e-12
            cos = (shifts / norms) @ (shifts / norms).T
            # Print top-3 nearest neighbors for key adapters
            nn_map = {}
            for c_name in ("remora", "chinese", "french", "json", "pirate", "codegrpo", "medical", "shift_math", "shift_lcb"):
                if c_name in adapter_names:
                    ci = adapter_names.index(c_name)
                    order = np.argsort(-cos[ci])
                    nn_map[c_name] = [(adapter_names[j], round(float(cos[ci, j]), 3)) for j in order if j not in (ci, base_idx)][:4]
            layer_entry["shift_neighbors"] = nn_map

        out["layers"][f"L{lid}"] = layer_entry
        print(
            f"  L{lid:2d}: fisher={fisher:.4f} tok_acc={tok_acc:.3f} seq_acc={seq_acc:.3f} "
            f"centroid_pca={pca_dims} lowrank_seq={lowrank_acc}",
            flush=True,
        )

    if "shift_neighbors" in out["layers"].get("L33", {}):
        print("  L33 shift nearest neighbors (cos sim of mu_a - mu_base):", flush=True)
        for k, v in out["layers"]["L33"]["shift_neighbors"].items():
            print(f"    {k:12s} -> {v}", flush=True)

    print(f"Part B done in {time.time()-t0:.1f}s", flush=True)
    return out


def part_c_dflash_head_and_pos_probe() -> dict:
    print("\n=== PART C: DFlash Internal Per-Head & Block-Position Probe (CPU) ===", flush=True)
    t0 = time.time()

    df_pub_path = glob.glob(HUB + "models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/")[0]
    df_once_path = LD_DIR + "once_dflash_k7"
    base_path = glob.glob(HUB + "models--Qwen--Qwen3-8B/snapshots/*/")[0]
    idx = json.loads((Path(base_path) / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(base_path + idx["model.embed_tokens.weight"], "pt", device="cpu") as f:
        embed = f.get_tensor("model.embed_tokens.weight").float()

    # Load 10 diverse adapters, 8 test sequences each (4 train / 4 test for position probe), 4 blocks per seq
    probe_adapters = ["remora", "torch", "medical", "codegrpo", "json", "chinese", "french", "pirate", "terse", "base_g"]
    probe_adapters = [a for a in probe_adapters if Path(FEATS5 + f"{a}.json").exists()]
    K = 7
    MASK = 151669
    NH, NKV, D = 32, 8, 128
    R = NH // NKV
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D))

    def rms(x, w, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope(x, pos):
        # x: [T, heads, D], pos: [T]
        f = pos.float()[:, None] * inv_freq
        e = torch.cat([f, f], -1)[:, None, :]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return x * e.cos() + torch.cat([-b, a], -1) * e.sin()

    # Collect sequences
    rng = np.random.default_rng(42)
    samples = []  # (cls_id, seq_idx_in_cls, ids, feats [L, 5*H], P, start_positions)
    for ci, name in enumerate(probe_adapters):
        meta = json.loads(Path(FEATS5 + f"{name}.json").read_text())
        mm = np.memmap(FEATS5 + f"{name}.bin", dtype=np.uint16, mode="r", shape=(meta["ntok"], 5 * H))
        rows = meta.get("test", meta.get("r", []))
        got = 0
        for s in rows:
            P, L, off = s["P"], s["L"], s["off"]
            if L - P < 40 or L > 640:
                continue
            # Truncate to max 512 tokens for fast CPU forward
            L_use = min(L, P + 128)
            ids = torch.tensor(s["ids"][:L_use], dtype=torch.long)
            raw = np.array(mm[off : off + L_use])
            h = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).float()
            # Pick 4 evenly spaced block starts in answer
            c = np.linspace(P + 8, L_use - K - 2, 4, dtype=int)
            samples.append((ci, got, ids, h, P, c))
            got += 1
            if got >= 10:
                break

    print(f"  Loaded {len(samples)} sequences across {len(probe_adapters)} adapters", flush=True)

    results = {"adapters": probe_adapters, "models": {}}

    for tag, ckpt_path in [("dflash_pub", df_pub_path), ("dflash_once", df_once_path)]:
        sd = {k: v.float() for k, v in load_st(ckpt_path).items()}
        # Accumulators
        # ctx_attn_mass[layer, head, pos_in_block]
        ctx_mass_sum = np.zeros((5, NH, K + 1), dtype=np.float64)
        ctx_mass_cnt = 0
        # Per-layer, per-head output representations averaged over answer blocks: list of (cls_id, seq_i, [NH, D])
        head_reps = [[[] for _ in range(NH)] for _ in range(5)]
        # Final pre-unembed representations per block position p=0..K: pos_reps[p] -> list of (cls_id, seq_i, [H])
        pos_reps = [[] for _ in range(K + 1)]
        layer_pos_reps = [[[] for _ in range(K + 1)] for _ in range(5)]

        with torch.no_grad():
            for ci, si, ids, h, P, starts in samples:
                A = int(starts[-1])
                M = len(starts)
                b = K + 1
                ctx = rms(F.linear(h[:A], sd["fc.weight"]), sd["hidden_norm.weight"])  # [A, H]
                tok = torch.full((M, b), MASK, dtype=torch.long)
                tok[:, 0] = ids[starts]
                x = embed[tok].view(M * b, H)
                pos = torch.tensor(starts[:, None] + np.arange(b)[None, :], dtype=torch.long).view(-1)
                apos = torch.arange(A, dtype=torch.long)

                # Attention mask [M*b, A + M*b]
                s0 = torch.tensor(starts, dtype=torch.long)
                mc = (apos[None, :] < s0[:, None]).repeat_interleave(b, 0)
                own = torch.eye(M, dtype=torch.bool).repeat_interleave(b, 0).repeat_interleave(b, 1)
                mask = torch.cat([mc, own], -1)  # [M*b, A + M*b]

                for l in range(5):
                    p = f"layers.{l}."
                    z = rms(x, sd[p + "input_layernorm.weight"])
                    q = rope(rms(F.linear(z, sd[p + "self_attn.q_proj.weight"]).view(M * b, NH, D), sd[p + "self_attn.q_norm.weight"]), pos)
                    k_ctx = rope(rms(F.linear(ctx, sd[p + "self_attn.k_proj.weight"]).view(A, NKV, D), sd[p + "self_attn.k_norm.weight"]), apos)
                    k_own = rope(rms(F.linear(z, sd[p + "self_attn.k_proj.weight"]).view(M * b, NKV, D), sd[p + "self_attn.k_norm.weight"]), pos)
                    k_all = torch.cat([k_ctx, k_own], 0).repeat_interleave(R, 1)  # [A+Mb, NH, D]
                    v_ctx = F.linear(ctx, sd[p + "self_attn.v_proj.weight"]).view(A, NKV, D)
                    v_own = F.linear(z, sd[p + "self_attn.v_proj.weight"]).view(M * b, NKV, D)
                    v_all = torch.cat([v_ctx, v_own], 0).repeat_interleave(R, 1)

                    # Compute explicit attention weights [NH, M*b, A+Mb]
                    scores = torch.einsum("qhd,khd->hqk", q, k_all) / math.sqrt(D)
                    scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
                    attn = torch.softmax(scores, dim=-1)
                    # ctx mass per head & block position
                    cm = attn[:, :, :A].sum(-1).view(NH, M, b).mean(1).numpy()  # [NH, b]
                    ctx_mass_sum[l] += cm
                    out_h = torch.einsum("hqk,khd->qhd", attn, v_all)  # [M*b, NH, D]
                    # Store mean head output over mask positions 1..K for this sequence
                    out_m = out_h.view(M, b, NH, D)[:, 1:, :, :].mean(dim=(0, 1)).numpy()  # [NH, D]
                    for hh in range(NH):
                        head_reps[l][hh].append((ci, si, out_m[hh]))

                    x = x + F.linear(out_h.reshape(M * b, NH * D), sd[p + "self_attn.o_proj.weight"])
                    z2 = rms(x, sd[p + "post_attention_layernorm.weight"])
                    mlp = F.linear(F.silu(F.linear(z2, sd[p + "mlp.gate_proj.weight"])) * F.linear(z2, sd[p + "mlp.up_proj.weight"]), sd[p + "mlp.down_proj.weight"])
                    x = x + mlp

                    # Mean layer output per block position
                    xv = x.view(M, b, H).mean(0).numpy()
                    for pos_i in range(b):
                        layer_pos_reps[l][pos_i].append((ci, si, xv[pos_i]))

                xf = rms(x, sd["norm.weight"]).view(M, b, H).mean(0).numpy()
                for pos_i in range(b):
                    pos_reps[pos_i].append((ci, si, xf[pos_i]))
                ctx_mass_cnt += 1

        ctx_mass = ctx_mass_sum / max(1, ctx_mass_cnt)  # [5, 32, 8]
        n_cls = len(probe_adapters)

        # Compute per-head Fisher ratio and ctx mass summary
        head_stats = []
        for l in range(5):
            l_fishers = []
            l_cm_mask = []
            for hh in range(NH):
                rows = head_reps[l][hh]
                X = np.stack([r[2] for r in rows], 0).astype(np.float64)
                y = np.array([r[0] for r in rows], dtype=np.int64)
                gmu = X.mean(0)
                cents = np.stack([X[y == c].mean(0) for c in range(n_cls)], 0)
                sb = float(np.mean(np.sum((cents - gmu) ** 2, 1)))
                sw = float(np.mean([np.mean(np.sum((X[y == c] - cents[c]) ** 2, 1)) for c in range(n_cls)]))
                l_fishers.append(sb / (sw + 1e-12))
                l_cm_mask.append(float(ctx_mass[l, hh, 1:].mean()))
            f_arr = np.array(l_fishers)
            cm_arr = np.array(l_cm_mask)
            corr = float(np.corrcoef(f_arr, cm_arr)[0, 1])
            head_stats.append({
                "layer": l,
                "ctx_mass_by_pos": [round(float(x), 3) for x in ctx_mass[l].mean(0)],
                "ctx_mass_head_min_med_max": [round(float(cm_arr.min()), 3), round(float(np.median(cm_arr)), 3), round(float(cm_arr.max()), 3)],
                "fisher_min_med_max": [round(float(f_arr.min()), 3), round(float(np.median(f_arr)), 3), round(float(f_arr.max()), 3)],
                "fisher_cv": round(float(f_arr.std() / (f_arr.mean() + 1e-12)), 3),
                "corr_fisher_ctxmass": round(corr, 3),
                "top6_tenant_heads": [int(i) for i in np.argsort(-f_arr)[:6]],
                "bottom6_tenant_heads": [int(i) for i in np.argsort(f_arr)[:6]],
            })
            print(
                f"  [{tag}] L{l}: ctx_mass(p0..p7)={head_stats[-1]['ctx_mass_by_pos']} "
                f"head_ctx={head_stats[-1]['ctx_mass_head_min_med_max']} "
                f"fisher={head_stats[-1]['fisher_min_med_max']} cv={head_stats[-1]['fisher_cv']} "
                f"r(fisher,ctx)={corr:+.2f}",
                flush=True,
            )

        # Position-wise tenant probe accuracy (disjoint split: si < 5 train, si >= 5 test)
        pos_accs = {}
        pos_fishers = {}
        for pos_i in range(K + 1):
            rows = pos_reps[pos_i]
            tr = [r for r in rows if r[1] < 5]
            te = [r for r in rows if r[1] >= 5]
            Xtr = np.stack([r[2] for r in tr], 0).astype(np.float64)
            ytr = np.array([r[0] for r in tr], dtype=np.int64)
            Xte = np.stack([r[2] for r in te], 0).astype(np.float64)
            yte = np.array([r[0] for r in te], dtype=np.int64)
            acc = ridge_probe_acc(Xtr, ytr, Xte, yte, n_cls, lam=10.0)
            Xall = np.concatenate([Xtr, Xte], 0)
            yall = np.concatenate([ytr, yte], 0)
            gmu = Xall.mean(0)
            cents = np.stack([Xall[yall == c].mean(0) for c in range(n_cls)], 0)
            sb = float(np.mean(np.sum((cents - gmu) ** 2, 1)))
            sw = float(np.mean([np.mean(np.sum((Xall[yall == c] - cents[c]) ** 2, 1)) for c in range(n_cls)]))
            pos_accs[f"p{pos_i}"] = round(acc, 3)
            pos_fishers[f"p{pos_i}"] = round(sb / (sw + 1e-12), 4)

        print(f"  [{tag}] Final norm pos_probe_acc (p0=known, p1..p7=masks): {pos_accs}", flush=True)
        print(f"  [{tag}] Final norm pos_fisher    (p0=known, p1..p7=masks): {pos_fishers}", flush=True)

        results["models"][tag] = {
            "head_stats": head_stats,
            "final_pos_probe_acc": pos_accs,
            "final_pos_fisher": pos_fishers,
        }

    print(f"Part C done in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    out = {
        "part_a": part_a_weight_deltas(),
        "part_b": part_b_feature_geometry(),
        "part_c": part_c_dflash_head_and_pos_probe(),
    }
    p = OUT_DIR / "track1_mech_audit.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full audit to {p}", flush=True)


if __name__ == "__main__":
    main()
