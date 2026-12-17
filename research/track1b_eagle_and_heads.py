"""Track 1b Mechanistic Audit (CPU-only):
1. Check EAGLE-3 lm_head rank-2 delta (vocab swap vs global shift).
2. EAGLE-3 internal depth-wise (step s=1..5) tenant linear-probe accuracy & Fisher ratio
   on the 10-target interference/feats/ dataset (testing whether EAGLE-3 loses tenant identity
   across autoregressive steps s=1..5!).
3. Inspect the exact top tenant-reading vs intra-block heads in DFlash from track1_mech_audit.json.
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
from safetensors.torch import load_file

torch.set_num_threads(min(64, os.cpu_count() or 32))

HUB = "/mnt/work/dev_patel/lora_research/hf/hub/"
LD_DIR = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/"
INT_FEATS = "/mnt/work/dev_patel/lora_research/specdecode/probe/interference/feats/"
OUT_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/out")


def load_st(path: str) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        out |= load_file(str(f))
    return out


def ridge_probe_acc(Xtr, ytr, Xte, yte, n_cls, lam=10.0):
    mu = Xtr.mean(0, keepdims=True)
    Xtr, Xte = Xtr - mu, Xte - mu
    Ytr = np.zeros((len(ytr), n_cls), dtype=np.float64)
    Ytr[np.arange(len(ytr)), ytr] = 1.0
    N, D = Xtr.shape
    if N >= D:
        W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(D), Xtr.T @ Ytr)
        preds = (Xte @ W).argmax(1)
    else:
        alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(N), Ytr)
        preds = ((Xte @ Xtr.T) @ alpha).argmax(1)
    return float((preds == yte).mean())


def main():
    t0 = time.time()
    e3_pub_path = glob.glob(HUB + "models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/*/")[0]
    pub = load_st(e3_pub_path)
    once = load_st(LD_DIR + "once_eagle")
    adv = load_st(LD_DIR + "adv_eagle")

    print("=== 1. EAGLE-3 lm_head Rank-2 Diagnosis ===", flush=True)
    for tag, sd in [("once_eagle", once), ("adv_eagle", adv)]:
        same_d2t = torch.equal(pub["d2t"], sd["d2t"]) if "d2t" in sd else "no d2t"
        dw = sd["lm_head.weight"].float() - pub["lm_head.weight"].float()
        _, s, _ = torch.svd_lowrank(dw, q=16, niter=4)
        tot = float((dw * dw).sum().item())
        top5 = [round(float((s[i] ** 2) / tot), 4) for i in range(5)]
        # Check mean row shift vs zero-mean dw
        dw_c = dw - dw.mean(0, keepdim=True)
        frac_mean = 1.0 - float((dw_c * dw_c).sum().item()) / (tot + 1e-12)
        row_norms = dw.norm(dim=1)
        print(
            f"  {tag}: same_d2t={same_d2t}, top5_sv_energy={top5}, "
            f"frac_from_col_mean={frac_mean:.4f}, row_norm(min/med/p99/max)="
            f"{row_norms.min():.3f}/{row_norms.median():.3f}/{row_norms.quantile(0.99):.3f}/{row_norms.max():.3f}",
            flush=True,
        )

    print("\n=== 2. EAGLE-3 Step-by-Step (s=1..5) Tenant Identity Probe (10 interference targets) ===", flush=True)
    targets = ["base_g", "chinese", "french", "json", "pirate", "remora", "terse", "torch"]
    targets = [t for t in targets if Path(INT_FEATS + f"{t}.json").exists()]
    H, NH, NKV, D = 4096, 32, 8, 128
    R = NH // NKV
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D))

    def rms(x, w, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope(x, pos):
        f = pos.float()[:, None] * inv_freq
        e = torch.cat([f, f], -1)[:, None, :]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return x * e.cos() + torch.cat([-b, a], -1) * e.sin()

    samples = []
    for ci, name in enumerate(targets):
        meta = json.loads(Path(INT_FEATS + f"{name}.json").read_text())
        mm = np.memmap(INT_FEATS + f"{name}.bin", dtype=np.uint16, mode="r", shape=(meta["ntok"], 3 * H))
        got = 0
        for s in meta["test"]:
            P, L, off = s["P"], s["L"], s["off"]
            if L - P < 40 or L > 640:
                continue
            L_use = min(L, P + 128)
            ids = torch.tensor(s["ids"][:L_use], dtype=torch.long)
            raw = np.array(mm[off : off + L_use])
            h3 = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).float()
            anchors = np.linspace(P + 8, L_use - 8, 8, dtype=int)
            samples.append((ci, got, ids, h3, P, anchors))
            got += 1
            if got >= 12:
                break
    print(f"  Loaded {len(samples)} sequences across {len(targets)} targets", flush=True)

    results = {"targets": targets, "models": {}}
    for tag, sd_raw in [("eagle3_pub", pub), ("eagle3_adv", adv)]:
        sd = {k: v.float() for k, v in sd_raw.items() if v.is_floating_point()}
        d2t = sd_raw["d2t"].long()
        # Collect step s=0 (fc(h3) anchor) and steps s=1..5 (drafter hidden state hid, both teacher-forced and own-drafted!)
        for mode in ("own_draft", "teacher_forced"):
            step_reps = [[] for _ in range(6)]  # 0=fc(h3), 1..5=steps 1..5
            head_reps = [[] for _ in range(NH)]  # step 1 per-head outputs
            with torch.no_grad():
                for ci, si, ids, h3, P, anchors in samples:
                    A = int(anchors[-1]) + 1
                    C = len(anchors)
                    at = torch.tensor(anchors, dtype=torch.long)
                    fused = F.linear(h3[:A], sd["fc.weight"])  # [A, H]
                    step_reps[0].append((ci, si, fused[at].mean(0).numpy()))

                    # Layer 0 weights
                    p = "layers.0."
                    w_in = sd[p + "input_layernorm.weight"]
                    w_hn = sd[p + "hidden_norm.weight"]
                    w_pn = sd[p + "post_attention_layernorm.weight"]
                    wq, wk, wv, wo = sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"], sd[p + "self_attn.v_proj.weight"], sd[p + "self_attn.o_proj.weight"]
                    wg, wu, wd = sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"], sd[p + "mlp.down_proj.weight"]
                    wn, wlm, emb = sd["norm.weight"], sd["lm_head.weight"], sd["embed_tokens.weight"]

                    # Step 1 keys/vals over 0..A-1
                    h_norm0 = rms(fused, w_hn)
                    x0 = torch.cat([rms(emb[ids[1 : A + 1]], w_in), h_norm0], -1)
                    k0 = rope(F.linear(x0, wk).view(A, NKV, D), torch.arange(A)).repeat_interleave(R, 1)  # [A, NH, D]
                    v0 = F.linear(x0, wv).view(A, NKV, D).repeat_interleave(R, 1)
                    keys, vals = [k0], [v0]
                    x_cur, res_cur = x0[at], h_norm0[at]
                    mask0 = torch.arange(A)[None, :] <= at[:, None]  # [C, A]
                    eye = torch.eye(C, dtype=torch.bool)

                    for s_idx in range(1, 6):
                        if s_idx > 1:
                            if mode == "own_draft":
                                tok = pred_tok
                            else:
                                tok = ids[torch.clamp(at + s_idx, max=len(ids) - 1)]
                            hn = rms(hid, w_hn)
                            x_cur = torch.cat([rms(emb[tok], w_in), hn], -1)
                            res_cur = hn
                            ks = rope(F.linear(x_cur, wk).view(C, NKV, D), at + s_idx - 1).repeat_interleave(R, 1)
                            vs = F.linear(x_cur, wv).view(C, NKV, D).repeat_interleave(R, 1)
                            keys.append(ks)
                            vals.append(vs)

                        q = rope(F.linear(x_cur, wq).view(C, NH, D), at + s_idx - 1)
                        k_all = torch.cat(keys, 0)  # [A + (s-1)*C, NH, D]
                        v_all = torch.cat(vals, 0)
                        m = torch.cat([mask0] + [eye] * (s_idx - 1), -1)  # [C, A + (s-1)*C]
                        scores = torch.einsum("qhd,khd->hqk", q, k_all) / math.sqrt(D)
                        scores = scores.masked_fill(~m[None, :, :], float("-inf"))
                        attn = torch.softmax(scores, dim=-1)
                        out_h = torch.einsum("hqk,khd->qhd", attn, v_all)  # [C, NH, D]
                        if s_idx == 1 and mode == "own_draft":
                            om = out_h.mean(0).numpy()
                            for hh in range(NH):
                                head_reps[hh].append((ci, si, om[hh]))
                        h_post = res_cur + F.linear(out_h.reshape(C, NH * D), wo)
                        z2 = rms(h_post, w_pn)
                        hid = h_post + F.linear(F.silu(F.linear(z2, wg)) * F.linear(z2, wu), wd)
                        h_final = rms(hid, wn)
                        step_reps[s_idx].append((ci, si, h_final.mean(0).numpy()))
                        if mode == "own_draft":
                            pr = F.linear(h_final, wlm).argmax(-1)
                            pred_tok = pr + d2t[pr]

            accs, fishers = {}, {}
            n_cls = len(targets)
            for s_idx in range(6):
                rows = step_reps[s_idx]
                tr = [r for r in rows if r[1] < 6]
                te = [r for r in rows if r[1] >= 6]
                Xtr = np.stack([r[2] for r in tr], 0).astype(np.float64)
                ytr = np.array([r[0] for r in tr], dtype=np.int64)
                Xte = np.stack([r[2] for r in te], 0).astype(np.float64)
                yte = np.array([r[0] for r in te], dtype=np.int64)
                accs[f"s{s_idx}"] = round(ridge_probe_acc(Xtr, ytr, Xte, yte, n_cls, lam=10.0), 3)
                Xall = np.concatenate([Xtr, Xte], 0)
                yall = np.concatenate([ytr, yte], 0)
                gmu = Xall.mean(0)
                cents = np.stack([Xall[yall == c].mean(0) for c in range(n_cls)], 0)
                sb = float(np.mean(np.sum((cents - gmu) ** 2, 1)))
                sw = float(np.mean([np.mean(np.sum((Xall[yall == c] - cents[c]) ** 2, 1)) for c in range(n_cls)]))
                fishers[f"s{s_idx}"] = round(sb / (sw + 1e-12), 4)
            print(f"  [{tag} | {mode:14s}] probe_acc (s0=fc, s1..5): {accs}", flush=True)
            print(f"  [{tag} | {mode:14s}] fisher    (s0=fc, s1..5): {fishers}", flush=True)
            results["models"][f"{tag}_{mode}"] = {"accs": accs, "fishers": fishers}

            if mode == "own_draft":
                hf = []
                for hh in range(NH):
                    X = np.stack([r[2] for r in head_reps[hh]], 0).astype(np.float64)
                    y = np.array([r[0] for r in head_reps[hh]], dtype=np.int64)
                    gmu = X.mean(0)
                    cents = np.stack([X[y == c].mean(0) for c in range(n_cls)], 0)
                    sb = float(np.mean(np.sum((cents - gmu) ** 2, 1)))
                    sw = float(np.mean([np.mean(np.sum((X[y == c] - cents[c]) ** 2, 1)) for c in range(n_cls)]))
                    hf.append(sb / (sw + 1e-12))
                arr = np.array(hf)
                print(
                    f"  [{tag}] step1 head_fisher: min={arr.min():.3f} med={np.median(arr):.3f} "
                    f"max={arr.max():.3f} cv={arr.std()/(arr.mean()+1e-12):.3f} top6={np.argsort(-arr)[:6].tolist()}",
                    flush=True,
                )

    (OUT_DIR / "track1b_eagle_audit.json").write_text(json.dumps(results, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
