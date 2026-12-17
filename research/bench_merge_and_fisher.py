"""Post-training inter-adapter Fisher separability preservation diagnostic on dflash_hard10_b4.

Directly tests whether dense FleetSpec CE collapses inter-adapter representation separability in the
drafter's final output hidden states, and whether ProtoSpec's frozen trunk + subspace-routed LoRA
preserves or enhances it.

Usage:
    CUDA_VISIBLE_DEVICES=7 /opt/conda/bin/python3 livedraft/research/bench_merge_and_fisher.py
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_dflash_novel as bd
from novel_modules import SubspaceProtoRouter

OUT_PATH = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/fisher_preservation.json")


@torch.no_grad()
def eval_fisher_and_tau(m: bd.NovelDFlash, names: list[str], device: str, max_test: int = 48) -> dict:
    m.eval()
    K = 7
    per_adapter_h: dict[str, torch.Tensor] = {}
    per_adapter_tau: dict[str, float] = {}
    rng = np.random.default_rng(123)

    for n in names:
        meta = bd.load_feat(n)
        nt = min(max_test, len(meta["test"]))
        seqs = [bd.fetch_seq((n, "test", j)) for j in range(nt)]
        vecs = []
        tot_tok, tot_step = 0, 0
        for s in seqs:
            P, L = s[2], len(s[0])
            c = np.arange(P - 1, L - 1)
            if len(c) == 0:
                continue
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                x, t, _, _ = m.blocks([s], [c], K)  # [len(c), K, H]
            # First-position draft hidden state across output tokens
            pick_idx = rng.choice(len(x), size=min(16, len(x)), replace=False)
            vecs.append(x[pick_idx, 0, :].float().cpu())
            pr = torch.cat([F.linear(z.to(torch.bfloat16), m.U[0]).argmax(-1) for z in x.split(64)])
            acc = ((pr == t) & (t >= 0)).long().cumprod(1).sum(1).cpu().numpy()
            tok, st = bd.tau_from_acc(acc)
            tot_tok += tok
            tot_step += st
        per_adapter_h[n] = torch.cat(vecs, dim=0)
        per_adapter_tau[n] = tot_tok / max(1, tot_step)

    all_x = torch.cat(list(per_adapter_h.values()), dim=0)
    mu_g = all_x.mean(dim=0, keepdim=True)
    sb_sum, sw_sum = 0.0, 0.0
    n_tot = len(all_x)
    for n, X in per_adapter_h.items():
        mu_c = X.mean(dim=0, keepdim=True)
        sb_sum += len(X) * float(((mu_c - mu_g) ** 2).sum().item())
        sw_sum += float(((X - mu_c) ** 2).sum().item())
    sb = sb_sum / n_tot
    sw = sw_sum / n_tot
    fisher = sb / max(sw, 1e-8)

    means = F.normalize(torch.stack([X.mean(dim=0) for X in per_adapter_h.values()], dim=0), dim=-1)
    C = len(means)
    cos_mat = means @ means.T
    mean_cos = float(((cos_mat.sum() - C) / (C * (C - 1))).item())
    geomean_tau = float(np.exp(np.mean(np.log(list(per_adapter_tau.values())))))
    return {
        "geomean_tau": round(geomean_tau, 4),
        "fisher_ratio": round(fisher, 5),
        "sb": round(sb, 3),
        "sw": round(sw, 3),
        "mean_centroid_cos": round(mean_cos, 4),
    }


def train_arm(arm: str, device: str, bs: int = 4, ep: int = 3, lr: float = 1e-4, seed: int = 0) -> dict:
    names = bd.HARD_10
    for n in names:
        bd.load_feat(n)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    m, cfg = bd.build_model_and_cfg(arm, bd.CK_PUB, device)
    if arm == "frozen":
        res = eval_fisher_and_tau(m, names, device)
        print(f"  [frozen/init]     tau={res['geomean_tau']:.4f}  fisher={res['fisher_ratio']:.5f}  cos={res['mean_centroid_cos']:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()
        return res

    opt, all_ps = bd.make_opt(m, arm, lr, device)
    rng = random.Random(seed)
    fl = []
    for _ in range(ep):
        e = [(n, "train", j) for n in names for j in range(len(bd.load_feat(n)["train"]) // 4 * 4)]
        rng.shuffle(e)
        fl.extend(e)
    batches = [fl[i : i + bs] for i in range(0, len(fl) - bs + 1, bs)]

    if isinstance(m.router, SubspaceProtoRouter):
        w_rng = random.Random(seed + 999)
        w_items = w_rng.sample(fl[: len(fl) // ep], min(480, len(fl) // ep))
        s_means = []
        with torch.no_grad():
            for it in w_items:
                _, h_w, P_w = bd.fetch_seq(it)
                h_bf = h_w.view(torch.bfloat16)[:, 3 * bd.H : 5 * bd.H].float()
                s_means.append(h_bf[max(0, P_w - 1) :].mean(dim=0))
            m.router.seed_from_features(torch.stack(s_means, dim=0))

    K = 7
    m.train()
    for step_i, batch in enumerate(batches):
        f_lr = min(1.0, (step_i + 1) / min(20, max(1, len(batches) // 10))) * (0.5 + 0.5 * math.cos(math.pi * step_i / len(batches)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f_lr
        seqs = sorted(list(bd.POOL.map(bd.fetch_seq, batch)), key=lambda x: len(x[0]))
        opt.zero_grad(set_to_none=True)
        starts = [np.sort(np.random.choice(np.arange(s[2] - 1, len(s[0]) - 1), min(32, len(s[0]) - s[2]), replace=False)) for s in seqs]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            loss, c = m.compute_loss(seqs, starts, k=K, margin_w=cfg["margin_w"], align_w=cfg["align_w"])
        if c > 0:
            loss.backward()
            G = [p.grad for p in all_ps if p.grad is not None]
            if G:
                torch._foreach_div_(G, c)
                torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True)
            opt.step()

    res = eval_fisher_and_tau(m, names, device)
    print(f"  [{arm:16s}] tau={res['geomean_tau']:.4f}  fisher={res['fisher_ratio']:.5f}  cos={res['mean_centroid_cos']:.4f}", flush=True)
    del m, opt
    torch.cuda.empty_cache()
    return res


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)
    print("=== Post-Training Fisher Separability Preservation on dflash_hard10_b4 ===", flush=True)
    t0 = time.time()
    out = {}
    out["init"] = train_arm("frozen", "cuda")
    out["baseline_full"] = train_arm("baseline_full", "cuda", bs=4, ep=3, lr=1e-4, seed=0)
    out["protospec_frozen"] = train_arm("protospec_frozen", "cuda", bs=4, ep=3, lr=1e-4, seed=0)
    out["protospec_full"] = train_arm("protospec_full", "cuda", bs=4, ep=3, lr=1e-4, seed=0)
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_PATH} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
