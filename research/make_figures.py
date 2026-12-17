"""Generate publication-quality ICML figures for ProtoSpec from verified experimental logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/out")
FIG = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/figures")
TSV = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/results.tsv")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_rows():
    rows = []
    hdr = None
    for line in TSV.read_text().splitlines():
        parts = line.split("\t")
        if hdr is None:
            hdr = parts
            continue
        r = dict(zip(hdr, parts))
        if "_INVALID_" in r.get("note", ""):
            continue
        rows.append(r)
    return rows


def make_fig1_routing():
    p = OUT / "dflash_shift_protospec_ood_reach_lr3e-05_s0.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    E = 12

    stage_names = ["S1: chat1", "S2: math", "S3: code", "S4: style4", "S5: chat2"]
    S_mat = np.zeros((5, E))
    for i in range(5):
        v = np.array(d["stage_route"][f"s{i+1}"], dtype=float)
        S_mat[i] = 100.0 * v / max(1.0, v.sum())

    adapters = ["remora", "homeomix", "medical", "magicoder", "thinksafe", "pirate", "french", "chinese", "json"]
    A_mat = np.zeros((len(adapters), E))
    for i, a in enumerate(adapters):
        v = np.array(d["adapter_route"].get(a, [0] * E), dtype=float)
        A_mat[i] = 100.0 * v / max(1.0, v.sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.28})
    ax1.imshow(S_mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=95)
    ax1.set_xticks(range(E))
    ax1.set_xticklabels([f"E{e}" for e in range(E)], fontsize=9)
    ax1.set_yticks(range(5))
    ax1.set_yticklabels(stage_names, fontsize=10, fontweight="bold")
    ax1.set_title("A. Stage-by-Stage Routing (Zero Stage / Adapter IDs)", fontweight="bold", pad=10)
    ax1.set_xlabel("SubspaceProtoRouter Slot (E0–E3 init, E4–E11 OOD-spawned)")
    for i in range(5):
        for j in range(E):
            if S_mat[i, j] >= 5.0:
                ax1.text(j, i, f"{S_mat[i, j]:.0f}%", ha="center", va="center",
                         color="white" if S_mat[i, j] > 50 else "black", fontsize=8.5, fontweight="bold")
    ax1.axvline(3.5, color="#e63946", lw=1.6, ls="--")
    ax1.axvline(6.5, color="#f4a261", lw=1.6, ls="--")

    im2 = ax2.imshow(A_mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=95)
    ax2.set_xticks(range(E))
    ax2.set_xticklabels([f"E{e}" for e in range(E)], fontsize=9)
    ax2.set_yticks(range(len(adapters)))
    ax2.set_yticklabels(adapters, fontsize=10, fontweight="bold")
    ax2.set_title("B. Emergent Per-Adapter Specialization (Zero Labels)", fontweight="bold", pad=10)
    ax2.set_xlabel("SubspaceProtoRouter Slot")
    for i in range(len(adapters)):
        for j in range(E):
            if A_mat[i, j] >= 8.0:
                ax2.text(j, i, f"{A_mat[i, j]:.0f}%", ha="center", va="center",
                         color="white" if A_mat[i, j] > 50 else "black", fontsize=8.5, fontweight="bold")
    ax2.axvline(3.5, color="#e63946", lw=1.6, ls="--")
    ax2.axvline(6.5, color="#f4a261", lw=1.6, ls="--")
    ax2.axhline(4.5, color="black", lw=1.2, ls=":")

    cbar = fig.colorbar(im2, ax=[ax1, ax2], shrink=0.86, pad=0.02)
    cbar.set_label("% of Routed Pieces", fontsize=10)
    fig.suptitle("ProtoSpec Online Cluster-Confirmed OOD Auto-Spawning on Table 1 Shifting Stream",
                 fontsize=13, fontweight="bold", y=1.02)
    out_path = FIG / "fig1_routing_heatmap.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def make_fig2_pareto(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel A: Table 1 Shifting Stream (Reach-Weighted + Standard)
    pts_a = [
        ("dflash_shift", "baseline_full", "Dense-1.05B (std)", "#6c757d", "s", 95, (-6.8, -0.0055)),
        ("dflash_shift", "protospec_frozen", "PS-Frozen (std)", "#e76f51", "*", 175, (0.55, -0.004)),
        ("dflash_shift", "protospec_full", "PS-Full (std)", "#9d4edd", "*", 175, (0.55, -0.004)),
        ("dflash_shift_reach", "baseline_full", "FleetSpec Dense (reach)", "#457b9d", "s", 115, (-9.8, -0.004)),
        ("dflash_shift_reach", "baseline_fast", "Dense-Fast lr=1e-4 (reach)", "#1d3557", "s", 115, (-10.8, 0.003)),
        ("dflash_shift_reach", "protospec_ood", "PS-OOD 63M (reach)", "#d62828", "*", 240, (0.6, -0.0055)),
        ("dflash_shift_reach", "protospec_ood_hi", "PS-OOD-Hi 63M (reach)", "#9d0208", "*", 260, (0.6, 0.0035)),
        ("dflash_shift_reach", "protospec_full", "PS-Full lr=3e-5 (reach)", "#7209b7", "*", 230, (0.55, -0.004)),
        ("dflash_shift_reach", "protospec_full_ood", "PS-Full-OOD lr=1e-4 (reach)", "#3a0ca3", "*", 290, (-12.5, 0.0035)),
    ]
    by_key = {(r["bench"], r["arm"]): r for r in rows if r["seed"] == "0"}
    for b, arm, lbl, col, mk, sz, (dx, dy) in pts_a:
        if (b, arm) not in by_key:
            continue
        r = by_key[(b, arm)]
        v, t = float(r["peak_gib"]), float(r["geomean_tau"])
        ax1.scatter(v, t, s=sz, c=col, marker=mk, edgecolors="black", linewidths=1.1, zorder=6)
        ax1.annotate(f"{lbl}\n({t:.3f})", (v, t), xytext=(v + dx, t + dy), fontsize=8.0,
                     fontweight="bold" if "PS-" in lbl else "normal",
                     arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if abs(dx) > 4 else None)

    ax1.axhline(3.359, color="#2b9348", ls="--", lw=1.4, label="Advance-Trained Oracle (3.359)")
    ax1.set_xlim(11.5, 38.5)
    ax1.set_ylim(3.272, 3.404)
    ax1.set_xlabel("Peak Trainer GPU Memory (GiB) — Lower is Better")
    ax1.set_ylabel("Online Acceptance Rate $\\tau$ — Higher is Better")
    ax1.set_title("A. Table 1 Shifting Stream: VRAM vs. Acceptance $\\tau$", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax1.grid(True, alpha=0.25)

    # Panel B: Hard10 B=4 + Pooled16 (normalized VRAM vs Delta-tau over dense baseline)
    pts_b = [
        ("dflash_pooled16_b40", "baseline_full", "Dense-1.05B", "#457b9d", "s", 110, (-6.2, -0.0055)),
        ("dflash_pooled16_b40", "moe_frozen_all", "Learned-MoE 37M", "#2a9d8f", "o", 110, (0.6, -0.005)),
        ("dflash_pooled16_b40", "protospec_frozen", "PS-Frozen 63M", "#d62828", "*", 250, (0.6, 0.002)),
        ("dflash_pooled16_b40", "mask_anchor", "MaskAnchor Only", "#1d3557", "o", 110, (-7.8, 0.002)),
        ("dflash_pooled16_b40", "protospec_full", "PS-Full (SOTA)", "#3a0ca3", "*", 280, (-8.8, 0.002)),
    ]
    for b, arm, lbl, col, mk, sz, (dx, dy) in pts_b:
        if (b, arm) not in by_key:
            continue
        r = by_key[(b, arm)]
        v, t = float(r["peak_gib"]), float(r["geomean_tau"])
        ax2.scatter(v, t, s=sz, c=col, marker=mk, edgecolors="black", linewidths=1.1, zorder=6)
        ax2.annotate(f"{lbl} ({t:.3f})", (v, t), xytext=(v + dx, t + dy), fontsize=8.5,
                     fontweight="bold" if "PS-" in lbl else "normal")

    ax2.set_xlim(11.0, 36.5)
    ax2.set_ylim(3.414, 3.475)
    ax2.set_xlabel("Peak Trainer GPU Memory (GiB) — Lower is Better")
    ax2.set_ylabel("16-Adapter Geometric Mean $\\tau$ — Higher is Better")
    ax2.set_title("B. 16-Adapter Pooled (`dpart`): VRAM vs. Acceptance $\\tau$", fontweight="bold")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path = FIG / "fig2_pareto_vram_tau.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def make_fig3_multibench(rows):
    def stats(bench, arm):
        vals = [float(r["geomean_tau"]) for r in rows if r["bench"] == bench and r["arm"] == arm]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (0.0, 0.0)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.3))

    panels = [
        ("Table 1 Shifting (reach)", [
            ("Dense\n(3e-5, 29G)", *stats("dflash_shift_reach", "baseline_full"), "#457b9d"),
            ("PS-OOD\n(63M, 14G)", *stats("dflash_shift_reach", "protospec_ood"), "#d62828"),
            ("PS-OOD-Hi\n(63M, 14G)", *stats("dflash_shift_reach", "protospec_ood_hi"), "#9d0208"),
            ("Dense-Fast\n(1e-4, 29G)", *stats("dflash_shift_reach", "baseline_fast"), "#1d3557"),
            ("PS-Full-OOD\n(1e-4, 32G)", *stats("dflash_shift_reach", "protospec_full_ood"), "#3a0ca3"),
        ], (3.28, 3.405), 3.359),
        ("DFlash Pooled-16 (B=40)", [
            ("Dense\n(1.05B, 32G)", *stats("dflash_pooled16_b40", "baseline_full"), "#457b9d"),
            ("PS-Frozen\n(63M, 13G)", *stats("dflash_pooled16_b40", "protospec_frozen"), "#d62828"),
            ("PS-Full\n(1.13B, 34G)", *stats("dflash_pooled16_b40", "protospec_full"), "#3a0ca3"),
        ], (3.40, 3.482), None),
        ("DFlash Hard-10 (B=4)", [
            ("Dense\n(1.05B, 24G)", *stats("dflash_hard10_b4", "baseline_full"), "#457b9d"),
            ("PS-Frozen\n(63M, 9G)", *stats("dflash_hard10_b4", "protospec_frozen"), "#d62828"),
            ("PS-Full\n(1.13B, 25G)", *stats("dflash_hard10_b4", "protospec_full"), "#3a0ca3"),
        ], (2.94, 3.015), None),
        ("EAGLE-3 Hard-10 (B=40)", [
            ("Dense\n(400M)", *stats("eagle10_b40", "shared"), "#457b9d"),
            ("ProtoSpec\n(432M)", *stats("eagle10_b40", "proto_v2_full"), "#3a0ca3"),
        ], (2.55, 2.592), None),
    ]

    for ax, (title, bars, ylim, ref) in zip(axes, panels):
        xs = np.arange(len(bars))
        means = [b[1] for b in bars]
        stds = [b[2] for b in bars]
        cols = [b[3] for b in bars]
        lbls = [b[0] for b in bars]
        ax.bar(xs, means, yerr=stds, capsize=3, color=cols, edgecolor="black", linewidth=0.9, width=0.62)
        for x, m in zip(xs, means):
            ax.text(x, m + (ylim[1] - ylim[0]) * 0.025, f"{m:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        if ref is not None:
            ax.axhline(ref, color="#2b9348", ls="--", lw=1.2, label="Oracle (3.359)")
            ax.legend(loc="lower right", fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, fontsize=8.0)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Acceptance Rate $\\tau$ (Mean $\\pm$ Std across Seeds)")
    fig.suptitle("ProtoSpec Multi-Seed Summary Across 4 Multi-LoRA Speculative Decoding Benchmarks", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIG / "fig3_multibench_summary.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    rows = load_rows()
    make_fig1_routing()
    make_fig2_pareto(rows)
    make_fig3_multibench(rows)
