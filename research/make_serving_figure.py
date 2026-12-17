"""Generate Figure 4: Real End-to-End Single-GPU Co-Located vLLM V2 DFlash Serving Benchmark.

Reads:
  - /mnt/work/dev_patel/lora_research/specdecode/probe/novel/serving/serving_summary.json
  - /mnt/work/dev_patel/lora_research/specdecode/probe/novel/serving/rp_{static_u80,fleetspec_u55,protospec_u78}.json

Writes:
  - /mnt/work/dev_patel/lora_research/specdecode/probe/novel/figures/fig4_vllm_serving.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERVING_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/serving")
FIG_DIR = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def tau_curve(rp_path: Path, window_s: float = 45.0):
    d = json.load(open(rp_path))
    M = d["metrics"]
    ts, taus = [], []
    # Compute rolling windowed tau over server metrics
    i = 0
    for j in range(1, len(M)):
        while i < j - 1 and M[j]["t"] - M[i]["t"] > window_s:
            i += 1
        dd = M[j]["spec_decode_num_drafts"] - M[i]["spec_decode_num_drafts"]
        da = M[j]["spec_decode_num_accepted_tokens"] - M[i]["spec_decode_num_accepted_tokens"]
        if dd >= 500 and M[j]["t"] >= 30.0:
            ts.append(M[j]["t"] / 60.0)
            taus.append(1.0 + da / dd)
    return np.array(ts), np.array(taus)


def main():
    S = json.load(open(SERVING_DIR / "serving_summary.json"))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=220)

    colors = {
        "static_u80": "#6B7280",
        "fleetspec_u55": "#D9534F",
        "protospec_u78": "#1F77B4",
    }
    labels = {
        "static_u80": "Static DFlash\n(u=0.80, no trainer)",
        "fleetspec_u55": "FleetSpec Co-Loc\n(u=0.55; OOM@0.78)",
        "protospec_u78": "ProtoSpec Co-Loc\n(u=0.78, 63M LoRA)",
    }

    # --- Panel A: Tail Latency (TTFT p50, p90, p99 & E2E p90) ---
    ax = axes[0]
    metrics = [("ttft_p50", "TTFT p50"), ("ttft_p90", "TTFT p90"), ("ttft_p99", "TTFT p99"), ("e2e_p90", "E2E p90")]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, key in enumerate(["static_u80", "fleetspec_u55", "protospec_u78"]):
        vals = [S[key][m[0]] for m in metrics]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=colors[key], label=labels[key].replace("\n", " "), edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}s", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if key == "protospec_u78" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Latency (seconds, lower is better)")
    ax.set_ylim(0, 136)
    ax.set_title("(a) Single-GPU Serving Latency (3,431 Reqs)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    # --- Panel B: Real Online Acceptance Rate tau(t) during Trace C ---
    ax = axes[1]
    for key, lbl, ls, lw in [
        ("static_u80", "Static (u=0.80) — 2nd-half τ=2.972", "--", 1.8),
        ("fleetspec_u55", "FleetSpec Co-Loc (u=0.55) — 2nd-half τ=2.981", "-.", 2.0),
        ("protospec_u78", "ProtoSpec Co-Loc (u=0.78) — 2nd-half τ=3.028", "-", 2.5),
    ]:
        ts, taus = tau_curve(SERVING_DIR / f"rp_{key}.json", window_s=75.0)
        ax.plot(ts, taus, label=lbl, color=colors[key], linestyle=ls, linewidth=lw)
    ax.set_xlabel("Serving Time (minutes, Trace C @ 1.8×)")
    ax.set_ylabel("Rolling Real vLLM Acceptance τ (K=5)")
    ax.set_title("(b) Live Acceptance Rate τ (25 Hot Weight Swaps)")
    ax.set_ylim(2.68, 3.22)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.5)

    # --- Panel C: Throughput & Single-GPU Memory Budget (80 GiB H100) ---
    ax = axes[2]
    arms = [
        ("FleetSpec\n(u=0.55)", 4507.2, 43.5, 27.7, "#D9534F", False),
        ("FleetSpec\n(u=0.78)", 0.0, 61.7, 27.7, "#991B1B", True),
        ("ProtoSpec\n(u=0.78)", 4785.1, 61.7, 15.2, "#1F77B4", False),
        ("Static\n(u=0.80)", 4888.0, 63.3, 0.0, "#6B7280", False),
    ]
    x2 = np.arange(len(arms))
    vllm_gb = [a[2] for a in arms]
    tr_gb = [a[3] for a in arms]
    ax.bar(x2, vllm_gb, width=0.52, color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.7, label="vLLM Target + KV Cache")
    ax.bar(x2, tr_gb, bottom=vllm_gb, width=0.52, color=["#FCA5A5", "#DC2626", "#2563EB", "#9CA3AF"], edgecolor="#111827", linewidth=0.7, label="Co-Located Online Trainer")
    ax.axhline(79.1, color="#DC2626", linestyle="--", linewidth=1.6, label="H100 80GB Capacity (79.1 GiB)")

    for i, (name, tps, vg, tg, col, is_oom) in enumerate(arms):
        tot = vg + tg
        y_off = 2.0 if i != 2 else 3.8
        if is_oom:
            ax.text(i, tot + 1.8, "OOM!\n(0 swaps)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#DC2626")
        else:
            ax.text(i, tot + y_off, f"{tps:,.0f}\ntok/s", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if "ProtoSpec" in name else "normal", color="#111827", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))

    ax.set_xticks(x2)
    ax.set_xticklabels([a[0] for a in arms], fontsize=8.5)
    ax.set_ylabel("Single-GPU H100 VRAM (GiB)")
    ax.set_ylim(0, 126)
    ax.set_title("(c) Single-GPU Co-Location Budget & Throughput")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)

    fig.suptitle("End-to-End Single-GPU H100 vLLM V2 DFlash Serving (Qwen3-8B, 24 LoRA Adapters, Trace C @ 1.8×)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = FIG_DIR / "fig4_vllm_serving.png"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
