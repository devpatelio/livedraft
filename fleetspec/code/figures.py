"""Recreate the research figures from the local result archive. Python 3, numpy, matplotlib.

With LORA_ROOT set, figures are built from the raw result files and figure-inputs.json.gz is refreshed.
Otherwise they are built from that snapshot alone.
"""
import collections
import csv
import gzip
import json
import os
import re
from pathlib import Path
from statistics import geometric_mean, mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

CODE = Path(__file__).resolve().parent
OUT = CODE.parent
RAW = "LORA_ROOT" in os.environ
ROOT = Path(os.environ.get("LORA_ROOT", "/mnt/work/dev_patel/lora_research")) / "specdecode"
POOL = ROOT / "probe/pool/out"
RT = ROOT / "probe/rt/out"

INK, MUTED, GRID = "#1f2a29", "#5f6c6a", "#e6ebe8"
TEAL, TEAL_L = "#0b6e70", "#8cc3c0"
RUST, RUST_L = "#b4532f", "#dda78f"
GRAY, GRAY_L = "#8e9a97", "#c9d0ce"
PAPER = "#fbfaf6"
plt.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a9794",
    "axes.linewidth": .7, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": .6,
    "ytick.major.width": .6, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 7,
})

NAMES = {"remora": "Remora (agent)", "torch": "Torchlight", "medical": "Medical", "thinking": "Thinking (math)",
         "esgpt": "ESGPT", "reasongen": "Reasoning-Gen", "worker": "Code worker", "inquirer": "ProactiveInquirer",
         "homeomix": "Homeopathic-mix", "homeopure": "Homeopathic-pure", "tmf": "TMF921 intent",
         "codegrpo": "Code GRPO", "magicoder": "Magicoder", "ifollow": "Instruction-following",
         "threads": "Threads", "thinksafe": "ThinkSafe"}

# ---------------------------------------------------------------- inputs

SNAP_PATH = CODE / "figure-inputs.json.gz"
SNAP = {} if RAW else json.load(gzip.open(SNAP_PATH, "rt"))

def _reduce(rel, data):
    """Keep only what the figures use, so the snapshot stays small."""
    if rel.startswith("probe/rt/out/"):
        keep = {k: data[k] for k in ("full_tok", "full_s", "tau", "tick", "swaps", "new", "old", "stage") if k in data}
        keep["log"] = [[r[0], round(r[3], 2)] for r in data["log"]]
        return keep
    if rel.startswith("probe/novel/out/"):
        return {k: data[k] for k in ("arm", "lr", "seed", "overall_tau", "merged_tau", "trainable_m") if k in data}
    if rel.startswith("probe/ld/mem/"):
        return next(l for l in data.splitlines() if l.startswith("RESULT"))
    if rel.startswith("probe/ld/logs/sv_"):
        return int(re.search(r"GPU KV cache size: ([\d,]+) tokens", data)[1].replace(",", ""))
    if rel.startswith("probe/ld/"):
        keep = {k: data[k] for k in ("rate", "full_tok", "full_s", "tau") if k in data}
        if data.get("rate"):
            keep["latency"] = [round(r[4] - r[3], 3) for r in data["log"]]
        return keep
    if rel.endswith(".train.log"):
        return "\n".join(l for l in data.splitlines() if "livedraft: step" in l)
    if rel.startswith("probe/tail/out/e2e_"):
        return {"stage_start": [min(r["t0"] for r in data["log"] if r["s"] == k) for k in range(5)]}
    if rel == "results/phase0/summary.json":
        return {"adapter_table_T0": data["adapter_table_T0"],
                "coverage": {t["adapter"]: t["vocab_coverage"] for t in data["eagle3_k5_T0.0_B64_n24"]["tenants"]}}
    return data

def read(path):
    rel = str(path.relative_to(ROOT))
    if rel not in SNAP:
        text = path.read_text()
        SNAP[rel] = _reduce(rel, text if path.suffix in (".txt", ".log") else json.loads(text))
    return SNAP[rel]

def base_coverage():
    rel = "results/phase0/eagle3_base_coverage"
    if rel not in SNAP:
        rows = [json.loads(l) for l in (ROOT / "results/phase0/accept_eagle3.jsonl").open()]
        SNAP[rel] = mean(r["vocab_coverage"] for r in rows
                         if r["adapter"] == "__base__" and r["temp"] == 0 and "shared_general" in r["prompt_set"])
    return SNAP[rel]

def write_csv(name, rows):
    with (OUT / "data" / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def save(fig, name):
    fig.savefig(OUT / "latex" / "figures" / f"{name}.pdf", dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white",
                metadata={"CreationDate": None})  # so that redrawing an unchanged figure leaves the file unchanged
    plt.close(fig)

def tau(rows):
    return rows[:, 0].sum() / rows[:, 1].sum()

def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left")

# ---------------------------------------------------------------- 1. system

def box(ax, x, y, w, h, fc="white", ec=INK, lw=.8, r=.6, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, zorder=z, ls=ls))

def arrow(ax, a, b, color=INK, lw=1.0, rad=0., z=4, style="-|>", ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))

ADAPTER_C = ["#4a78a8", "#d0a03a", "#8a63a6", "#7d9446", "#c0607e", "#5f7d8c"]

def tint(c, k=.72):
    c = matplotlib.colors.to_rgb(c); return tuple(v + (1 - v) * k for v in c)

def method():
    """Figure 2: (a) one drafter per adapter against one shared drafter; (b) FleetSpec's serving and training loop,
    numbered in the order a finished request becomes new drafter weights."""
    fig = plt.figure(figsize=(7.2, 3.05))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 42.4); ax.axis("off")
    T = dict(ha="center", va="center")
    def chip(x, y, w, h, c, text="", fs=6.3, r=.45):
        box(ax, x, y, w, h, fc=tint(c), ec="none", r=r, z=2)
        if text: ax.text(x + w / 2, y + h / 2, text, fontsize=fs, zorder=3, **T)
    def step(n, x, y):
        ax.add_patch(plt.Circle((x, y), 1.05, fc=TEAL, ec="white", lw=1, zorder=7))
        ax.text(x, y - .05, str(n), fontsize=6.6, color="white", weight="bold", zorder=8, **T)

    # (a) per-adapter drafters against one shared drafter
    ax.text(.4, 40.6, "a   Per-adapter or shared", fontsize=8.6, weight="bold", va="center")
    for top, shared in ((36.2, False), (18.6, True)):
        ax.text(.4, top + 1.2, "FleetSpec: one shared drafter" if shared else "One drafter per adapter", fontsize=6.9,
                weight="bold", color=TEAL if shared else MUTED, va="center")
        ys = [top - 3.2 - 3.5 * i for i in range(3)]
        for i, y in enumerate(ys):
            chip(.4, y - 1.2, 4.6, 2.4, ADAPTER_C[i], f"a = {i + 1}")
            arrow(ax, (5.2, y), (6.9, y), color=GRAY, lw=.7, ms=4.5)
            box(ax, 7.0, y - 1.2, 7.0, 2.4, fc="#f1f3f2", ec="none", r=.45, z=2)
            ax.text(10.5, y, f"$W{{+}}B_{i + 1}A_{i + 1}$", fontsize=6.6, zorder=3, **T)
            if shared:
                arrow(ax, (14.2, y), (18.4, (ys[0] + ys[2]) / 2 + (1 - i) * 1.6), color=TEAL, lw=.8, ms=4.5)
            else:
                ax.text(16.2, y + .95, f"$h^{{({i + 1})}}$", fontsize=6.0, color=MUTED, **T)
                arrow(ax, (14.2, y), (18.4, y), color=GRAY, lw=.7, ms=4.5)
                box(ax, 18.6, y - 1.2, 8.4, 2.4, fc="white", ec=ADAPTER_C[i], lw=1.0, r=.45, z=2)
                ax.text(22.8, y, f"drafter $\\theta_{i + 1}$", fontsize=6.3, zorder=3, **T)
        if shared:
            box(ax, 18.6, ys[2] - 1.2, 8.4, ys[0] - ys[2] + 2.4, fc="#e3f0ef", ec=TEAL, lw=1.1, r=.6, z=2)
            ax.text(22.8, (ys[0] + ys[2]) / 2 + 1.3, "drafter $q_\\theta$", fontsize=6.8, color=TEAL, weight="bold", zorder=3, **T)
            ax.text(22.8, (ys[0] + ys[2]) / 2 - 1.3, "no adapter ID", fontsize=5.9, color=MUTED, zorder=3, **T)
        ax.text(13.5, ys[2] - 3.1, "one set of weights, trained on every adapter's traffic" if shared else
                "N sets of weights; each learns only from its own adapter", fontsize=5.9, color=MUTED, **T)
    ax.plot([28.6, 28.6], [2, 41.6], color=GRID, lw=.9)

    # (b) the system
    ax.text(30.0, 40.6, "b   FleetSpec", fontsize=8.6, weight="bold", va="center")
    names = ["remora", "medical", "code", "Chinese", "thinking"]
    ax.text(33.0, 37.2, "one batch", fontsize=6.4, color=MUTED, **T)
    for i, n in enumerate(names):
        chip(30.0, 32.6 - 3.0 * i, 6.0, 2.3, ADAPTER_C[i], n, fs=6.0)
    # serving GPU
    box(ax, 37.6, 3.0, 31.4, 36.4, fc="#f3f5f4", ec="none", r=1.0, z=0)
    ax.text(38.6, 38.0, "Serving GPU · vLLM", fontsize=7.0, weight="bold", color=MUTED, va="center")
    arrow(ax, (36.3, 26.5), (39.4, 26.5), color=GRAY, lw=.8, ms=5)
    box(ax, 39.6, 22.4, 14.4, 13.2, fc="white", ec=GRAY_L, lw=.8, r=.6, z=1)
    ax.text(46.8, 33.6, "target  Qwen3-8B", fontsize=7.0, weight="bold", **T)
    ax.text(46.8, 30.8, "$W + B_{a_j}A_{a_j}$", fontsize=7.6, **T)
    ax.text(46.8, 27.9, "rank-aware adapter memory", fontsize=5.8, color=MUTED, **T)
    x = 40.6
    for c, rk in zip(ADAPTER_C, (16, 32, 64, 8, 24)):
        w = rk / 144 * 12.2; ax.add_patch(plt.Rectangle((x, 24.0), w, 2.2, fc=tint(c, .35), ec="white", lw=.6, zorder=3)); x += w
    box(ax, 58.2, 22.4, 10.0, 13.2, fc="#e3f0ef", ec=TEAL, lw=1.2, r=.6, z=1)
    ax.text(63.2, 33.6, "shared drafter", fontsize=7.0, weight="bold", color=TEAL, **T)
    ax.text(63.2, 29.9, "$q_\\theta$", fontsize=11, color=TEAL, **T)
    ax.text(63.2, 26.4, "EAGLE-3\nor DFlash", fontsize=5.9, color=MUTED, linespacing=1.1, **T)
    arrow(ax, (54.2, 31.6), (58.0, 31.6), color=TEAL, lw=.9, ms=5)
    ax.text(56.1, 33.0, "$h$", fontsize=6.6, color=TEAL, **T)
    arrow(ax, (58.0, 25.8), (54.2, 25.8), color=INK, lw=.9, ms=5)
    ax.text(56.1, 27.2, "$\\hat y_{1:k}$", fontsize=6.4, **T)
    arrow(ax, (46.8, 22.2), (46.8, 18.6), color=INK, lw=.9, ms=5)
    ax.text(47.6, 20.4, "verify $k{+}1$ positions in one target pass", fontsize=6.0, color=MUTED, ha="left", va="center")
    toks = [("The", 1), ("loop", 1), ("returns", 1), ("early", 0)]
    for i, (w, ok) in enumerate(toks):
        x = 39.6 + i * 6.0
        box(ax, x, 13.6, 5.3, 3.4, fc=tint(TEAL, .82) if ok else tint(RUST, .8), ec="none", r=.45, z=2)
        ax.text(x + 2.65, 15.3, w, fontsize=6.4, zorder=3, **T)
        ax.text(x + 2.65, 11.9, "accept" if ok else "reject", fontsize=5.6, color=TEAL if ok else RUST, **T)
    box(ax, 63.6, 13.6, 4.6, 3.4, fc="#e9ecea", ec="none", r=.45, z=2)
    ax.text(65.9, 15.3, "$y_{A+1}$", fontsize=6.6, zorder=3, **T); ax.text(65.9, 11.9, "target's", fontsize=5.6, color=MUTED, **T)
    ax.text(53.9, 8.4, "τ = accepted + 1 = tokens per verification step  (here 3 + 1)", fontsize=6.0, color=MUTED, **T)
    # trainer GPU
    box(ax, 74.4, 3.0, 25.2, 36.4, fc="#eef5f4", ec="none", r=1.0, z=0)
    ax.text(75.4, 38.0, "Trainer GPU", fontsize=7.0, weight="bold", color=MUTED, va="center")
    ax.add_patch(FancyArrowPatch((68.4, 15.3), (78.6, 9.9), arrowstyle="-|>", mutation_scale=5, color=TEAL, lw=.9,
                                 connectionstyle="angle,angleA=0,angleB=90,rad=2", zorder=4, shrinkA=0, shrinkB=0))
    ax.text(71.4, 18.1, "finished\npieces", fontsize=5.8, color=TEAL, linespacing=1.05, **T); step(1, 71.4, 13.1)
    recent = [0, 4, 1, 2, 0, 3]
    for i, c in enumerate(recent):
        ax.add_patch(plt.Rectangle((75.6 + i * 1.3, 7.6), 1.3, 2.1, fc=tint(ADAPTER_C[c], .35), ec="white", lw=.6, zorder=3))
    ax.text(79.5, 5.6, "recent", fontsize=5.8, color=MUTED, **T)
    for r, fill in enumerate((4, 2, 3)):
        y = 13.1 - r * 2.75
        for k in range(5):
            ax.add_patch(plt.Rectangle((89.2 + k * 1.3, y), 1.3, 2.1, fc=tint(ADAPTER_C[r], .35) if k < fill else "white",
                                       ec="white" if k < fill else GRAY_L, lw=.6, zorder=3))
        ax.text(88.6, y + 1.05, f"$a{{=}}{r + 1}$", fontsize=5.6, color=MUTED, ha="right", va="center")
    ax.text(92.4, 5.6, "replay, per adapter", fontsize=5.8, color=MUTED, **T)
    arrow(ax, (83.6, 8.65), (85.6, 8.65), color=GRAY, lw=.7, ms=4)
    # batch: 8 recent + 24 replayed, adapters drawn uniformly
    cells = [recent[i % 6] for i in range(8)] + [i % 3 for i in range(24)]
    for i, c in enumerate(cells):
        ax.add_patch(plt.Rectangle((75.6 + i * .6, 19.0), .6, 2.1, fc=tint(ADAPTER_C[c], .35), ec="white", lw=.35, zorder=3))
    ax.plot([75.6 + 8 * .6] * 2, [18.6, 21.5], color=INK, lw=.9, zorder=4)
    ax.text(75.6, 23.0, "batch: 8 recent + 24 replayed, $a \\sim$ uniform", fontsize=5.9, va="center")
    step(2, 98.0, 20.05)
    arrow(ax, (79.5, 10.0), (79.5, 18.8), color=GRAY, lw=.7, ms=4); arrow(ax, (92.4, 15.4), (92.4, 18.8), color=GRAY, lw=.7, ms=4)
    box(ax, 77.0, 26.4, 19.0, 6.2, fc="white", ec=TEAL, lw=.8, r=.5, z=2)
    ax.text(86.5, 30.6, "AdamW step on $\\mathcal{L}(\\theta)$", fontsize=6.7, weight="bold", zorder=3, **T)
    ax.text(86.5, 28.1, "lr $3{\\times}10^{-5}$, constant", fontsize=5.9, color=MUTED, zorder=3, **T)
    arrow(ax, (86.5, 24.0), (86.5, 26.2), color=GRAY, lw=.7, ms=4); step(3, 98.0, 29.5)
    ax.add_patch(FancyArrowPatch((77.0, 31.2), (68.4, 31.2), arrowstyle="-|>", mutation_scale=6, color=TEAL, lw=1.1,
                                 ls=(0, (3, 2)), zorder=4, shrinkA=0, shrinkB=0))
    ax.text(72.7, 34.4, "publish $\\theta$\nevery 16 steps", fontsize=5.8, color=TEAL, linespacing=1.1, **T); step(4, 72.7, 28.6)
    save(fig, "fig2_method")

# ---------------------------------------------------------------- 2. the problem

def problem():
    summary = read(ROOT / "results/phase0/summary.json")
    rows = summary["adapter_table_T0"]
    drafters = [("eagle3", "EAGLE-3  (k = 5)"), ("dflash", "DFlash  (k = 15)"),
                ("qwen06b", "Qwen3-0.6B  (k = 5)"), ("base8b", "Base 8B as drafter  (k = 3)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=.32))
    rng = np.random.default_rng(3)
    medians = {}
    for i, (key, label) in enumerate(drafters):
        y = len(drafters) - 1 - i
        for r in rows:
            own = "shared_general" not in r["prompt_set"]
            style = r["adapter"].startswith("style_")
            c, s, z = (INK, 15, 3) if own else ((RUST, 22, 4) if style else (GRAY_L, 12, 2))
            a.scatter(100 * r[key], y + rng.uniform(-.2, .2), s=s, color=c, edgecolor="white", lw=.4, zorder=z)
        med = median(r[key] for r in rows if "shared_general" not in r["prompt_set"])
        medians[key] = med
        a.plot([100 * med] * 2, [y - .34, y + .34], color=TEAL, lw=2.2, zorder=5, solid_capstyle="round")
        a.text(100 * med, y + .43, f"{100 * med:+.0f}%", color=TEAL, fontsize=7.2, ha="center", va="bottom",
               weight="bold", zorder=6)
    a.axvline(0, color="#9aa6a3", lw=.8, ls="--", zorder=1)
    a.set(yticks=range(len(drafters)), yticklabels=[d[1] for d in drafters][::-1], xlim=(-52, 32), ylim=(-.6, 3.75),
          xlabel="Change in τ vs. the unadapted base on the same prompts  (%)")
    a.tick_params(axis="y", length=0)
    for r in rows:
        if r["adapter"] in ("style_chinese", "style_french"):
            a.annotate({"style_chinese": "Chinese", "style_french": "French"}[r["adapter"]],
                       (100 * r["eagle3"], 3), xytext=(0, 9), textcoords="offset points", fontsize=6.6,
                       color=RUST, ha="center", va="bottom")
    a.scatter([], [], s=15, color=INK, label="public, own-task prompts (16)")
    a.scatter([], [], s=12, color=GRAY_L, label="public, shared chat prompts (30)")
    a.scatter([], [], s=22, color=RUST, label="controlled style adapters (5)")
    a.plot([], [], color=TEAL, lw=2.2, label="median of the 16")
    a.legend(loc="upper left", bbox_to_anchor=(-.02, -.2), ncol=4, frameon=False, handletextpad=.3, columnspacing=1.0)
    a.grid(axis="x", color=GRID, lw=.6)
    panel(a, "a", "LoRA adapters move every drafter off target")

    cov, base = summary["coverage"], base_coverage()
    table = {r["adapter"]: r for r in rows}
    xs = [cov[k] for k in cov]; ys = [100 * table[k]["eagle3"] for k in cov]
    colors = [RUST if k.startswith("style_") else (INK if "shared_general" not in table[k]["prompt_set"] else GRAY_L)
              for k in cov]
    b.scatter(xs, ys, s=16, c=colors, edgecolor="white", lw=.4, zorder=3)
    b.axvline(base, color=TEAL, lw=1, ls=":")
    b.text(base - .035, 31, f"unadapted base:\n{100 * base:.0f}% covered", color=TEAL, fontsize=6.6, ha="right", va="top")
    for k, txt, dx in [("style_chinese", "Chinese style", 8), ("style_french", "French", -8)]:
        b.annotate(f"{txt}\n{100 * cov[k]:.0f}% covered", (cov[k], 100 * table[k]["eagle3"]), xytext=(dx, 0),
                   textcoords="offset points", fontsize=6.6, color=RUST, va="center", ha="left" if dx > 0 else "right")
    b.axhline(0, color="#9aa6a3", lw=.8, ls="--", zorder=1)
    b.set(xlim=(.38, 1.0), ylim=(-52, 32), xlabel="Emitted tokens inside EAGLE-3's 32k draft vocabulary",
          ylabel="EAGLE-3 change in τ  (%)")
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    b.grid(color=GRID, lw=.6)
    panel(b, "b", "A token outside the vocabulary can't be drafted")
    save(fig, "fig2_problem")
    return medians

# ---------------------------------------------------------------- 3. teacher control

def teachers():
    data = read(ROOT / "results/phase1/headroom.json")
    rows = [r for r in data["rows"] if r["temp"] == 0]
    rows.sort(key=lambda r: r["oracle"] - r["control"])
    label = {"thinking": "Thinking (math)", "medical": "Medical", "Reasoning": "Reasoning-Gen", "ESGPT": "ESGPT",
             "french": "French style", "pirate": "Pirate style", "remora": "Remora (agent)", "torchlight": "Torchlight"}
    names = [next(v for k, v in label.items() if k in r["adapter"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, suffix, title in [(axes[0], "", "a   Adapter on: the adapted teacher wins 8 / 8"),
                              (axes[1], "_base", "b   Adapter off: the base teacher wins 8 / 8")]:
        for i, r in enumerate(rows):
            c, o, v = r["control" + suffix], r["oracle" + suffix], r["vanilla" + suffix]
            win = TEAL if o > c else RUST
            arrow(ax, (c, i), (o, i), color=win, lw=1.4, ms=7, z=2)
            ax.scatter([v], [i], s=26, facecolor="white", edgecolor=GRAY, lw=1.0, zorder=3)
            ax.scatter([c], [i], s=26, color=RUST, zorder=4)
            ax.scatter([o], [i], s=26, color=TEAL, zorder=4)
        ax.set(xlim=(1.4, 5.2), xlabel="τ  (tokens per verification step, greedy)")
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=8.4)
    axes[0].set(yticks=range(len(rows)), yticklabels=names)
    remora = next(i for i, r in enumerate(rows) if "remora" in r["adapter"])
    axes[0].annotate("2.40 → 4.94", (4.94, remora), xytext=(-4, -5), textcoords="offset points", ha="right",
                     va="top", fontsize=7, color=TEAL, weight="bold")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, label="public EAGLE-3"),
         plt.Line2D([], [], marker="o", ls="", color=RUST, label="tuned on base-model outputs"),
         plt.Line2D([], [], marker="o", ls="", color=TEAL, label="tuned on adapted-model outputs")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(.55, -.02), ncol=3, frameon=False)
    save(fig, "fig3_teachers")
    return data["summary"]

# ---------------------------------------------------------------- 4. pooling

def sharing():
    shared = read(POOL / "shared_b40_s0.json")
    frozen = read(POOL / "frozen_b40_s0.json")
    rng = np.random.default_rng(17)
    samples, ratios, records = [], [], []
    for adapter, pairs in shared.items():
        s = np.array(pairs)
        p = np.array(read(POOL / f"spec_{adapter}_b40_s0.json")[adapter])
        assert np.array_equal(s[:, 0], p[:, 0])
        indices = rng.integers(len(s), size=(5000, len(s)))
        boot = p[indices, 1].sum(axis=1) / s[indices, 1].sum(axis=1)
        samples.append(boot)
        ratios.append(tau(s) / tau(p))
        records.append(dict(adapter=adapter, prompts=len(s), shared=tau(s), specialist=tau(p),
                            frozen=tau(np.array(frozen[adapter])), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975)))
    write_csv("adapters.csv", [{k: r[k] for k in ("adapter", "prompts", "shared", "specialist", "frozen")}
                               for r in records])
    agg = np.exp(np.log(samples).mean(axis=0))
    ci = np.quantile(agg, [.025, .975])
    gm, lift = geometric_mean(ratios), geometric_mean(r["shared"] / r["frozen"] for r in records)
    print("shared/specialist", gm, ci, "prompts", sum(r["prompts"] for r in records))
    print("shared/frozen", lift)

    records.sort(key=lambda r: r["specialist"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.266), sharey=True, gridspec_kw=dict(width_ratios=[1.45, 1], wspace=.06))
    ys = np.arange(len(records))
    for y, r in zip(ys, records):
        a.plot([r["frozen"], r["shared"]], [y, y], color="#d5ddda", lw=2.6, zorder=1, solid_capstyle="round")
        a.scatter(r["frozen"], y, s=22, facecolor="white", edgecolor=GRAY, lw=1.0, zorder=2)
        a.scatter(r["specialist"], y, s=70, facecolor="none", edgecolor=RUST, lw=1.3, zorder=3)
        a.scatter(r["shared"], y, s=20, color=TEAL, zorder=4)
        b.plot([r["lo"], r["hi"]], [y, y], color=TEAL_L, lw=2.2, solid_capstyle="round")
        b.scatter(r["shared"] / r["specialist"], y, s=18, color=TEAL, zorder=3)
    a.set(yticks=ys, yticklabels=[NAMES[r["adapter"]] for r in records], xlim=(1.95, 4.85),
          xlabel="τ on held-out greedy continuations  (draft depth 5)")
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color=GRID, lw=.6)
    a.text(.985, .035, f"pooled vs. public:  ×{lift:.3f}\n(geometric mean over adapters)", transform=a.transAxes,
           ha="right", va="bottom", fontsize=7.2, color=TEAL, weight="bold")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, label="public EAGLE-3"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec=RUST, ms=8, mew=1.3, label="16 specialists (one each)"),
         plt.Line2D([], [], marker="o", ls="", color=TEAL, label="one pooled drafter")]
    a.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, .13), frameon=False, fontsize=7.2, handletextpad=.2)
    panel(a, "a", "One drafter lands on each specialist")

    y0 = -1.6
    b.fill_betweenx([y0 - .5, y0 + .5], ci[0], ci[1], color=TEAL_L, lw=0)
    b.scatter(gm, y0, marker="D", s=40, color=TEAL, zorder=4)
    b.text(.923, y0, f"all 16:  {gm:.4f}\n95% CI {ci[0]:.4f}–{ci[1]:.4f}", fontsize=6.9, ha="left", va="center",
           color=TEAL, weight="bold")
    b.axvline(1, color=INK, lw=.8, ls="--", zorder=0)
    b.set(xlim=(.92, 1.06), ylim=(y0 - .9, len(records) - .4), xlabel="Pooled τ ÷ specialist τ  (95% bootstrap CI)")
    b.grid(axis="x", color=GRID, lw=.6)
    b.tick_params(axis="y", length=0)
    b.text(.935, len(records) - 1.3, "specialist\nbetter", fontsize=6.6, color=MUTED, va="center")
    b.text(1.055, len(records) - 1.3, "pooled\nbetter", fontsize=6.6, color=MUTED, va="center", ha="right")
    lo, hi = min(r["shared"] / r["specialist"] for r in records), max(r["shared"] / r["specialist"] for r in records)
    panel(b, "b", f"Per-adapter gap: {100 * (lo - 1):+.1f}% to {100 * (hi - 1):+.1f}%".replace("-", "−"))
    save(fig, "fig4_pooling_wide")
    return dict(gm=gm, ci=list(ci), lift=lift)

# ---------------------------------------------------------------- 5–6. serving

ARMS = ["public", "history", "live"]
ARM_COLOR = {"public": GRAY_L, "history": RUST_L, "live": TEAL}

def tags(c, h, drafter):
    k, dk, s = (3, 3, "") if c == 64 else (5, 7, "_c16")
    if drafter == "EAGLE-3":
        return {"public": [f"frozen_h{h}_k{k}{s}{r}" for r in ("", "_r2")],
                "history": [f"hist_h{h}_k{k}{s}{r}" for r in ("", "_r2")],
                "live": [f"live_h{h}_k{k}{s}{r}" for r in ("", "_r2")]}
    return {"public": [f"dflash_h{h}_k{dk}{s}"], "history": [f"hist2_h{h}_k{dk}{s}_dfl"],
            "live": [f"livefast_h{h}_k{dk}{s}_dfl"]}

def tps(name):
    d = read(RT / f"{name}.json")
    return d["full_tok"] / d["full_s"]

def serving():
    records = []
    for c in (64, 16):
        for h in (0, 1):
            for drafter in ("EAGLE-3", "DFlash"):
                for arm, names in tags(c, h, drafter).items():
                    for name in names:
                        d = read(RT / f"{name}.json")
                        records.append(dict(concurrency=c, split="AB"[h], method=f"{drafter} {arm}", run=name,
                                            tokens_per_second=tps(name), tau=d["tau"]))
            if c == 64:
                records.append(dict(concurrency=c, split="AB"[h], method="Plain", run=f"none_h{h}",
                                    tokens_per_second=tps(f"none_h{h}"), tau=1.0))
    write_csv("serving.csv", records)
    for c in (16, 64):
        for h in "AB":
            print(c, h, {m: round(mean(r["tokens_per_second"] for r in records if
                    (r["concurrency"], r["split"], r["method"]) == (c, h, m))) for m in
                    dict.fromkeys(r["method"] for r in records if r["concurrency"] == c)})

    fig, axes = plt.subplots(1, 2, figsize=(10, 2.714), gridspec_kw=dict(wspace=.22))
    W = .26
    for ax, c, title in [(axes[0], 64, "64 concurrent requests  ·  depth 3"),
                         (axes[1], 16, "16 concurrent requests  ·  depth 5 (EAGLE-3), 7 (DFlash)")]:
        groups = [(h, d) for h in (0, 1) for d in ("EAGLE-3", "DFlash")]
        for g, (h, drafter) in enumerate(groups):
            x0 = g + (.35 if h else 0)
            vals = {}
            for j, arm in enumerate(ARMS):
                runs = [tps(n) for n in tags(c, h, drafter)[arm]]
                vals[arm] = mean(runs)
                x = x0 + (j - 1) * W
                ax.bar(x, vals[arm], W * .92, color=ARM_COLOR[arm], zorder=2)
                if len(runs) > 1:
                    ax.scatter([x] * len(runs), runs, s=5, color=INK, zorder=3, lw=0)
            top = 7000 if c == 64 else 3500
            gain = vals["live"] / vals["history"] - 1
            ax.text(x0 + W, vals["live"] + top * .013, f"+{100 * gain:.1f}%", ha="center", va="bottom", fontsize=7,
                    color=TEAL, weight="bold")
            ax.text(x0, -top * .03, drafter, ha="center", va="top", fontsize=7.4)
        for h in (0, 1):
            ax.text(.5 + h * 2.35, top * .985, f"split {'AB'[h]}", ha="center", va="top", fontsize=7.4, color=MUTED)
            if c == 64:
                p = tps(f"none_h{h}")
                xa, xb = h * 2.35 - .45, h * 2.35 + 1.45
                ax.plot([xa, xb], [p, p], color=INK, lw=1.0, ls=(0, (3, 2)), zorder=4)
                ax.text(h * 2.35 + .5, p + 110, f"plain multi-LoRA  {p:,.0f}", fontsize=6.4, color=INK, va="bottom",
                        ha="center", zorder=5, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
        ax.set(xlim=(-.5, 3.8), ylim=(0, top), xticks=[])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y", color=GRID, lw=.6, zorder=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=8.4)
    axes[0].set_ylabel("Output tokens / s  (one serving H100)")
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM_COLOR[a]) for a in ARMS]
    fig.legend(h, ["public checkpoint", "trained on the first eight adapters' history",
                   "history + live updates on a trainer GPU"], loc="upper center", bbox_to_anchor=(.5, .05),
               ncol=3, frameon=False)
    save(fig, "fig5_serving_wide")

def window(d, w=10):
    t = np.array(d["tick"], float)
    T, D, A = t[:, 0], t[:, 2] - t[0, 2], t[:, 3] - t[0, 3]
    mid, val = [], []
    for i in range(w, len(t)):
        if T[i] > d["full_s"]:
            break
        mid.append((T[i] + T[i - w]) / 2); val.append(1 + (A[i] - A[i - w]) / max(1, D[i] - D[i - w]))
    return np.array(mid), np.array(val)

def timeline():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.3), sharex="col",
                             gridspec_kw=dict(height_ratios=[3, 1], hspace=.12, wspace=.16))
    for col, h in enumerate((0, 1)):
        ax, share = axes[0, col], axes[1, col]
        names = tags(16, h, "EAGLE-3")
        end = min(read(RT / f"{n}.json")["full_s"] for arm in ARMS for n in names[arm])
        grid = np.arange(12, end - 8, 1.0)
        finals = {}
        for arm in ARMS:
            curves = [np.interp(grid, *window(read(RT / f"{n}.json"))) for n in names[arm]]
            y = np.mean(curves, axis=0)
            finals[arm] = y[-1]
            ax.plot(grid, y, color={"public": GRAY, "history": RUST, "live": TEAL}[arm],
                    lw=1.8 if arm == "live" else 1.4, zorder=3 if arm == "live" else 2)
        live = read(RT / f"{names['live'][0]}.json")
        ax.plot([s[0] for s in live["swaps"]], [2.17] * len(live["swaps"]), "|", color=TEAL, ms=4, mew=.8)
        ax.text(grid[0], 2.21, "weight installs", fontsize=6.3, color=TEAL, va="bottom")
        for arm, dy in [("live", 0), ("history", 0), ("public", 0)]:
            ax.text(grid[-1] + 3, finals[arm] + dy, {"public": "public", "history": "history", "live": "live"}[arm],
                    color={"public": GRAY, "history": RUST, "live": TEAL}[arm], fontsize=7.2, va="center",
                    weight="bold" if arm == "live" else "normal")
        ax.set(ylim=(2.12, 3.05), xlim=(0, end + 22))
        ax.grid(color=GRID, lw=.6)
        ax.set_title(f"{'ab'[h]}   Split {'AB'[h]}", loc="left", fontsize=8.4)
        new = set(live["new"])
        starts = np.array([r[1] for r in live["log"]]); isnew = np.array([r[0] in new for r in live["log"]])
        edges = np.arange(0, end + 10, 10)
        frac = [isnew[(starts >= lo) & (starts < lo + 10)].mean() for lo in edges[:-1]]
        share.fill_between(edges[:-1] + 5, 0, frac, color=TEAL_L, alpha=.55, lw=0, step="mid")
        share.plot(edges[:-1] + 5, frac, color=TEAL, lw=.8, drawstyle="steps-mid")
        share.set(ylim=(0, 1), yticks=[0, .5, 1], xlabel="Seconds since the stream started")
        share.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        share.grid(color=GRID, lw=.6)
    axes[0, 0].set_ylabel("τ  (20 s window)")
    axes[1, 0].set_ylabel("new\nadapters", fontsize=7.4)
    save(fig, "fig6_timeline")

def depth():
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.484), gridspec_kw=dict(wspace=.2))
    for ax, c in zip(axes, (64, 16)):
        s = "" if c == 64 else "_c16"
        for h, alpha in ((0, 1), (1, .45)):
            dk = [3, 5, 7, 15] if c == 64 else [5, 7, 15]
            pts = [(read(RT / f"dflash_h{h}_k{k}{s}.json")["tau"], tps(f"dflash_h{h}_k{k}{s}"), k) for k in dk]
            ek = [3, 5]
            ept = [(read(RT / f"frozen_h{h}_k{k}{s}.json")["tau"], tps(f"frozen_h{h}_k{k}{s}"), k) for k in ek]
            for p, color in ((pts, INK), (ept, TEAL)):
                ax.plot([q[0] for q in p], [q[1] for q in p], "-o", color=color, ms=4.2, lw=1.2, alpha=alpha,
                        zorder=3)
                if h == 0:
                    for x, y, k in p:
                        left = c == 16 and k == 5 and color == INK
                        ax.annotate(f"k={k}", (x, y), xytext=(-5 if left else 5, 3), textcoords="offset points",
                                    fontsize=6.6, color=color, ha="right" if left else "left")
        if c == 64:
            for h in (0, 1):
                ax.axhline(tps(f"none_h{h}"), color=INK, lw=.8, ls=(0, (3, 2)), alpha=1 if h == 0 else .45)
            ax.text(2.18, tps("none_h0") + 25, "plain multi-LoRA", fontsize=6.6, ha="left", va="bottom")
            (t3, s3, _), (t15, s15, _) = [(read(RT / f"dflash_h0_k{k}.json")["tau"], tps(f"dflash_h0_k{k}"), k)
                                          for k in (3, 15)]
            ax.text(2.18, 3520, f"DFlash, k 3 → 15:\nτ {100 * (t15 / t3 - 1):+.0f}%,  tokens/s "
                    f"{100 * (s15 / s3 - 1):+.0f}%".replace("-", "−"), fontsize=7, color=INK, weight="bold",
                    linespacing=1.2)
        else:
            ax.text(2.6, 2930, "DFlash peaks at k = 7\namong tested depths", fontsize=7, color=INK,
                    weight="bold", linespacing=1.2)
        ax.set(xlabel="τ  (measured online)", xlim=(2.15, 3.35))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(color=GRID, lw=.6)
        ax.set_title(f"{'ab'[c == 16]}   {c} concurrent requests", loc="left", fontsize=8.4)
    axes[0].set(ylim=(2800, 6200), ylabel="Output tokens / s")
    axes[1].set(ylim=(2250, 3000))
    h = [plt.Line2D([], [], marker="o", color=INK, label="DFlash (public)"),
         plt.Line2D([], [], marker="o", color=TEAL, label="EAGLE-3 (public)"),
         plt.Line2D([], [], color=GRAY, lw=4, alpha=.45, label="faded: split B")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False)
    save(fig, "fig7_depth_wide")

# ---------------------------------------------------------------- 7. replay

SCEN = {"ver_update_public": "public checkpoint\nreplacements", "ver_update_real": "trained checkpoint\nreplacements",
        "long_tail_steady": "steady long tail", "burst_new_storm": "burst of new\nadapters",
        "burst_new_tmf": "TMF burst", "burst_conv_remora": "Remora burst", "burst_conv_nonrem": "non-Remora burst"}

def replay():
    text = read(ROOT / "probe/stress/summary.txt")
    out = {}
    for m in re.finditer(r"=+ (\w+) =+\n(.*?)(?=\n\n|\Z)", text, re.S):
        name, body = m.group(1), m.group(2)
        vals = {}
        for line in body.splitlines():
            parts = line.split()
            if parts and parts[0] in ("static", "naive_stream", "plain_bal"):
                worst = re.search(r"min vs static: ([-+\d.]+)%", line)
                vals[parts[0]] = (float(parts[3]), float(worst.group(1)) if worst else None)
        out[name] = vals
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    for name, v in out.items():
        static = v["static"][0]
        a = (100 * (v["naive_stream"][0] / static - 1), v["naive_stream"][1])
        b = (100 * (v["plain_bal"][0] / static - 1), v["plain_bal"][1])
        arrow(ax, a, b, color="#9aa6a3", lw=.9, ms=6, z=2)
        ax.scatter(*a, s=22, color=RUST, zorder=3)
        ax.scatter(*b, s=22, color=TEAL, zorder=3)
        if name == "ver_update_public":
            ax.annotate("public checkpoint\nreplacements", a, xytext=(6, 0), textcoords="offset points",
                        fontsize=6.2, color=MUTED, va="center", ha="left", linespacing=1.05)
    ax.axhline(0, color=INK, lw=.7, ls="--")
    ax.set(xlabel="Traffic-weighted τ gain over static drafter  (%)",
           ylabel="Worst tenant's final change  (%)", ylim=(-5.3, .6), xlim=(0, 36))
    ax.grid(color=GRID, lw=.6)
    ax.set_title("Uniform replay protects the worst tenant", loc="left", fontsize=8.4)
    h = [plt.Line2D([], [], marker="o", ls="", color=RUST, label="replay in proportion to traffic"),
         plt.Line2D([], [], marker="o", ls="", color=TEAL, label="replay uniform by adapter")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=6.8, handletextpad=.2)
    save(fig, "fig8_replay")
    return out

# ---------------------------------------------------------------- 8. new kinds of work

LONG_BINS = [(0, 512), (512, 2048), (2048, 8192), (8192, 10 ** 9)]
LONG_ARMS = {"frozen_s0": "Frozen public", "once_s0": "Trained once on short answers",
             "short16_s0": "Trained once on short answers, all 16 adapters", "ttsh_s0": "TTS-style, from short-trained",
             "slive_s0": "Live, from short-trained", "fonce_s0": "Trained once on long answers",
             "base:fonce_s0": "Trained once on long base-model answers only",
             "ftts_s0": "TTS-style, from long-trained", "flive_s0": "Live, from long-trained",
             "flive_s1": "Live, from long-trained (seed 1)"}
PILOT_ARMS = {"frozen_s0": "Frozen public", "once_s0": "Trained once on short answers (8 adapters)",
              "short16_s0": "Trained once on short answers (16 adapters)", "ttsh_s0": "TTS-style, from short-trained",
              "done_s0": "Live, finished answers only", "done_s1": "Live, finished answers only (seed 1)",
              "seg_s0": "Live, unfinished answers too", "seg_s1": "Live, unfinished answers too (seed 1)"}
# Table 4 of the paper, stream tau on newly arriving adapters: frozen, trained once on history, FleetSpec.
SHORT_NEW = {"EAGLE-3": (2.44, 2.47, 2.82), "DFlash": (2.79, 2.92, 3.18)}

def long_summary():
    rel = "probe/pool/out_long/summary"
    if rel not in SNAP:
        def rows(arm):
            out = ROOT / ("probe/pool/out_longb" if arm.startswith("base:") else "probe/pool/out_long")
            arm = arm.removeprefix("base:")
            files = [out / f"{arm}.json"] if (out / f"{arm}.json").exists() else sorted(out.glob(f"{arm}_[0-9].json"))
            return [r for f in files for r in json.loads(f.read_text())["res"]]
        def bins(res):
            t = lambda z: sum(r[3] for r in z) / sum(r[4] for r in z)
            return dict(all=t(res), **{f"{lo}": t([r for r in res if lo <= r[1] < hi]) for lo, hi in LONG_BINS},
                        answers=len({r[0] for r in res}))
        new = {r[0] for r in rows("fonce_s0")}
        SNAP[rel] = dict(new={a: bins([r for r in rows(a) if r[0] in new]) for a in LONG_ARMS},
                         pilot={a: bins(rows(a)) for a in PILOT_ARMS})
    return SNAP[rel]

def long_answers():
    s = long_summary()
    write_csv("long_answers.csv", [dict(study=study, arm=names[a], answers=v["answers"], tau_all=round(v["all"], 3),
                                        **{f"tau_from_{lo}": round(v[f"{lo}"], 3) for lo, _ in LONG_BINS})
                                   for study, names in (("unseen adapters", LONG_ARMS), ("pilot", PILOT_ARMS))
                                   for a, v in s["new" if study == "unseen adapters" else "pilot"].items()])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.576), gridspec_kw=dict(width_ratios=[1, 1.75], wspace=.32))
    W = .34
    for g, (drafter, (frozen, once, live)) in enumerate(SHORT_NEW.items()):
        for j, (v, c) in enumerate(((once, RUST_L), (live, TEAL))):
            gain = 100 * (v / frozen - 1)
            a.bar(g + (j - .5) * W, gain, W * .9, color=c, zorder=2)
            a.text(g + (j - .5) * W, gain + .4, f"+{gain:.1f}%", ha="center", va="bottom", fontsize=7.2,
                   color=TEAL if j else RUST, weight="bold")
    a.set(xticks=[0, 1], xticklabels=list(SHORT_NEW), ylim=(0, 22.5), xlim=(-.6, 1.6), yticks=range(0, 21, 5),
          ylabel="τ gain over frozen, new adapters  (%)")
    a.tick_params(axis="x", length=0)
    a.grid(axis="y", color=GRID, lw=.6, zorder=0)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RUST_L), plt.Rectangle((0, 0), 1, 1, color=TEAL)],
             labels=["trained once on history", "live (FleetSpec)"], loc="upper left", frameon=False,
             fontsize=7, handlelength=1.0, labelspacing=.3, handletextpad=.4)
    panel(a, "a", "New adapters, new kinds of prompts")

    lines = [("frozen_s0", GRAY, "-", 1.2), ("once_s0", RUST_L, "-", 1.4), ("slive_s0", TEAL_L, "-", 1.6),
             ("fonce_s0", RUST, "-", 1.4), ("ftts_s0", "#b98316", (0, (3, 2)), 1.3), ("flive_s0", TEAL, "-", 2.2)]
    xs = np.arange(len(LONG_BINS))
    short = {"frozen_s0": "frozen", "once_s0": "trained once, short", "slive_s0": "live from short",
             "fonce_s0": "trained once, long", "ftts_s0": "TTS-style from long", "flive_s0": "live from long"}
    for arm, c, ls, lw in lines:
        v = s["new"][arm]
        ys = [v[f"{lo}"] for lo, _ in LONG_BINS]
        b.plot(xs, ys, color=c, ls=ls, lw=lw, marker="o", ms=3.4, zorder=3 if arm == "flive_s0" else 2)
    ends = sorted(((s["new"][arm][f"{LONG_BINS[-1][0]}"], arm, c) for arm, c, _, _ in lines), reverse=True)
    last = None
    for y, arm, c in ends:
        yy = y if last is None else min(y, last - .13)
        b.text(xs[-1] + .1, yy, f"{short[arm]}  {y:.2f}", color=c if c != TEAL_L else "#4f9e9a", fontsize=6.6,
               va="center", weight="bold" if arm == "flive_s0" else "normal")
        last = yy
    b.set(xticks=xs, xticklabels=["0–0.5K", "0.5–2K", "2–8K", "8K+"], xlim=(-.2, 4.3), ylim=(1.8, 4.15),
          xlabel="Position in the answer  (tokens)", ylabel="τ  (simulated DFlash, depth 7)")
    b.grid(color=GRID, lw=.6)
    panel(b, "b", "Long reasoning answers, five unseen adapters")
    save(fig, "fig9_long_wide")
    return {short[k]: round(s["new"][k]["all"], 3) for k, *_ in lines}

# ---------------------------------------------------------------- 9. shifting work

SHIFT_STAGES = ["Short chat", "Long math", "Long code", "JSON / zh / fr / pirate", "Short chat again"]
SHIFT_ARMS = {"frozen_s0": "Frozen public", "once_s0": "Trained once on short chat",
              "late_s0": "Retrained at each stage end", "tts": "TTS-style, from trained once",
              "recent_s0": "Live, recent-only replay", "live_s0": "Live (FleetSpec)", "live_s1": "Live (FleetSpec, seed 1)",
              "all_s0": "Pretrained on all five stages in advance",
              "late_s1": "Retrained at each stage end (seed 1)", "recent_s1": "Live, recent-only replay (seed 1)",
              "live_s2": "Live (FleetSpec, seed 2)",
              "late_s0_o13240": "Retrained at each stage end (stages in order 2-4-3-5-1)",
              "live_s0_o13240": "Live (FleetSpec, stages in order 2-4-3-5-1)",
              "late_s0_o32104": "Retrained at each stage end (stages in order 4-3-2-1-5)",
              "live_s0_o32104": "Live (FleetSpec, stages in order 4-3-2-1-5)",
              "prewarm_s0": "Pre-warm only", "both_s0": "Live + pre-warm (FleetSpec)"}
PREWARM = {"dflash/prewarm_s0": "dflash_N_clean_s0", "eagle/prewarm_s0": "eagle_N_pw_s0",
           "dflash/both_s0": "dflash_F_clean_s0", "eagle/both_s0": "eagle_F_pw_s0"}

def shift_summary():
    rel = "probe/pool/out_shift/summary"
    if rel not in SNAP:
        out = ROOT / "probe/pool/out_shift"
        t = lambda z: sum(r[4] for r in z) / sum(r[5] for r in z)
        SNAP[rel] = {}
        for d in ("dflash", "eagle"):
            for arm in SHIFT_ARMS:
                if (d, arm) == ("eagle", "tts"):  # never tuned for EAGLE-3, so not a fair baseline
                    continue
                files = sorted(out.glob(f"{d}_tts_s0_[0-9].json")) if arm == "tts" else [out / f"{d}_{arm}.json"]
                if f"{d}/{arm}" in PREWARM:
                    files = [ROOT / "probe/pool/dip/out" / (PREWARM[f"{d}/{arm}"] + ".json")]
                if not all(f.exists() for f in files) or not files:
                    continue
                data = [json.loads(f.read_text()) for f in files]
                res = [r for x in data for r in x["res"]]
                who = data[0]["info"]
                style = {}
                for a in ("json", "pirate", "french", "chinese"):
                    z = sorted((r for r in res if r[0] == 3 and who[r[1]][0] == a), key=lambda r: r[6])
                    style[a] = dict(all=t(z), first=t(z[:len(z) // 2]), second=t(z[len(z) // 2:]))
                early = []
                for s in range(5):
                    ticks = sorted({r[6] for r in res if r[0] == s})
                    early.append(t([r for r in res if r[0] == s and r[6] <= ticks[len(ticks) // 4]]))
                SNAP[rel][f"{d}/{arm}"] = dict(all=t(res), stages=[t([r for r in res if r[0] == s]) for s in range(5)],
                                               early=early, style=style)
    return SNAP[rel]

def shift():
    s = shift_summary()
    write_csv("shifting_work.csv", [dict(drafter={"dflash": "DFlash", "eagle": "EAGLE-3"}[k.split("/")[0]],
                                         arm=SHIFT_ARMS[k.split("/")[1]], tau_all=round(v["all"], 3),
                                         **{f"tau_stage{i + 1}": round(x, 3) for i, x in enumerate(v["stages"])},
                                         **{f"tau_stage{i + 1}_first_quarter": round(x, 3) for i, x in enumerate(v["early"])})
                                    for k, v in s.items()])
    write_csv("shifting_work_style.csv", [dict(drafter={"dflash": "DFlash", "eagle": "EAGLE-3"}[k.split("/")[0]],
                                               arm=SHIFT_ARMS[k.split("/")[1]], adapter=a, tau=round(x["all"], 3),
                                               tau_first_half=round(x["first"], 3), tau_second_half=round(x["second"], 3))
                                          for k, v in s.items() for a, x in v["style"].items()])
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.484), gridspec_kw=dict(wspace=.22))
    lines = [("frozen_s0", GRAY, "-", 1.2, "frozen"), ("once_s0", RUST_L, "-", 1.4, "trained once on short chat"),
             ("late_s0", RUST, "-", 1.4, "retrained at each stage end"),
             ("tts", "#b98316", (0, (3, 2)), 1.3, "TTS-style"),
             ("all_s0", INK, (0, (1, 1.5)), 1.3, "pretrained on all stages in advance"),
             ("live_s0", TEAL, "-", 2.2, "live (FleetSpec)"),
             ("both_s0", "#6b3fa0", (0, (4, 1.5)), 1.7, "live + pre-warm (FleetSpec)")]
    xs = np.arange(5)
    for ax, (d, name, ylim) in zip(axes, (("dflash", "DFlash, depth 7", (1.8, 4.25)), ("eagle", "EAGLE-3, depth 5", (1.5, 3.35)))):
        for arm, c, ls, lw, label in lines:
            if f"{d}/{arm}" not in s:
                continue
            ax.plot(xs, s[f"{d}/{arm}"]["stages"], color=c, ls=ls, lw=lw, ms=3.2, label=label,
                    marker="D" if arm == "both_s0" else "o", zorder={"both_s0": 4, "live_s0": 3}.get(arm, 2))
        ax.set(xticks=xs, xticklabels=["short\nchat", "long\nmath", "long\ncode", "JSON/zh/\nfr/pirate", "short chat\nagain"],
               ylim=ylim, ylabel="τ  (simulated)" if d == "dflash" else None)
        ax.tick_params(axis="x", length=0)
        ax.grid(color=GRID, lw=.6)
        live, once = s[f"{d}/live_s0"]["all"], s[f"{d}/once_s0"]["all"]
        panel(ax, "ab"[d == "eagle"], f"{name}: live {100 * (live / once - 1):+.1f}% over trained once")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .0), ncol=3, frameon=False,
               handlelength=2.4, labelspacing=.3, columnspacing=1.6)
    save(fig, "fig10_shift_wide")
    return {k: round(v["all"], 3) for k, v in s.items()}

SHIFT_SERVE_ARMS = {"frozen": "Frozen public", "once": "Trained once on short chat", "live": "Live (FleetSpec)",
                    "all": "Pretrained on all five stages in advance"}

def shift_serving():
    """The shifting stream served in vLLM on one H100; live arms train on a second H100."""
    rows = []
    for c, depth in ((16, {"dflash": 7, "eagle": 5}), (64, {"dflash": 3, "eagle": 3})):
        for d in ("dflash", "eagle"):
            for arm, label in SHIFT_SERVE_ARMS.items():
                for run in "abc":
                    path = RT / f"s{c}_{d}_{arm}_{run}.json"
                    if not path.exists() and f"probe/rt/out/{path.name}" not in SNAP:
                        continue
                    x = read(path)
                    rows.append(dict(concurrency=c, drafter={"dflash": "DFlash", "eagle": "EAGLE-3"}[d], depth=depth[d],
                                     arm=label, run=run, tokens_per_s=round(x["full_tok"] / x["full_s"]),
                                     tau=round(x["tau"], 3),
                                     **{f"tokens_per_s_stage{i + 1}": round(t) for i, (t, _) in enumerate(x["stage"])}))
        # s16_none_c shared its GPU with another job early on; s16_none_d is its rerun
        for run in "abd":
            path = RT / f"s{c}_none_{run}.json"
            if not path.exists() and f"probe/rt/out/{path.name}" not in SNAP:
                continue
            x = read(path)
            rows.append(dict(concurrency=c, drafter="none", depth=0, arm="Plain multi-LoRA decoding", run=run,
                             tokens_per_s=round(x["full_tok"] / x["full_s"]), tau=1.0,
                             **{f"tokens_per_s_stage{i + 1}": round(t) for i, (t, _) in enumerate(x["stage"])}))
    write_csv("shifting_work_serving.csv", rows)
    return {f"{r['concurrency']}/{r['drafter']}/{r['arm']}/{r['run']}": r["tokens_per_s"] for r in rows}

def prewarm_serving():
    """Live with and without pre-warming, same trainer, 16 concurrent requests. The new-adapter columns count only the
    time when every request in flight belongs to the JSON/zh/fr/pirate stage."""
    rel = "probe/rt/out/prewarm_summary"
    if rel not in SNAP:
        SNAP[rel] = []
        for d, pre in (("dflash", "pwx"), ("eagle", "pwc")):
            for arm, label in (("live", "Live"), (pre, "Live + pre-warm")):
                for run in "abc":
                    x = json.loads((RT / f"pw_{d}_{arm}_{run}.json").read_text())
                    lo, hi = max(r[4] for r in x["log"] if r[1] < 3), min(r[3] for r in x["log"] if r[1] == 4)
                    w = [t for t in x["tick"] if lo <= t[0] <= hi]
                    sec, tok, steps, acc = [b - a for a, b in zip(w[0], w[-1])]
                    SNAP[rel].append(dict(drafter={"dflash": "DFlash", "eagle": "EAGLE-3"}[d], arm=label, run=run,
                                          tokens_per_s=round(x["full_tok"] / x["full_s"]),
                                          new_adapter_tokens_per_s=round(tok / sec),
                                          new_adapter_tau=round(1 + acc / steps, 3)))
    write_csv("prewarm_serving.csv", SNAP[rel])
    return SNAP[rel]

# ---------------------------------------------------------------- 10. one shared live drafter vs one per adapter

def live_sharing_summary():
    rel = "probe/pool/sharing/summary"
    if rel not in SNAP:
        pool = ROOT / "probe/pool"
        t = lambda rows: sum(r[4] for r in rows) / sum(r[5] for r in rows)
        tp = lambda x: sum(a for a, _ in x) / sum(b for _, b in x)
        def fleet(d, arm, s):
            if d == "dflash" and arm in ("once", "bal"):
                files = [pool / f"out_fleet/{arm}_s{s}.json"]
            else:
                files = sorted(pool.glob(f"out_fleet3/{d}_{arm}_s{s}.json")) + sorted(pool.glob(f"out_fleet3/{d}_{arm}_s{s}_[0-9].json"))
            data = [json.loads(f.read_text()) for f in files]
            H, rows, fin = data[0]["H"], [r for x in data for r in x["stream"]], {}
            for x in data:
                fin.update(x["final"])
            new, seen = [], collections.Counter()
            for r in sorted(rows, key=lambda r: r[2]):
                if r[1] not in H and r[1] != "remora" and seen[r[1]] < 25:
                    new.append(r); seen[r[1]] += 1
            return dict(all=t([r for r in rows if r[1] != "remora"]),
                        new=t([r for r in rows if r[1] not in H and r[1] != "remora"]),
                        remora=t([r for r in rows if r[1] == "remora"]), first25=t(new),
                        heldout=float(np.mean([tp(v) for v in fin.values()])))
        def shift(d, arm):
            files = [pool / f"out_shift/{d}_{arm}_s0.json"] if arm != "own" else sorted(pool.glob(f"out_shift/{d}_own_s0_[0-9].json"))
            res = [r for f in files for r in json.loads(f.read_text())["res"]]
            ts = lambda z: sum(r[4] for r in z) / sum(r[5] for r in z)
            return dict(all=ts(res), stages=[ts([r for r in res if r[0] == s]) for s in range(5)])
        SNAP[rel] = dict(fleet={f"{d}/{arm}/s{s}": fleet(d, arm, s) for d in ("dflash", "eagle")
                                for arm in ("once", "own", "bal") for s in (0, 1)},
                         shift={f"{d}/{arm}": shift(d, arm) for d in ("dflash", "eagle") for arm in ("once", "own", "live")})
    return SNAP[rel]

SHARE_ARMS = {"once": "Trained once on history", "own": "Live, one drafter per adapter (same total training)",
              "bal": "Live, one shared drafter (FleetSpec)", "live": "Live, one shared drafter (FleetSpec)"}

def live_sharing():
    s = live_sharing_summary()
    DR = {"dflash": "DFlash", "eagle": "EAGLE-3"}
    write_csv("sharing.csv", [dict(test="changing fleet", drafter=DR[k.split("/")[0]], arm=SHARE_ARMS[k.split("/")[1]],
                                   seed=k.split("/")[2][1:], **{f"tau_{m}": round(v[m], 3) for m in ("all", "new", "first25", "remora", "heldout")})
                              for k, v in s["fleet"].items()] +
              [dict(test="shifting work", drafter=DR[k.split("/")[0]], arm=SHARE_ARMS[k.split("/")[1]], seed=0,
                    tau_all=round(v["all"], 3), tau_new="", tau_first25="", tau_remora="", tau_heldout="")
               for k, v in s["shift"].items()])
    gain = lambda a, b: 100 * (a / b - 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.392), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=.28))
    W = .36
    groups = [("Fleet\nEAGLE-3", "fleet", "eagle"), ("Fleet\nDFlash", "fleet", "dflash"),
              ("Shifting work\nEAGLE-3", "shift", "eagle"), ("Shifting work\nDFlash", "shift", "dflash")]
    for g, (label, test, d) in enumerate(groups):
        for j, (arm, c) in enumerate((("own", RUST_L), ("bal" if test == "fleet" else "live", TEAL))):
            if test == "fleet":
                vals = [gain(s["fleet"][f"{d}/{arm}/s{q}"]["all"], s["fleet"][f"{d}/once/s{q}"]["all"]) for q in (0, 1)]
            else:
                vals = [gain(s["shift"][f"{d}/{arm}"]["all"], s["shift"][f"{d}/once"]["all"])]
            x = g + (j - .5) * W
            a.bar(x, np.mean(vals), W * .9, color=c, zorder=2)
            if len(vals) > 1:
                a.scatter([x] * len(vals), vals, s=7, color=INK, zorder=3, lw=0)
            a.text(x, max(vals) + .3, f"+{np.mean(vals):.1f}%", ha="center", va="bottom", fontsize=6.8,
                   color=TEAL if j else RUST, weight="bold")
    a.set(xticks=range(4), xticklabels=[g[0] for g in groups], ylim=(0, 16.5), ylabel="τ gain over trained once  (%)")
    a.tick_params(axis="x", length=0)
    a.grid(axis="y", color=GRID, lw=.6, zorder=0)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RUST_L), plt.Rectangle((0, 0), 1, 1, color=TEAL)],
             labels=["one live drafter per adapter", "one shared live drafter (FleetSpec)"], loc="upper left",
             frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=.4)
    panel(a, "a", "All requests, same total training")
    for g, d in enumerate(("eagle", "dflash")):
        for j, (arm, c) in enumerate((("own", RUST_L), ("bal", TEAL))):
            vals = [gain(s["fleet"][f"{d}/{arm}/s{q}"]["first25"], s["fleet"][f"{d}/once/s{q}"]["first25"]) for q in (0, 1)]
            x = g + (j - .5) * W
            b.bar(x, np.mean(vals), W * .9, color=c, zorder=2)
            b.scatter([x, x], vals, s=7, color=INK, zorder=3, lw=0)
            b.text(x, max(vals) + .12, f"+{np.mean(vals):.1f}%", ha="center", va="bottom", fontsize=6.8,
                   color=TEAL if j else RUST, weight="bold")
    b.set(xticks=[0, 1], xticklabels=["EAGLE-3", "DFlash"], ylim=(0, 4.6), xlim=(-.6, 1.6))
    b.tick_params(axis="x", length=0)
    b.grid(axis="y", color=GRID, lw=.6, zorder=0)
    panel(b, "b", "A new adapter's first 25 requests")
    save(fig, "fig11_sharing_wide")
    return {k: {m: round(x, 3) for m, x in v.items() if m != "stages"} for k, v in {**s["fleet"], **s["shift"]}.items()}

# ---------------------------------------------------------------- 11. one trainer feeding a fleet of servers

FLEET_LIVE = {1: "live1", 3: "live3", 7: "live7a"}
FLEET_EIGHT = [("7 live +\ntrainer GPU", {"eagle": ["live7a"], "dflash": ["live7a"]}),
               ("8 live,\nshared GPU", {"eagle": ["share8a", "share8b"], "dflash": ["share8a", "share8b"]}),
               ("8 live,\nshared, faster\ntrainer", {"eagle": ["fast16"], "dflash": ["fast32"]}),
               ("8 live,\nshared, faster,\nfewer steps", {"eagle": ["fast40", "fast40b"], "dflash": ["fast80"]})]

def fleet_runs(tag):
    """Per-server results of one multi-server run, or [] if it has not finished."""
    names = [f"fl_{tag}_{j}.json" for j in range(8)]
    have = [n for n in names if (RT / n).exists() or f"probe/rt/out/{n}" in SNAP]
    return [read(RT / n) for n in have]

def fleet_scaling():
    """Each server serves its own copy of the shifting-work mix at 16 concurrent requests; live servers capture
    their hidden states for one shared trainer. Gains are against the same server's stream with the trained-once drafter."""
    DR = {"dflash": "DFlash", "eagle": "EAGLE-3"}
    tps1 = lambda x: x["full_tok"] / x["full_s"]
    rows, per, eight = [], {}, {}
    for d, D in (("eagle", "E"), ("dflash", "D")):
        once = [r for r in (fleet_runs(f"f{D}_once8a"), fleet_runs(f"f{D}_once8b")) if len(r) == 8]
        base = [mean(tps1(r[j]) for r in once) for j in range(8)]
        btau = [mean(r[j]["tau"] for r in once) for j in range(8)]
        total0 = mean(sum(map(tps1, r)) for r in once)
        for n, tag in FLEET_LIVE.items():
            S = fleet_runs(f"f{D}_{tag}")
            g = [100 * (tps1(x) / base[j] - 1) for j, x in enumerate(S)]
            gt = [100 * (x["tau"] / btau[j] - 1) for j, x in enumerate(S)]
            per[d, n] = dict(gain=mean(g), servers=g, tau_gain=mean(gt))
            rows.append(dict(test="servers per trainer", drafter=DR[d], config=f"{n} live servers + trainer GPU", run=tag,
                             servers=n, gpus=n + 1, tokens_per_s=round(sum(map(tps1, S))),
                             gain_per_server_pct=round(mean(g), 2), tau_gain_pct=round(mean(gt), 2)))
        for label, tags in FLEET_EIGHT:
            vals = []
            for tag in tags[d]:
                S = fleet_runs(f"f{D}_{tag}")
                if len(S) != 8 - (tag == "live7a"):
                    continue
                total = sum(map(tps1, S))
                vals.append(100 * (total / total0 - 1))
                rows.append(dict(test="same eight GPUs", drafter=DR[d], config=label.replace("\n", " "), run=tag,
                                 servers=len(S), gpus=8, tokens_per_s=round(total), gain_per_server_pct="",
                                 tau_gain_pct="", gain_total_pct=round(vals[-1], 2)))
            if vals:
                eight[d, label] = vals
        rows.append(dict(test="same eight GPUs", drafter=DR[d], config="8 trained once", run="once8a/once8b", servers=8,
                         gpus=8, tokens_per_s=round(total0), gain_per_server_pct="", tau_gain_pct="", gain_total_pct=0))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv("fleet_scaling.csv", [{k: r.get(k, "") for k in keys} for r in rows])

    COL = {"eagle": TEAL, "dflash": RUST}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=.28))
    ns = np.array(sorted(FLEET_LIVE))
    nb = np.linspace(6, 16, 60)
    a.plot(nb, 100 / nb, color=GRAY, ls=(0, (3, 2)), lw=1.1, zorder=1)
    a.text(8.4, 13.4, "own trainer GPU\npays off above", fontsize=6.3, color=MUTED, ha="left", va="bottom",
           linespacing=1.1)
    for d in ("eagle", "dflash"):
        a.plot(ns, [per[d, n]["gain"] for n in ns], color=COL[d], lw=2, marker="o", ms=4, zorder=3, label=DR[d])
        a.plot(ns, [per[d, n]["tau_gain"] for n in ns], color=COL[d], lw=1, ls=(0, (1, 1.5)), zorder=2)
        for n in ns:
            a.scatter([n] * len(per[d, n]["servers"]), per[d, n]["servers"], s=5, color=COL[d], alpha=.45, lw=0, zorder=2)
    a.set(xscale="log", xticks=[1, 2, 4, 8, 16], xlim=(.85, 18), ylim=(-.5, 20.5), yticks=range(0, 21, 4),
          xlabel="live servers fed by one trainer", ylabel="gain over trained once  (%)")
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.grid(color=GRID, lw=.6, zorder=0)
    a.legend(handles=[plt.Line2D([], [], color=TEAL, lw=2), plt.Line2D([], [], color=RUST, lw=2),
                      plt.Line2D([], [], color=INK, lw=2), plt.Line2D([], [], color=INK, lw=1, ls=(0, (1, 1.5)))],
             labels=["EAGLE-3", "DFlash", "throughput per server", "τ"], loc="upper left", ncol=2, frameon=False,
             fontsize=6.5, handlelength=1.6, columnspacing=1.0)
    panel(a, "a", "One trainer, more servers")
    groups = [label for label, _ in FLEET_EIGHT if any((d, label) in eight for d in ("eagle", "dflash"))]
    W = .36
    for g, label in enumerate(groups):
        for j, d in enumerate(("eagle", "dflash")):
            if (d, label) not in eight:
                continue
            vals = eight[d, label]
            x = g + (j - .5) * W
            m = mean(vals)
            b.bar(x, m, W * .9, color=COL[d], zorder=2)
            if len(vals) > 1:
                b.scatter([x] * len(vals), vals, s=6, color=INK, zorder=3, lw=0)
            b.text(x, m + (.35 if m >= 0 else -.35), f"{m:+.1f}%", ha="center", va="bottom" if m >= 0 else "top",
                   fontsize=6.6, color=COL[d], weight="bold")
    b.axhline(0, color=INK, lw=.8, zorder=1)
    b.set(xticks=range(len(groups)), xticklabels=groups, xlim=(-.6, len(groups) - .4), ylim=(-11.5, 9),
          ylabel="total tokens/s vs trained once  (%)")
    b.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    b.tick_params(axis="x", length=0, labelsize=6.6)
    b.grid(axis="y", color=GRID, lw=.6, zorder=0)
    panel(b, "b", "The same eight GPUs")
    save(fig, "fig12_fleet")
    return {**{f"{d}/{n} servers": round(v["gain"], 1) for (d, n), v in per.items()},
            **{f"{d}/{k.replace(chr(10), ' ')}": [round(x, 1) for x in v] for (d, k), v in eight.items()}}

# ---------------------------------------------------------------- 12. the vLLM plugin (livedraft)

LD = ROOT / "probe/ld"
PLUGIN_GREEDY = {("eagle", "trained once"): ["e64_once1", "e64_once2"], ("eagle", "live"): ["e64_live3", "e64_live4"],
                 ("eagle", "live, unoptimized trainer"): ["e64_live1", "e64_live2"],
                 ("dflash", "trained once"): ["d64_once1", "d64_once2"], ("dflash", "live"): ["d64_live1", "d64_live2"]}
LAT_ARMS = {"none": "plain multi-LoRA decoding", "once": "trained once", "live": "live, trainer on its own GPU",
            "share": "live, trainer sharing the server's GPU"}
LAT_RATES = (2000, 2800, 3500, 5000)

def plugin_throughput():
    """The shifting stream at 64 concurrent requests on a plain `vllm serve` with the livedraft plugin."""
    DR = {"dflash": "DFlash", "eagle": "EAGLE-3"}
    rows = []
    for (d, arm), tags in PLUGIN_GREEDY.items():
        for tag in tags:
            x = read(LD / f"out_{tag}.json")
            rows.append(dict(drafter=DR[d], arm=arm, temperature=0.0, run=tag, tokens_per_s=x["full_tok"] / x["full_s"],
                             tau=round(x["tau"], 3)))
    for d in ("eagle", "dflash"):
        for arm, name in (("once", "trained once"), ("live", "live")):
            for temp in ("0.7", "1.0"):
                for run in "ab":
                    x = read(LD / f"out_smp_{d[0]}_{arm}_{temp}_{run}.json")
                    rows.append(dict(drafter=DR[d], arm=name, temperature=float(temp), run=run,
                                     tokens_per_s=x["full_tok"] / x["full_s"], tau=round(x["tau"], 3)))
    write_csv("plugin_throughput.csv", [{**r, "tokens_per_s": round(r["tokens_per_s"])} for r in rows])
    gain = {}
    for d in DR.values():
        for temp in (0.0, 0.7, 1.0):
            m = lambda arm: mean(r["tokens_per_s"] for r in rows if (r["drafter"], r["arm"], r["temperature"]) == (d, arm, temp))
            gain[f"{d}/T={temp}"] = round(100 * (m("live") / m("trained once") - 1), 1)
    return gain

FINAL_ARMS = {"public": "frozen public", "once": "trained once", "share160": "live, shared GPU", "own40": "live, second GPU",
              "share40": "live, shared GPU, every 40"}

def final_throughput():
    """The shifting stream with the plugin's final settings (rank-32 updates, greedy), at 16 and 64 requests in flight, three
    runs each. At 64 a trainer that shares the GPU never runs, so those arms are only at 16; every 40 was run once."""
    rows = []
    for c in (16, 64):
        for d, a, drafter, arm in [("plain", "", "none", "plain decoding")] + [(d, f"_{a}", n, arm) for d, n in (("eagle3", "EAGLE-3"),
                                   ("dflash", "DFlash")) for a, arm in FINAL_ARMS.items() if c == 16 or "share" not in a]:
            for r in range(1, 2 if a == "_share40" else 4):
                x = read(LD / f"out_shift_{d}{a}_c{c}_r{r}.json")
                rows.append(dict(drafter=drafter, arm=arm, in_flight=c, run=r, tokens_per_s=x["full_tok"] / x["full_s"],
                                 tau=round(x["tau"], 3) if a else ""))
    write_csv("plugin_throughput_final.csv", [{**r, "tokens_per_s": round(r["tokens_per_s"])} for r in rows])
    mean_of = {}
    for r in rows:
        mean_of.setdefault(f'{r["drafter"]}, {r["arm"]}, {r["in_flight"]}', []).append(r["tokens_per_s"])
    return {k: round(mean(v)) for k, v in mean_of.items()}

def plugin_latency():
    """Time per request under Poisson arrivals at a fixed offered load, 64 requests at most in flight."""
    DR = {"dflash": "DFlash", "eagle": "EAGLE-3"}
    lat, rows = {}, []
    for d in ("eagle", "dflash"):
        for arm in LAT_ARMS:
            for rate in LAT_RATES:
                for run in "01":
                    path = LD / f"out_lat_{'e' if arm == 'none' else d[0]}_{arm}_{rate}_{run}.json"
                    if not path.exists() and f"probe/ld/{path.name}" not in SNAP:
                        continue
                    x = read(path)["latency"]
                    lat.setdefault((d, arm, rate), []).append(mean(x))
                    if arm != "none" or d == "eagle":
                        rows.append(dict(drafter="none" if arm == "none" else DR[d], arm=LAT_ARMS[arm], offered_tokens_per_s=rate,
                                         run=run, mean_s=round(mean(x), 2), median_s=round(median(x), 2)))
    write_csv("serving_latency.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=.1))
    style = {"none": (GRAY, (0, (3, 2)), 1.2), "share": (GRAY_L, "-", 1.4), "once": (RUST_L, "-", 1.6), "live": (TEAL, "-", 2.2)}
    change = {}
    for ax, d in zip(axes, ("eagle", "dflash")):
        for arm, (c, ls, lw) in style.items():
            pts = [(r, mean(lat[d, arm, r])) for r in LAT_RATES if (d, arm, r) in lat]
            ax.plot(*zip(*pts), color=c, ls=ls, lw=lw, marker="o", ms=3.2, label=LAT_ARMS[arm], zorder=3 if arm == "live" else 2)
        for r in LAT_RATES:
            if (d, "live", r) in lat and (d, "once", r) in lat:
                live, once = mean(lat[d, "live", r]), mean(lat[d, "once", r])
                change[f"{DR[d]}/{r}"] = round(100 * (live / once - 1), 1)
                ax.annotate(f"{100 * (live / once - 1):.0f}%", (r, live), xytext=(0, -11), textcoords="offset points",
                            ha="center", fontsize=6.8, color=TEAL, weight="bold")
        ax.set(yscale="log", xticks=[2000, 3000, 4000, 5000], xlim=(1700, 5300), ylim=(1.8, 140),
               xlabel="offered load (output tokens/s requested)", ylabel="mean time per request (s)" if d == "eagle" else None)
        ax.set_yticks([2, 5, 10, 20, 50, 100])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(color=GRID, lw=.6)
        panel(ax, "ab"[d == "dflash"], f"{DR[d]}: live vs trained once")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.8, labelspacing=.25)
    save(fig, "fig13_latency")
    return change

TAIL = ROOT / "probe/tail/out"
# (largest adapter rank, server, drafter) -> runs. "vllm" is tuned vLLM with the same plugin, trainer and drafter.
MULTILORA = {
    ("256", "vllm", "trained once"): ["L7_tuned_20_s2", "L7_tuned_20_s3", "F_hr_vllm_frozen_s4"],
    ("256", "vllm", "live"): ["F_hr_vllm_live_s2", "F_hr_vllm_live_s3", "F_hr_vllm_live_s4"],
    ("256", "ours", "trained once"): ["P_hr_ours_frozen_s2", "P_hr_ours_frozen_s3", "P_hr_ours_frozen_s4"],
    ("256", "ours", "live"): ["P_hr_ours_live_s2", "P_hr_ours_live_s3", "P_hr_ours_live_s4"],
    ("64", "vllm", "trained once"): ["F_r64_vllm_frozen_s2", "F_r64_vllm_frozen_s3"],
    ("64", "vllm", "live"): ["F_r64_vllm_live_s2", "F_r64_vllm_live_s3"],
    ("64", "ours", "trained once"): ["P_r64_ours_frozen_s2", "P_r64_ours_frozen_s3"],
    ("64", "ours", "live"): ["P_r64_ours_live_s2", "P_r64_ours_live_s3"],
}
MULTILORA_LOAD = {("vllm", "256"): ["o_aurora", "F_open_hr_vllm_live_s3"], ("vllm", "64"): ["o_r64_aurora", "P_open_r64_vllm_live_s3"],
                  ("ours", "256"): ["P_open_hr_ours_live_s2", "P_open_hr_ours_live_s3"]}

def tail_rows(tag):
    rel = f"probe/tail/out/{tag}"
    if rel not in SNAP:
        keep = ("seed", "rate", "tok_s", "tau", "ttft50", "waiting")
        SNAP[rel] = [{**{k: r[k] for k in keep if k in r}, **({"short": r["open"]["short"]} if r.get("rate") else {})}
                     for r in map(json.loads, (TAIL / f"{tag}.jsonl").open())]
    return SNAP[rel]

def multilora():
    """Appendix: 256 adapters on one H100, our adapter memory against tuned vLLM, with and without live learning."""
    rows, rates = [], []
    for (rank, server, drafter), tags in MULTILORA.items():
        for tag in tags:
            x = tail_rows(tag)
            rows.append(dict(largest_rank=rank, server=server, drafter=drafter, seed=x[0]["seed"],
                             tokens_per_s=round(mean(r["tok_s"] for r in x)), tau=round(mean(r["tau"] for r in x), 3),
                             median_ttft_s=round(median(r["ttft50"] for r in x), 2)))
    for (server, rank), tags in MULTILORA_LOAD.items():
        for tag in tags:
            for r in tail_rows(tag):
                rates.append(dict(largest_rank=rank, server=server, seed=r["seed"], requests_per_s=r["rate"], tau=round(r["tau"], 2),
                                  short_ttft_median_s=round(r["short"]["ttft50"], 3), short_ttft_p99_s=round(r["short"]["ttft99"], 3),
                                  short_ms_per_token=round(1e3 * r["short"]["tpot50"], 1), waiting_at_end=r["waiting"]))
    write_csv("multilora_throughput.csv", rows)
    write_csv("multilora_load.csv", rates)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.392), gridspec_kw=dict(wspace=.28, width_ratios=[1, 1.05]))
    bars = [("vllm", "trained once", RUST_L), ("vllm", "live", RUST), ("ours", "trained once", TEAL_L), ("ours", "live", TEAL)]
    summary = {}
    for g, rank in enumerate(("256", "64")):
        for i, (server, drafter, c) in enumerate(bars):
            v = [r["tokens_per_s"] for r in rows if (r["largest_rank"], r["server"], r["drafter"]) == (rank, server, drafter)]
            x = g + .2 * (i - 1.5)
            a.bar(x, mean(v) / 1e3, .18, color=c, label=f"{'vLLM' if server == 'vllm' else 'rank-aware'}, {drafter}" if g == 0 else None)
            a.scatter([x] * len(v), [y / 1e3 for y in v], s=5, color=INK, zorder=4, lw=0)
            a.text(x, mean(v) / 1e3 + .22, f"{mean(v) / 1e3:.1f}", ha="center", fontsize=6.8)
            summary[rank, server, drafter] = mean(v)
    a.set(xticks=[0, 1], xticklabels=["3% of requests use\nranks 128\u2013256", "no adapter above\nrank 64"], ylim=(0, 13.2), yticks=[0, 3, 6, 9],
          ylabel="output tokens/s (thousands)")
    a.tick_params(axis="x", length=0)
    a.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.5, handlelength=1, columnspacing=1, labelspacing=.25)
    panel(a, "a", "Throughput, 64 requests running")
    for server, rank, c, ls, name in (("vllm", "256", RUST, "-", "vLLM + live drafter"), ("vllm", "64", RUST_L, (0, (3, 2)), "same, none above rank 64"),
                                      ("ours", "256", TEAL, "-", "rank-aware + live drafter")):
        pts = collections.defaultdict(list)
        for r in rates:
            if (r["server"], r["largest_rank"]) == (server, rank):
                pts[r["requests_per_s"]].append(r["short_ttft_median_s"])
        b.plot(sorted(pts), [mean(pts[k]) for k in sorted(pts)], color=c, ls=ls, lw=2, marker="o", ms=3.4, label=name)
        for k, v in pts.items():
            b.vlines(k, min(v), max(v), color=c, lw=1)
    b.set(yscale="log", ylim=(.03, 400), xticks=[2, 3, 4.5, 6, 7.5], xlabel="requests per second", ylabel="median wait for first token (s)")
    b.set_yticks([.1, 1, 10, 100])
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.grid(color=GRID, lw=.6)
    b.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.8, labelspacing=.25)
    panel(b, "b", "Short requests at steady traffic")
    save(fig, "fig15_multilora_wide")
    return {" ".join(k): round(v) for k, v in summary.items()}

def curves():
    """Training and held-out loss: the one-time DFlash training that live learning starts from, and the live trainer's loss."""
    d = read(ROOT / "probe/pool/out_curve/dhist0_curve.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.392), gridspec_kw=dict(wspace=.25))
    tr = np.array(d["train"]); k = 10; sm = np.convolve(tr, np.ones(k) / k, mode="valid")
    a.plot(d["step"], tr, color=GRAY_L, lw=.6)
    a.plot(np.array(d["step"][k - 1:]), sm, color=GRAY, lw=1.6, label="training batches (10-step mean)")
    a.plot(d["val_step"], d["val_seen"], color=TEAL, lw=2, marker="o", ms=2.6, label="held out: new prompts, same 8 adapters")
    a.plot(d["val_step"], d["val_unseen"], color=RUST, lw=2, marker="o", ms=2.6, label="held out: 8 adapters never trained on")
    ep = len(d["step"]) / 3
    for e in (ep, 2 * ep):
        a.axvline(e, color=GRID, lw=1, zorder=0)
    a.set(xlabel="optimizer step (3 epochs)", ylabel="weighted cross-entropy (nats/token)", ylim=(.9, 2.4))
    a.legend(loc="upper right", frameon=False, fontsize=6.6, labelspacing=.25, handlelength=1.4)
    panel(a, "a", "One-time training (DFlash)")
    rows = []
    for drafter, tag, c in (("DFlash", "dlive", TEAL), ("EAGLE-3", "live", RUST)):
        for run in "abc":
            text = read(ROOT / f"probe/tail/e2e/{tag}_{run}.train.log")
            pts = [(int(m.group(2)), float(m.group(3)), m.group(1)) for m in re.finditer(r"(\d\d:\d\d:\d\d) livedraft: step (\d+), version \d+, loss ([0-9.]+)", text)]
            x, y, clock = zip(*pts)
            b.plot(x, y, color=c, lw=1.1, alpha=.85, label=drafter if run == "a" else None)
            if run == "a":     # where each stage of the stream began, in live updates (stage = first request of that stage)
                import datetime
                st = read(ROOT / f"probe/tail/out/e2e_{tag}_{run}.json")["stage_start"]
                day = datetime.datetime.fromtimestamp(st[0], datetime.timezone.utc).date()
                sec = [datetime.datetime.combine(day, datetime.time.fromisoformat(h), datetime.timezone.utc).timestamp() for h in clock]
                at = list(np.interp(st, sec, x)) + [x[-1]]
                yb = 2.86 if drafter == "DFlash" else 2.68
                for i, lab in enumerate(("chat", "math", "code", "style", "chat")):
                    b.plot([at[i] + 3, at[i + 1] - 3], [yb, yb], color=c, lw=2.2, solid_capstyle="butt")
                    b.text((at[i] + at[i + 1]) / 2, yb + .03, lab, ha="center", va="bottom", fontsize=6, color=c)
            rows += [dict(drafter=drafter, run=run, update=i, loss=l) for i, l, _ in pts]
    b.set(xlabel="live update", ylabel="training cross-entropy (nats/token)", ylim=(.5, 3.0))
    b.legend(loc="lower right", frameon=False, fontsize=6.6)
    panel(b, "b", "Live training on the shifting stream")
    for ax in (a, b):
        ax.grid(color=GRID, lw=.6)
    save(fig, "fig16_curves_wide")
    write_csv("training_curves.csv", [dict(kind="one-time", step=s, train=t, held_out_seen="", held_out_unseen="") for s, t in zip(d["step"], d["train"])]
              + [dict(kind="one-time held-out", step=s, train="", held_out_seen=x, held_out_unseen=y) for s, x, y in zip(d["val_step"], d["val_seen"], d["val_unseen"])])
    write_csv("live_training_loss.csv", rows)
    return dict(seen=(round(d["val_seen"][0], 3), round(min(d["val_seen"]), 3), round(d["val_seen"][-1], 3)),
                unseen=(round(d["val_unseen"][0], 3), round(min(d["val_unseen"]), 3), round(d["val_unseen"][-1], 3)))

# ---------------------------------------------------------------- real serving trace (WildChat)

# every arm of the trace study: the runs on the trace and on its second sample. Live trainers train rank-32 updates. On the
# serving GPU ("shared") a step waits for 40 new pieces with EAGLE-3 and 160 with DFlash; on a second GPU ("own"), for 40
TRACE_SETS = {
    "EAGLE-3": {"once": ["A_fix", "A_fix_s1"], "shared": ["A_share_lora_lr3e4", "A_share_lora_lr3e4_s1"],
                "own": ["A_own_lora_lr3e4", "A_own_lora_lr3e4_s1"]},
    "DFlash": {"once": ["Ad_k3", "Lt_once", "Ad3_fix_s1", "Lt_once_s1"], "shared": ["Ad3_share_lora_e160", "Ad3_share_lora_e160_s1"],
               "own": ["Ad3_lora_own", "Ad3_lora_own_s1"]}}
TRACE_LOADS = {"EAGLE-3": {.5: {"once": "A05_fix", "shared": "A05_share_lora"}, .8: {"once": "A08_fix", "shared": "A08_share_lora"}},
               "DFlash": {.5: {"once": "Ad3_fix_k05", "shared": "Ad3_share_lora_k05_e160"},
                          .8: {"once": "Ad3_fix_k08", "shared": "Ad3_share_lora_k08_e160"}}}
TRACE_RUNS = {"A": ("A_none", *(t for d in TRACE_SETS.values() for runs in d.values() for t in runs),
                    *(t for d in TRACE_LOADS.values() for runs in d.values() for t in runs.values()),
                    "A_share_lora_e160", "A_share_lora_e160_s1", "Lt_lora32", "Lt_lora32_s1", "Ad3_share_lora_k05", "Ad3_share_lora_k08",  # the other pace
                    "A_share_vocab", "A_share_vocab_s1", "A_share", "A_share_s1",  # the whole drafter; with the released words
                    "Lt_bf16", "Lt_bf16_s1", "Lt_cpu", "Lt_cpu_s1",  # the whole drafter with lighter optimizers
                    "Ae_k1", "Ae_k2", "Ae_k4", "Ae_k5", "Ad_k2", "Ad_k4", "Ad_k5", "Ad_fix"),  # the depth sweep; Ad_fix is depth 7
              "C": ("C_fix", "C_fix_s1", "C_co", "C_co_s1", "LtC_once", "LtC_once_s1", "LtC_lora32", "LtC_lora32_s1",
                    "LtC_bf16", "LtC_bf16_s1", "LtC_cpu", "LtC_cpu_s1")}
TRACE_ARMS = {"A_fix": "once", "A_share_lora_lr3e4": "shared", "A_own_lora_lr3e4": "own"}
TRACE_COLOR = {"once": RUST, "shared": TEAL_L, "own": TEAL}
TRACE_LABEL = {"once": "trained once", "shared": "live, trainer on the serving GPU", "own": "live, trainer on a second GPU"}


def mech_inputs():
    """Mechanism measurements for the blog walkthrough (probe/mech): where adapters make their token decisions, how
    well one token's state names the adapter, and how much the pooled EAGLE-3 drafter loses with base-model features."""
    key = "mech/walkthrough"
    if key in SNAP:
        return SNAP[key]
    mech, out_dir = ROOT / "probe/mech", Path("/dev/shm/dev_patel_pool/mech_out")
    if not out_dir.exists():  # it was kept in memory and is gone; the snapshot has what the figure needs
        SNAP[key] = json.load(gzip.open(SNAP_PATH, "rt"))[key]
        return SNAP[key]
    tr = json.loads((mech / "trunc.json").read_text()); probe = tr.pop("_probe")
    t = lambda req: sum(a for a, _ in req) / sum(b for _, b in req)
    ada = json.loads((out_dir / "B40_shared_L2-18-33_all_s0.json").read_text())
    base = json.loads((out_dir / "eval_B40_shared_L2-18-33_all_s0_L2-18-33_all_s0_basefeats.json").read_text())
    layers = sorted(int(k) for k in tr["remora"]["prefix"])
    out = {"layers": layers,
           "prefix": [[float(np.median([v["prefix"][str(L)] for v in tr.values()])), min(v["prefix"][str(L)] for v in tr.values()),
                       max(v["prefix"][str(L)] for v in tr.values())] for L in layers],
           "probe": [[int(k), float(v)] for k, v in sorted(probe.items(), key=lambda kv: int(kv[0]))],
           "adapters": [{"name": n, "flip": tr[n]["flip"], "dh33": tr[n]["dh"][33], "tau": t(ada[n]["req"]),
                         "tau_base": t(base[n]["req"])} for n in tr if n in ada and n in base]}
    SNAP[key] = out
    return out

def mech():
    """Figure: why one drafter can serve every adapter. (a) By layer, the median share of an adapter's token changes
    already made when its LoRA is applied only below that layer (band: range over 16 adapters), and the accuracy of a
    linear probe that names the active adapter from one token's state. (b) Per adapter, the tau the pooled EAGLE-3
    drafter loses when it reads base-model features, against how far the adapter moves the layer-33 state."""
    M = mech_inputs(); L = np.array(M["layers"]); P = np.array(M["prefix"])
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(3.45, 1.72), gridspec_kw={"wspace": .5})
    axa.fill_between(L, 100 * P[:, 1], 100 * P[:, 2], color=TEAL_L, alpha=.45, lw=0)
    axa.plot(L, 100 * P[:, 0], color=TEAL, lw=1.3, marker="o", ms=2.4)
    pr = np.array(M["probe"]); axa.plot(pr[:, 0], 100 * pr[:, 1], color=RUST, lw=1.3, marker="s", ms=2.4)
    axa.axhline(100 / 16, color=MUTED, lw=.6, ls=":")
    axa.text(36, 9, "chance", fontsize=5.6, color=MUTED, ha="right")
    axa.text(36, 22, "token changes\nalready made", fontsize=5.8, color=TEAL, ha="right")
    axa.text(1, 88, "probe names\nthe adapter", fontsize=5.8, color=RUST)
    axa.set(xlim=(0, 37), ylim=(0, 102), xticks=[0, 9, 18, 27, 36], xlabel="layer", ylabel="%")
    axa.grid(color=GRID, lw=.5); panel(axa, "a", "Where adapters act")
    A = M["adapters"]; x = np.array([100 * a["dh33"] for a in A]); y = np.array([100 * (1 - a["tau_base"] / a["tau"]) for a in A])
    r = float(np.corrcoef(x, y)[0, 1])
    axb.scatter(x, y, s=9, color=TEAL, ec="white", lw=.4, zorder=3)
    for a, xi, yi in zip(A, x, y):
        if yi > 15: axb.text(xi - 2, yi, {"remora": "Remora", "torch": "Torchlight"}.get(a["name"], a["name"]), fontsize=5.8, ha="right", va="center")
    axb.text(3, 33, f"r = {r:.2f}", fontsize=6.2)
    axb.set(xlim=(0, 80), ylim=(0, 43), xlabel="layer-33 shift (%)", ylabel="τ lost (%)")
    axb.grid(color=GRID, lw=.5); panel(axb, "b", "Drafter reads it")
    save(fig, "fig18_mech")
    return {"pearson": round(r, 3), "mean_drop": round(float(y.mean()), 2), "max_drop": round(float(y.max()), 2),
            "prefix18": P[list(L).index(18), 0], "prefix33": P[list(L).index(33), 0], "probe": M["probe"]}

def ident():
    """Figure: identical text, different adapters (probe/icml/ident). (a) Held-out accuracy of a linear probe for the
    active adapter on identical tokens, by layer. (b) Accepted drafts in the pooled DFlash drafter's first block after a
    cut, against the adapter's own continuation, reading the adapter's own, the base model's or another adapter's
    features; over all cuts and over the cuts where the adapter's next token differs from the base model's."""
    D = read(ROOT / "probe/icml/ident/ident.json"); P, R = D["probe"], D["drafter"]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(3.45, 1.72), gridspec_kw={"wspace": .55, "width_ratios": [1, 1.25]})
    ks = ["layer2", "layer18", "layer33", "final"]; acc = [100 * P[k]["test"] for k in ks]
    axa.bar(range(4), acc, color=RUST, width=.62, zorder=3)
    for i, a in enumerate(acc): axa.text(i, a + 2, f"{a:.0f}", ha="center", fontsize=5.8)
    axa.axhline(100 / 16, color=MUTED, lw=.6, ls=":")  # chance: one in 16
    axa.set(xticks=range(4), xticklabels=["2", "18", "33", "final"], ylim=(0, 108), xlabel="layer", ylabel="probe accuracy (%)")
    axa.grid(axis="y", color=GRID, lw=.5); panel(axa, "a", "Same tokens")
    cols, labs = [TEAL, GRAY, GRAY_L], ["own", "base", "other"]
    for g, sub in enumerate(("all", "differs")):
        r = R[sub]
        for j, k in enumerate(("correct", "base", "wrong")):
            axb.bar(g + (j - 1) * .26, r[k], width=.24, color=cols[j], zorder=3, label=labs[j] if g == 0 else None)
            axb.text(g + (j - 1) * .26, r[k] + .06, f"{r[k]:.2f}", ha="center", fontsize=5.0, rotation=90, va="bottom")
    a, d = R["all"], R["differs"]; share = d["n"] * (d["correct"] - d["base"]) / (a["n"] * (a["correct"] - a["base"]))
    axb.text(1, 1.75, f"{100 * d['n'] / a['n']:.0f}% of cuts,\n{100 * share:.0f}% of the gain", ha="center", fontsize=5.8, color=TEAL)
    axb.set(xticks=[0, 1], xticklabels=["all cuts", "adapter changes\nnext token"], ylim=(0, 3.6), ylabel="accepted drafts")
    axb.legend(frameon=False, fontsize=5.6, loc="upper right", handlelength=1, borderaxespad=0, ncol=1)
    axb.grid(axis="y", color=GRID, lw=.5); panel(axb, "b", "Features decide")
    save(fig, "fig21_ident")
    return {"share_of_cuts": round(d["n"] / a["n"], 4), "share_of_gain": round(share, 4)}

def trace_inputs():
    """Per-run summaries of the WildChat trace replays (probe/ld/logs/rp_<tag>.json) and the trace's own shape."""
    key = "trace/wildchat"
    if key in SNAP:
        return SNAP[key]
    logs, tdir = ROOT / "probe/ld/logs", ROOT.parent / "data/wildchat/trace"
    out = {"runs": {}, "shape": {}}
    for name in ("A", "C"):
        recs = [json.loads(l) for l in (tdir / name / "trace.jsonl").open()]
        nb = int(np.ceil(max(r["t"] for r in recs) / 120)); n = np.zeros(nb); th = np.zeros(nb); first = {}
        for r in recs:
            b = min(int(r["t"] // 120), nb - 1); n[b] += 1; th[b] += r["thinking"]; first.setdefault(r["adapter"], r["t"])
        out["shape"][name] = {"per_min": (n / 2).tolist(), "thinking": (th / np.maximum(n, 1)).round(4).tolist(),
                              "arrivals": sorted(round(t / 60, 2) for t in first.values()), "requests": len(recs)}
    for tag in TRACE_RUNS["A"] + TRACE_RUNS["C"]:
        d = json.loads((logs / f"rp_{tag}.json").read_text()); m = d["metrics"]
        ok = [r for r in d["requests"] if r["error"] is None and r["done"] is not None and r["first_token"] is not None]
        e2e = np.array([r["done"] - r["sent"] for r in ok]); ttft = np.array([r["first_token"] - r["sent"] for r in ok])
        itl = [(r["done"] - r["first_token"]) / (r["tokens"] - 1) * 1e3 for r in ok if r["tokens"] > 1]
        t = np.array([x["t"] for x in m]); g = np.array([x["generation_tokens"] for x in m])
        w = np.array([x["num_requests_waiting"] for x in m])
        acc = np.array([x.get("spec_decode_num_accepted_tokens", 0) for x in m]); dr = np.array([x.get("spec_decode_num_drafts", 0) for x in m])
        rate = np.diff(g) / np.diff(t); sat = (w[1:] > 50) & (w[:-1] > 50)
        span = max(r["sent"] for r in ok)
        row = {"requests": len(d["requests"]), "ok": len(ok), "tau": float(acc[-1] / dr[-1] + 1) if dr[-1] else None,
               "e2e_p50": float(np.median(e2e)), "e2e_mean": float(e2e.mean()), "ttft_p50": float(np.median(ttft)),
               "ttft_p99": float(np.percentile(ttft, 99)), "itl_p50": float(np.median(itl)),
               "tok_s": float(sum(r["tokens"] for r in ok) / span),
               "capacity": float(np.median(rate[sat])) if sat.sum() >= 100 else None}
        if tag in TRACE_ARMS:
            edges = np.arange(0, 144 * 60 + 1, 240); q, tau = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                k = (t >= a) & (t < b); q.append(round(float(w[k].mean()), 1) if k.any() else None)
                i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b) - 1
                tau.append(round(float((acc[i1] - acc[i0]) / (dr[i1] - dr[i0]) + 1), 4) if i1 > i0 and dr[i1] > dr[i0] else None)
            row.update(minutes=(edges[:-1] / 60 + 2).tolist(), queue=q, tau_t=tau)
        out["runs"][tag] = row
    SNAP[key] = out
    return out

def trace():
    """Figure: the WildChat trace, the queue it builds, live vs trained-once acceptance, the load sweep against an
    M/M/1 queue, and every arm's median. Returns the numbers the text quotes."""
    D = trace_inputs(); R = D["runs"]; A = D["shape"]["A"]
    s_gain = R["A_share_lora_lr3e4"]["capacity"] / R["A_fix"]["capacity"]
    fig = plt.figure(figsize=(7.2, 4.5))
    gs = fig.add_gridspec(2, 3, hspace=.78, wspace=.58, left=.07, right=.99, top=.86, bottom=.1)
    FS = 6.6  # annotation size
    # (a) the trace: arrivals, adapter first requests, share with thinking
    sub = gs[0, 0].subgridspec(2, 1, height_ratios=[3.4, 1], hspace=.1)
    ax = fig.add_subplot(sub[0]); strip = fig.add_subplot(sub[1], sharex=ax)
    x = np.arange(len(A["per_min"])) * 2 + 1
    for d in np.arange(20.57, 144, 20.57):
        for a in (ax, strip): a.axvline(d, color=GRID, lw=.8, zorder=0)
    ax.plot(x, A["per_min"], color=INK, lw=1.0)
    for m in A["arrivals"]:
        ax.plot([m, m], [0, 45], color=TEAL, lw=.9, solid_capstyle="butt")
    ax.text(143, 58, "new adapter", fontsize=FS - .4, color=TEAL, ha="right")
    ax.set(ylim=(0, 650), yticks=[200, 400, 600], xlim=(0, 144), ylabel="requests/min")
    ax.grid(color=GRID, lw=.6, axis="y"); plt.setp(ax.get_xticklabels(), visible=False)
    panel(ax, "a", "Trace A (WildChat)")
    strip.bar(x, 100 * np.array(A["thinking"]), width=2, color=GRAY_L, lw=0)
    strip.set(ylim=(0, 30), yticks=[0, 30], xlabel="minutes", xticks=[0, 40, 80, 120])
    strip.text(2, 22, "share with thinking (%)", fontsize=FS - .6, color=MUTED, va="center")
    strip.tick_params(axis="y", labelsize=FS)
    # (b) queue and (c) acceptance, one legend above both
    axq = fig.add_subplot(gs[0, 1]); axt = fig.add_subplot(gs[0, 2])
    for tag, arm in TRACE_ARMS.items():
        r = R[tag]; mm = np.array(r["minutes"])
        q = np.array([np.nan if v is None else v for v in r["queue"]]); tt = np.array([np.nan if v is None else v for v in r["tau_t"]])
        kw = dict(color=TRACE_COLOR[arm], lw=1.4, zorder={"once": 2, "shared": 4, "own": 5}[arm])
        axq.plot(mm, q, **kw); axt.plot(mm, tt, **kw)
    axq.set(xlim=(0, 144), ylim=(0, 1300), xticks=[0, 40, 80, 120], xlabel="minutes", ylabel="requests waiting")
    axt.set(xlim=(0, 144), ylim=(1.9, 2.7), xticks=[0, 40, 80, 120], yticks=[2.0, 2.2, 2.4, 2.6], xlabel="minutes",
            ylabel="tokens per step (τ)")
    panel(axq, "b", "Queue"); panel(axt, "c", "Acceptance, EAGLE-3")
    for a in (axq, axt): a.grid(color=GRID, lw=.6)
    handles = [matplotlib.lines.Line2D([], [], color=TRACE_COLOR[a], lw=1.6) for a in TRACE_COLOR]
    fig.legend(handles, [TRACE_LABEL[a] for a in TRACE_COLOR], loc="upper center", bbox_to_anchor=(.67, 1.0), ncol=3,
               frameon=False, fontsize=FS + .4, handlelength=1.8, columnspacing=1.1)
    # (d) acceptance at every load, both drafters; the latencies of EAGLE-3's runs go to panel (e)
    axd = fig.add_subplot(gs[1, 0]); axe = fig.add_subplot(gs[1, 1]); axf = fig.add_subplot(gs[1, 2])
    loads = {d: {**sw, 1.0: {arm: TRACE_SETS[d][arm][0] for arm in ("once", "shared")}} for d, sw in TRACE_LOADS.items()}
    gains = {}; ticks = []
    for j, (d, sw) in enumerate(loads.items()):
        for k, (load, runs) in enumerate(sw.items()):
            x0 = j * 3.5 + k; once, live = (R[runs[a]]["tau"] for a in ("once", "shared")); gains[f"{d} {load:g}x"] = round(100 * (live / once - 1), 1)
            axd.bar(x0 - .2, once, width=.37, color=RUST, lw=0); axd.bar(x0 + .2, live, width=.37, color=TEAL_L, lw=0)
            axd.text(x0 + .04, live + .04, f"+{100 * (live / once - 1):.0f}%", ha="center", va="bottom", fontsize=FS - .6)
            ticks.append((x0, f"{load:g}×"))
        axd.text(j * 3.5 + 1, 3.12, d, ha="center", fontsize=FS, fontweight="bold")
    axd.set(xticks=[t for t, _ in ticks], xticklabels=[l for _, l in ticks], ylim=(0, 3.4), yticks=[0, 1, 2, 3], xlabel="arrival rate (× trace A)",
            ylabel="tokens per step (τ)")
    axd.tick_params(axis="x", labelsize=FS); axd.grid(color=GRID, lw=.6, axis="y"); panel(axd, "d", "Acceptance by load")
    pts = []
    for load, runs in loads["EAGLE-3"].items():
        once, live = R[runs["once"]], R[runs["shared"]]
        pts.append((load, once["tok_s"] / R["A_fix"]["capacity"], 1 - live["e2e_mean"] / once["e2e_mean"]))
    # (e) M/M/1 against the measured reductions
    rho = np.linspace(.3, .995, 300)
    for s, lw, a in ((1.05, .9, .5), (s_gain, 1.7, 1), (1.3, .9, .5)):
        axe.plot(rho, 100 * (s - 1) / (s - rho), color=TEAL, lw=lw, alpha=a)
    for s, lab, col, r0, dy, va in ((1.3, "s = 1.30", MUTED, .5, 2.5, "bottom"), (s_gain, f"s = {s_gain:.2f}", TEAL, .62, -4, "top"),
                                    (1.05, "s = 1.05", MUTED, .68, -2.5, "top")):
        axe.text(r0, 100 * (s - 1) / (s - r0) + dy, lab, fontsize=FS - .3, color=col, ha="center", va=va,
                 fontweight="bold" if col == TEAL else "normal")
    for load, r_, red in pts:
        axe.scatter([r_], [100 * red], color=INK, s=18, zorder=3, ec="white", lw=.6)
        axe.text(r_ + (.015 if load < 1 else -.015), 100 * red + 1, f"{load:g}×", fontsize=FS - .4, ha="left" if load < 1 else "right", va="bottom")
    axe.text(.32, 95, "lines: M/M/1\ndots: measured", fontsize=FS - .4, color=MUTED, va="top")
    axe.set(xlim=(.3, 1.0), ylim=(0, 100), xticks=[.4, .6, .8, 1.0], xlabel="utilisation ρ, trained once",
            ylabel="mean latency cut (%)")
    axe.grid(color=GRID, lw=.6); panel(axe, "e", "Latency cut, EAGLE-3")
    # (f) every arm on one H100, or two: the mean over runs, a dot per run
    arms = (("trained once", "once", RUST), ("live, shared GPU", "shared", TEAL_L), ("live, second GPU", "own", TEAL))
    y = 0; yt, yl = [], []
    for d, sets in TRACE_SETS.items():
        yt.append(y); yl.append(d); y -= 1
        for lab, arm, c in arms:
            v = [R[t]["e2e_p50"] for t in sets[arm]]
            axf.barh(y, np.mean(v), color=c, height=.74, lw=0)
            axf.scatter(v, [y] * len(v), color=INK, s=5, zorder=3, ec="white", lw=.3)
            axf.text(max(v) + 1, y, f"{np.mean(v):.1f}", va="center", fontsize=FS - .6)
            yt.append(y); yl.append(lab); y -= 1
        y -= .3
    axf.set(yticks=yt, yticklabels=yl, xlim=(0, 30), ylim=(y + .6, .6), xlabel="median latency (s)")
    axf.tick_params(axis="y", labelsize=FS - .6, length=0); axf.grid(color=GRID, lw=.6, axis="x")
    for t in axf.get_yticklabels():
        if t.get_text() in ("EAGLE-3", "DFlash"): t.set_fontweight("bold"); t.set_fontsize(FS); t.set_color(INK)
    for a in (axd, axf): a.set_axisbelow(True)
    panel(axf, "f", "Median latency")
    save(fig, "fig17_trace")
    write_csv("trace_runs.csv", [{"run": k, **{c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()
                                                if not isinstance(v, list)}} for k, r in R.items()])
    return {"capacity_gain": round(s_gain, 4), "points": [(l, round(r, 3), round(x, 3)) for l, r, x in pts],
            "mm1": [(l, round((s_gain - 1) / (s_gain - r), 3)) for l, r, _ in pts], "tau_gain_pct": gains,
            "medians": {d: {arm: round(mean(R[t]["e2e_p50"] for t in runs), 2) for arm, runs in sets.items()} for d, sets in TRACE_SETS.items()}}

# ---------------------------------------------------------------- the low-rank trainer

# label, rank (0: the whole drafter), optimizer, simulated runs (arm, learning rate), trace runs
TRAINERS = (("Whole drafter", 0, "adamw", ("baseline_full", "0.0001"), None),
            ("Whole drafter, 16-bit AdamW", 0, "bf16", None, "bf16"), ("Whole drafter, AdamW on the CPU", 0, "cpu", None, "cpu"),
            ("LoRA, rank 208", 208, "adamw", ("light_lora_r208", "0.001"), None),
            ("LoRA, rank 32", 32, "adamw", ("light_lora_r32", "0.001"), "lora32"), ("LoRA, rank 16", 16, "adamw", ("light_lora_r16", "0.003"), None))

def lora():
    """Figure and table: what training a LoRA on the frozen DFlash drafter, instead of the whole drafter, does to tau (simulated
    shifting stream, depth 7, three seeds at each trainer's best learning rate, merged weights), to the trainer's GPU memory
    (one profiled trainer, depth 3), and to the KV cache and latency of the server it shares a GPU with (a step per 40 pieces)."""
    R = trace_inputs()["runs"]; rows = []
    for label, rank, opt, sim, run in TRAINERS:
        m = re.search(r"whole process ([\d.]+) GiB \| ([\d.]+) s/step, ([\d.]+) CPU-s/step", read(LD / f"mem/light_{rank}_{opt}.log"))
        x = [read(ROOT / f"probe/novel/out/dflash_shift_{sim[0]}_reach_lr{sim[1]}_s{k}.json") for k in range(3)] if sim else []
        taus = [d.get("merged_tau", d["overall_tau"]) for d in x]
        p50 = lambda pre: " / ".join(f"{R[f'{pre}_{run}{z}']['e2e_p50']:.2f}" for z in ("", "_s1")) if run else ""
        rows.append(dict(trainer=label, weights_m=x[0]["trainable_m"] if x else "", gpu_gib=float(m[1]), s_per_step=float(m[2]), cpu_s_per_step=float(m[3]),
                         tau=round(mean(taus), 3) if taus else "", taus=" ".join(f"{t:.4f}" for t in taus),
                         kv_tokens=read(LD / f"logs/sv_Lt_{run}.log") if run else "", p50_trace_a=p50("Lt"), p50_trace_c=p50("LtC")))
    write_csv("lora_trainer.csv", rows)
    bars = [r for r in rows if r["tau"]]; y = -np.arange(len(bars)); c = [GRAY if "Whole" in r["trainer"] else TEAL for r in bars]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.35), sharey=True, gridspec_kw={"wspace": .12})
    a.barh(y, [r["tau"] for r in bars], color=c, height=.64, lw=0); b.barh(y, [r["gpu_gib"] for r in bars], color=c, height=.64, lw=0)
    for yy, r in zip(y, bars):
        a.text(r["tau"] + .06, yy, f"{r['tau']:.2f}", va="center", fontsize=6.2); b.text(r["gpu_gib"] + .6, yy, f"{r['gpu_gib']:.1f}", va="center", fontsize=6.2)
    a.set(yticks=y, yticklabels=[r["trainer"] for r in bars], xlim=(0, 4.2), xticks=[0, 1, 2, 3], xlabel="tokens per step (τ)")
    b.set(xlim=(0, 35), xticks=[0, 10, 20, 30], xlabel="trainer memory (GiB)")
    for ax, l, t in ((a, "a", "Acceptance"), (b, "b", "GPU memory")):
        ax.tick_params(axis="y", length=0, labelsize=6.4); ax.tick_params(axis="x", labelsize=6.4); ax.xaxis.label.set_size(7)
        ax.set_axisbelow(True); ax.grid(color=GRID, lw=.5, axis="x"); panel(ax, l, t)
    save(fig, "fig20_lora")
    return rows

# ---------------------------------------------------------------- against Aurora's released system

AURORA_RUNS = {"prompts": {"ours frozen": "ld/Pf_ld", "ours frozen, run 2": "ld/aurl_frozen_r2", "ours live": "ld/aurl2_own40_r1", "ours live, run 2": "ld/aurl2_own40_r2",
                           "Aurora frozen": "aur/Pf_aur", "Aurora live, sync 50": "aur/Pl_aur3", "Aurora live, sync 200": "aur/Pl_aur_i200b"},
               "wildchat": {"ours frozen": "ld/Vm_fix", "ours live": "ld/base702_own40", "ours shared GPU": "ld/base702_share160",
                            "Aurora frozen": "aur/Sm_fix", "Aurora live": "aur/Sm_live", "Aurora live, run 2": "aur/Sm_live3"}}

def aurora_inputs():
    """Per-run summaries of FleetSpec on vLLM and Aurora on its SGLang build, from the same public EAGLE-3 drafter:
    Aurora's 15,000 prompts with 8 in flight, and the WildChat prompts at 70% of each engine's capacity."""
    key = "trace/aurora"
    if key in SNAP:
        return SNAP[key]
    out = {}
    for part, runs in AURORA_RUNS.items():
        out[part] = {}
        for name, path in runs.items():
            d = json.loads((ROOT / "probe" / path.replace("/", "/logs/rp_")).with_suffix(".json").read_text())
            ok = [r for r in d["requests"] if r["error"] is None and r["done"] is not None and r["first_token"] is not None]
            e2e = np.array([r["done"] - r["sent"] for r in ok]); ttft = np.array([r["first_token"] - r["sent"] for r in ok])
            row = {"requests": len(d["requests"]), "ok": len(ok)}
            if "verify" in ok[0]:  # SGLang reports verification steps per request, vLLM as a server counter
                v = [r for r in ok if r["verify"]]; row["tau"] = sum(r["tokens"] for r in v) / sum(r["verify"] for r in v)
            else:
                m = d["metrics"][-1]; row["tau"] = m["spec_decode_num_accepted_tokens"] / m["spec_decode_num_drafts"] + 1
            row.update(itl_p50=float(np.median([(r["done"] - r["first_token"]) / (r["tokens"] - 1) * 1e3 for r in ok if r["tokens"] > 1])),
                       e2e_p50=float(np.median(e2e)), e2e_p99=float(np.percentile(e2e, 99)), ttft_p99=float(np.percentile(ttft, 99)))
            if part == "prompts":  # Aurora's metric: prompt and output tokens over the request's time
                row["request_tok_s"] = float(np.mean([r["prompt_tokens"] + r["tokens"] for r in ok] / e2e))
                row["output_tok_s"] = sum(r["tokens"] for r in ok) / (max(r["done"] for r in ok) - min(r["sent"] for r in ok))
            out[part][name] = row
    SNAP[key] = out
    return out

def aurora():
    """Figure: on Aurora's own prompts, what each system's live drafter gains in tau and in speed per request,
    relative to the same public drafter kept frozen on the same engine (our arms: means of two runs)."""
    D = aurora_inputs(); P = dict(D["prompts"])
    for arm in ("ours frozen", "ours live"):
        P[arm] = {k: np.mean([P[r][k] for r in (arm, f"{arm}, run 2")]) for k in ("tau", "request_tok_s", "output_tok_s")}
    rows = [("FleetSpec", "ours live", "ours frozen", TEAL), ("Aurora,\nsync every 50", "Aurora live, sync 50", "Aurora frozen", GRAY),
            ("Aurora,\nsync every 200", "Aurora live, sync 200", "Aurora frozen", GRAY)]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.3), sharey=True, gridspec_kw={"wspace": .16})
    out = {}
    for ax, key, letter, title in zip(axes, ("tau", "request_tok_s"), "ab", ("Tokens per step", "Speed per request")):
        out[key] = []
        for y, (lab, live, once, c) in enumerate(rows):
            g = 100 * (P[live][key] / P[once][key] - 1); out[key].append(round(g, 1))
            ax.barh(-y, g, color=c, height=.62, lw=0)
            ax.text(g + (.7 if g > 0 else -.7), -y, f"{g:+.1f}%".replace("-", "−"), va="center", ha="left" if g > 0 else "right", fontsize=6.2)
        ax.axvline(0, color=INK, lw=.7); ax.set(yticks=[0, -1, -2], yticklabels=[r[0] for r in rows])
        ax.tick_params(axis="y", length=0, labelsize=6.4); ax.set_axisbelow(True); ax.grid(color=GRID, lw=.5, axis="x"); panel(ax, letter, title)
    out["output_tok_s"] = [round(100 * (P[live]["output_tok_s"] / P[once]["output_tok_s"] - 1), 1) for _, live, once, _ in rows]
    axes[0].set_xlim(0, 13); axes[1].set_xlim(-23, 24)
    fig.supxlabel("change over the frozen drafter (%)", fontsize=8, y=-.19, x=.52)
    save(fig, "fig19_aurora")
    write_csv("aurora_runs.csv", [{"workload": part, "run": k, **{c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()}}
                                  for part, runs in D.items() for k, r in runs.items()])
    return out


if __name__ == "__main__":
    method()
    meds = problem(); print("survey medians (own-task prompts)", {k: round(v, 3) for k, v in meds.items()})
    print("teacher summary", teachers())
    print("pooling", sharing())
    serving(); timeline(); depth()
    replay()
    print("long answers", long_answers())
    print("shifting work", shift())
    print("shifting work, served", shift_serving())
    prewarm_serving()
    print("live sharing", live_sharing())
    print("fleet scaling", fleet_scaling())
    print("plugin throughput gain (%)", plugin_throughput())
    print("final throughput (tokens/s)", final_throughput())
    print("plugin latency change (%)", plugin_latency())
    print("multi-LoRA serving", multilora())
    print("training curves", curves())
    print("real traffic", trace())
    print("low-rank trainer", lora())
    print("mechanism", mech())
    print("identical text", ident())
    print("against Aurora", aurora())
    if RAW:
        with gzip.open(SNAP_PATH, "wt") as file:
            json.dump(SNAP, file, separators=(",", ":"))
        print("snapshot", SNAP_PATH.stat().st_size // 1024, "KB")
