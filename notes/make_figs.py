"""Figures for the FleetSpec notes page. Sources: fleetspec/data/*.csv, research/icml/RESULTS.md, fleetspec_main.tex."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

D = sys.argv[1]  # fleetspec/data
OUT = sys.argv[2]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 10.2,
    "axes.titlesize": 11.2, "axes.titleweight": "bold", "axes.labelsize": 10.2, "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9, "grid.color": "#e2e2e2", "grid.linewidth": 0.8, "xtick.color": "#333333",
    "ytick.color": "#333333", "legend.frameon": True, "legend.facecolor": "white", "legend.edgecolor": "#dddddd",
    "legend.fontsize": 8.6, "figure.facecolor": "white", "axes.facecolor": "white",
})
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1a73e8", "#f27427", "#00a878", "#d93025", "#777777", "#7b52ab"


def fig2():
    f, ax = plt.subplots(1, 2, figsize=(11.2, 4.35))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.set_axisbelow(True)
    return f, ax


def save(f, name):
    f.tight_layout(w_pad=2.5)
    f.savefig(f"{OUT}/{name}.png", dpi=180, bbox_inches="tight"); plt.close(f)


def bars(a, xs, means, color, width, label, dots=None, fmt="{:.2f}", lab=True, dy=0.0):
    a.bar(xs, means, width, color=color, label=label, alpha=0.9, zorder=2)
    if dots is not None:
        for x, ds in zip(xs, dots):
            a.scatter([x] * len(ds), ds, s=16, color="#222", zorder=3, edgecolor="white", linewidth=0.6)
    if lab:
        for x, m, ds in zip(xs, means, dots if dots is not None else [[mm] for mm in means]):
            if not np.isfinite(m): continue
            top = max([m] + list(ds)) if m >= 0 else min([m] + list(ds))
            a.text(x, top + (dy if m >= 0 else -dy), fmt.format(m), ha="center", va="bottom" if m >= 0 else "top", fontsize=8)


# 1. Pooled vs specialists (adapters.csv)
d = pd.read_csv(f"{D}/adapters.csv")
d["ratio"] = d.shared / d.specialist
d = d.sort_values("ratio")
f, ax = fig2()
x = np.arange(len(d))
a = ax[0]
a.scatter(x, d.frozen, color=GRAY, s=30, label="Public EAGLE-3 (frozen)", zorder=3, edgecolor="white")
a.scatter(x, d.specialist, facecolor="none", edgecolor=ORANGE, s=70, linewidth=1.6, label="Specialist per adapter", zorder=3)
a.scatter(x, d.shared, color=BLUE, s=26, label="One pooled drafter", zorder=4, edgecolor="white")
a.set_xticks(x); a.set_xticklabels(d.adapter, rotation=60, ha="right", fontsize=8)
a.set_ylabel("held-out greedy τ"); a.set_title("(a) τ per adapter, EAGLE-3, Qwen3-8B"); a.grid(axis="y"); a.set_ylim(1.9, 5.3); a.legend(loc="upper right")
a = ax[1]
cols = [GREEN if r >= 1 else ORANGE for r in d.ratio]
a.bar(x, (d.ratio - 1) * 100, color=cols, zorder=2)
gm = np.exp(np.log(d.ratio).mean())
a.axhline((gm - 1) * 100, color=BLUE, ls="--", lw=1.2, label=f"geo. mean {gm:.4f}× (95% CI 0.9964–1.0033)")
a.axhline(0, color="#999", lw=0.8)
a.set_xticks(x); a.set_xticklabels(d.adapter, rotation=60, ha="right", fontsize=8)
a.set_ylabel("pooled / specialist − 1 (%)"); a.set_title("(b) Pooled vs specialist, per adapter"); a.grid(axis="y")
a.legend(loc="upper left"); a.set_ylim(-4, 5)
save(f, "pooling")

# 2. Mechanism: probe + identical prefixes (E18), feature swap (E19/E20/E23)
f, ax = fig2()
a = ax[0]
layers = ["layer 2", "layer 18", "layer 33", "final"]
own = [0.60, 0.79, 0.86, 0.94]; ident = [0.695, 0.798, 0.855, 0.950]
xx = np.arange(4)
a.plot(xx, own, "-o", color=ORANGE, label="each adapter's own texts", markeredgecolor="white", ms=8)
a.plot(xx, ident, "-o", color=BLUE, label="identical tokens for all 16 adapters", markeredgecolor="white", ms=8)
a.axhline(1 / 16, color=GRAY, ls=":", lw=1); a.text(3, 0.085, "chance 0.062", ha="right", fontsize=8, color=GRAY)
for i in range(4):
    a.text(i, ident[i] + 0.035, f"{ident[i]:.2f}", ha="center", fontsize=8, color=BLUE)
    a.text(i, own[i] - 0.075, f"{own[i]:.2f}", ha="center", fontsize=8, color=ORANGE)
a.set_xticks(xx); a.set_xticklabels(layers); a.set_ylim(0, 1.08); a.set_ylabel("held-out probe accuracy")
a.set_title("(a) Linear probe names the active adapter"); a.grid(axis="y"); a.set_ylim(0, 1.2); a.legend(loc="upper left")
a = ax[1]
groups = ["all cuts (n=6,288)", "adapter departs\nfrom base (n=966)"]
vals = {"own adapter's features": [2.830, 0.930], "base model's features": [2.747, 0.552], "another adapter's features": [2.691, 0.616]}
w = 0.26
for k, (lab, v) in enumerate(vals.items()):
    xs = np.arange(2) + (k - 1) * w
    a.bar(xs, v, w, color=[BLUE, GRAY, ORANGE][k], label=lab, zorder=2)
    for xi, vi in zip(xs, v):
        a.text(xi, vi + 0.04, f"{vi:.2f}", ha="center", fontsize=8)
a.set_xticks(range(2)); a.set_xticklabels(groups); a.set_ylabel("accepted drafts in first block (of 7)")
a.set_ylim(0, 3.4); a.set_title("(b) Same tokens, only features differ (pooled DFlash)"); a.grid(axis="y"); a.legend(loc="upper right")
save(f, "mechanism")

# 3. Shifting stream, per stage (shifting_work.csv)
d = pd.read_csv(f"{D}/shifting_work.csv")
st = [f"tau_stage{i}" for i in range(1, 6)]
names = ["short chat", "long math\n+ code", "(cont.)", "new style\nadapters", "chat returns"]
names = ["1 short chat", "2 long math", "3 long code", "4 new styles", "5 chat again"]
arms = [("Frozen public", GRAY, ":"), ("Trained once on short chat", ORANGE, "--"), ("Retrained at each stage end", PURPLE, "-."),
        ("Live (FleetSpec)", BLUE, "-"), ("Live + pre-warm (FleetSpec)", GREEN, "-"), ("Pretrained on all five stages in advance", "#222", (0, (1, 1)))]
f, ax = fig2()
for a, dr in zip(ax, ["DFlash", "EAGLE-3"]):
    for arm, c, ls in arms:
        r = d[(d.drafter == dr) & (d.arm == arm)].iloc[0]
        lab = arm.replace("Pretrained on all five stages in advance", "Advance-trained (reference)") + f"  [{r.tau_all:.3f}]"
        a.plot(range(5), r[st].values.astype(float), ls=ls, marker="o", color=c, label=lab, markeredgecolor="white", ms=6.5, lw=1.6)
    a.set_xticks(range(5)); a.set_xticklabels(names, fontsize=8.6); a.grid(axis="y")
    a.set_ylabel("simulated τ in stage"); a.set_title(f"({'ab'[dr != 'DFlash']}) {dr}, 1,651-request shifting stream")
    a.legend(loc="lower left", fontsize=7.6, title="arm  [τ over all requests]", title_fontsize=7.6)
ax[0].set_ylim(1.4, 4.3); ax[1].set_ylim(1.0, 3.35)
save(f, "shifting")

# 4. Shared vs per-adapter: simulation deltas (E8/E10/E11/E23 + paper) and served cost (E17)
f, ax = fig2()
a = ax[0]
studies = [("Qwen shifting,\nfull specialists\n(paper)", [-2.7, -2.6]),
           ("Qwen shifting,\nLoRA\n(E10)", [-1.09, -1.08, -1.01]),
           ("Qwen fleet,\nLoRA\n(E8)", [-0.11, -0.12, 0.00]),
           ("Gemma fleet,\nLoRA\n(E23)", [(2.834 / 2.840 - 1) * 100, (2.895 / 2.904 - 1) * 100, (2.957 / 2.965 - 1) * 100]),
           ("Llama fleet,\nLoRA\n(E11)", [0.65, 0.22, 0.55])]
xs = np.arange(len(studies))
means = [np.mean(v) for _, v in studies]
cols = [ORANGE if m > 0 else BLUE for m in means]
a.bar(xs, means, 0.6, color=cols, alpha=0.85, zorder=2)
for xi, (_, v), m in zip(xs, studies, means):
    a.scatter([xi] * len(v), v, s=16, color="#222", zorder=3, edgecolor="white", linewidth=0.6)
    a.text(xi, (max(v) + 0.15) if m > 0 else (min(v) - 0.15), f"{m:+.2f}", ha="center", va="bottom" if m > 0 else "top", fontsize=8.4)
a.axhline(0, color="#999", lw=0.8)
a.set_xticks(xs); a.set_xticklabels([s for s, _ in studies], fontsize=7.8); a.set_ylim(-3.4, 1.4)
a.set_ylabel("per-adapter − shared, Δτ (%)"); a.set_title("(a) Draft quality: per-adapter vs one shared (DFlash)"); a.grid(axis="y")
a.text(0.99, 0.04, "below 0: sharing better\ndots: seeds", transform=a.transAxes, ha="right", va="bottom", fontsize=8, color="#555")
a = ax[1]
once = {16: (2461, 2.695), 64: (4166, 2.699)}
arms = {16: {"shared": (2556, 2.834), "own": (2475, 2.851)}, 64: {"shared": (4397, 2.837), "own": (4184, 2.854)}}
w = 0.2
labs = []
for j, c in enumerate([16, 64]):
    for k, arm in enumerate(["shared", "own"]):
        tp = (arms[c][arm][0] / once[c][0] - 1) * 100; ta = (arms[c][arm][1] / once[c][1] - 1) * 100
        x0 = j + (k - 0.5) * 2 * w
        a.bar(x0 - w / 2, ta, w, color=[BLUE, ORANGE][k], alpha=0.45, zorder=2, label=None)
        a.bar(x0 + w / 2, tp, w, color=[BLUE, ORANGE][k], zorder=2)
        a.text(x0 - w / 2, ta + 0.12, f"{ta:+.1f}", ha="center", fontsize=7.6)
        a.text(x0 + w / 2, tp + 0.12, f"{tp:+.1f}", ha="center", fontsize=7.6)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=BLUE, label="one shared LoRA (merged)"), Patch(color=ORANGE, label="21 per-adapter LoRAs (batched kernels)"),
                  Patch(color="#aaa", alpha=0.45, label="light: Δτ"), Patch(color="#555", label="dark: Δ output tok/s")], loc="upper left", fontsize=7.8)
a.set_xticks([0, 1]); a.set_xticklabels(["16 in flight", "64 in flight"]); a.set_ylim(0, 8.5)
a.set_ylabel("change vs drafter trained once (%)"); a.set_title("(b) Served in vLLM (E17): τ gain vs throughput gain"); a.grid(axis="y")
save(f, "shared_vs_peradapter")

# 5. Two more targets: serving speed-ups + feature swap
f, ax = fig2()
a = ax[0]
sp = {"Llama-3.1-8B": {64: [1.87, 1.98, 2.15], 16: [2.58, 2.69, 2.95]}, "Gemma-4-12B": {64: [1.49, 1.56, 1.61], 16: [2.41, 2.57, 2.71]}}
cats = [("Llama-3.1-8B", 16), ("Llama-3.1-8B", 64), ("Gemma-4-12B", 16), ("Gemma-4-12B", 64)]
w = 0.25
for k, (lab, c) in enumerate(zip(["public, frozen", "trained once (history)", "pooled, all adapters"], [GRAY, ORANGE, BLUE])):
    xs = np.arange(4) + (k - 1) * w
    v = [sp[t][n][k] for t, n in cats]
    a.bar(xs, v, w, color=c, label=lab, zorder=2)
    for xi, vi in zip(xs, v):
        a.text(xi, vi + 0.04, f"{vi:.2f}×", ha="center", fontsize=7.2, rotation=90, va="bottom")
a.axhline(1, color="#999", lw=0.8)
a.set_xticks(range(4)); a.set_xticklabels([f"{t.split('-')[0]}\n{n} in flight" for t, n in cats])
a.set_ylim(0, 4.1); a.set_ylabel("speed-up over plain decoding"); a.set_title("(a) DFlash serving on two more targets (vLLM, H100)")
a.grid(axis="y"); a.legend(loc="upper right", fontsize=7.8)
a = ax[1]
sw = [("Qwen3-8B\nEAGLE-3", None, 8.2, 0.83), ("Qwen3-8B\nDFlash", None, 14.1, None), ("Llama-3.1-8B\nDFlash", 5.3, 13.1, 0.81), ("Gemma-4-12B\nDFlash", 6.1, 9.0, 0.65)]
xs = np.arange(4)
pub = [s[1] if s[1] is not None else np.nan for s in sw]; pooled = [s[2] for s in sw]
a.bar(xs - 0.18, pub, 0.36, color=GRAY, label="public drafter (never saw adapters)", zorder=2)
a.bar(xs + 0.18, pooled, 0.36, color=BLUE, label="pooled drafter", zorder=2)
for xi, s in zip(xs, sw):
    if s[1] is not None: a.text(xi - 0.18, s[1] + 0.3, f"{s[1]:.1f}", ha="center", fontsize=8)
    a.text(xi + 0.18, s[2] + 0.3, f"{s[2]:.1f}" + (f"\nr={s[3]:.2f}" if s[3] else ""), ha="center", fontsize=8)
a.set_xticks(xs); a.set_xticklabels([s[0] for s in sw]); a.set_ylim(0, 19)
a.set_ylabel("τ lost with base-model features (%)"); a.set_title("(b) Feature swap: drafter relies on adapted states"); a.grid(axis="y"); a.legend(loc="upper left", fontsize=7.8)
save(f, "targets")

# 6. Broad offline vs live (E24) and Q/O LoRA (E25)
f, ax = fig2()
a = ax[0]
br = {"Qwen3-8B": [[2.837, 2.910, 2.908], [2.911, 3.008, 2.960], [2.994, 3.106, 3.060], [2.991, 3.100, 3.045]],
      "Llama-3.1-8B": [[2.841, 3.002, 2.948], [2.961, 3.111, 3.031], [3.123, 3.240, 3.154], [3.118, 3.237, 3.156]],
      "Gemma-4-12B": [[2.785, 2.780, 2.790], [2.923, 2.926, 2.934], [2.974, 2.974, 2.974], [2.976, 2.978, 2.984]]}
w = 0.27
for k, (lab, c) in enumerate(zip(["live, from history", "broad offline (knows whole fleet)", "live, from broad offline"], [BLUE, "#222", GREEN])):
    xs = np.arange(3) + (k - 1) * w
    ds = [[(br[t][k + 1][s] / br[t][0][s] - 1) * 100 for s in range(3)] for t in br]
    bars(a, xs, [np.mean(x) for x in ds], c, w, lab, ds, fmt="{:+.1f}", dy=0.12)
a.set_xticks(range(3)); a.set_xticklabels(list(br)); a.set_ylim(0, 12.5)
a.set_ylabel("Δτ vs trained once on history (%)"); a.set_title("(a) Changing fleet, held-out requests (E24)"); a.grid(axis="y"); a.legend(loc="upper left", fontsize=7.8)
a = ax[1]
qo = {"Qwen fleet": [75, 58, 90], "Llama fleet": [69, 62, 95], "Qwen shifting": [83, 86, 94]}
w = 0.27
for k, (lab, c) in enumerate(zip(["q,o (lr 1e-3)", "q,o (lr 3e-3)", "q,o + MLP (lr 1e-3)"], [ORANGE, "#f6a56f", GREEN])):
    xs = np.arange(3) + (k - 1) * w
    v = [qo[s][k] for s in qo]
    a.bar(xs, v, w, color=c, label=lab, zorder=2)
    for xi, vi in zip(xs, v): a.text(xi, vi + 1.2, f"{vi}%", ha="center", fontsize=8)
a.axhline(100, color="#999", ls="--", lw=1); a.text(2.45, 101.5, "all linear maps", ha="right", fontsize=8, color="#555")
a.set_xticks(range(3)); a.set_xticklabels(list(qo)); a.set_ylim(0, 118)
a.set_ylabel("share of all-linear live gain kept (%)"); a.set_title("(b) Cache-valid LoRA maps (E25)"); a.grid(axis="y"); a.legend(loc="lower right", fontsize=7.8)
save(f, "broad_qo")

# 7. Freshness: bursts / fewer batches (E12) and steady fleet (E15)
f, ax = fig2()
a = ax[0]
ev = {"Qwen": [2.52, 4.56, 2.17], "Llama": [4.59, 3.76, 2.85]}
var = {"burst / 240": {"Qwen": [2.11, 4.25, 1.87], "Llama": [3.86, 3.16, 2.54]},
       "burst / 600": {"Qwen": [1.84, 3.69, 1.34], "Llama": [2.24, 2.15, 2.14]},
       "burst / 1,200": {"Qwen": [1.31, 3.00, 1.03], "Llama": [1.59, 1.21, 1.73]},
       "half the\nbatches": {"Qwen": [2.00, 3.56, 1.85], "Llama": [3.50, 2.79, 2.05]},
       "a quarter": {"Qwen": [1.24, 2.22, 1.29], "Llama": [2.23, 1.82, 1.42]}}
xs = np.arange(len(var)); w = 0.36
for k, (t, c) in enumerate(zip(["Qwen", "Llama"], [BLUE, ORANGE])):
    ds = [[v[t][s] / ev[t][s] * 100 for s in range(3)] for v in var.values()]
    bars(a, xs + (k - 0.5) * w, [np.mean(x) for x in ds], c, w, f"{t}3-8B" if t == "Qwen" else "Llama-3.1-8B", ds, fmt="{:.0f}%", dy=1.5)
a.axhline(100, color="#999", ls="--", lw=1)
a.set_xticks(xs); a.set_xticklabels(list(var), fontsize=8.4); a.set_ylim(0, 118)
a.set_ylabel("share of every-batch live gain kept (%)"); a.set_title("(a) Same updates, later or fewer (E12)"); a.grid(axis="y"); a.legend(loc="upper right", fontsize=7.8)
a = ax[1]
shares = [0, 5, 15, 30, 60]
ql = [[1.27, 0.65, 1.29], [0.91, 0.49, 0.82], [1.30, 0.69, 0.69], [1.74, 1.43, 1.18], [3.36, 2.85, 2.16]]
ll = [[1.70, 2.98, 3.06], [0.73, 1.73, 1.91], [1.20, 1.46, 1.88], [1.78, 1.37, 1.90], [2.82, 1.51, 2.58]]
for vals, c, lab, off in [(ql, BLUE, "Qwen3-8B", -0.6), (ll, ORANGE, "Llama-3.1-8B", 0.6)]:
    m = [np.mean(v) for v in vals]
    a.plot(np.array(shares) + off, m, "-o", color=c, label=f"{lab}, live (mean of 3 seeds)", markeredgecolor="white", ms=7)
    for s, v in zip(shares, vals): a.scatter([s + off] * 3, v, s=12, color=c, alpha=0.5, zorder=3)
a.set_xticks(shares); a.set_xlabel("share of requests from adapters absent from history (%)")
a.set_ylabel("Δτ vs trained once (%)"); a.set_title("(b) Fleet that keeps its incumbents (E15)"); a.grid(axis="y"); a.legend(loc="upper left", fontsize=7.8)
a.set_ylim(0, 3.8)
save(f, "freshness")

# 8. WildChat trace latency + M/M/1
f, ax = fig2()
a = ax[0]
tr = {"EAGLE-3": {"trained once": [24.5, 24.0], "live, serving GPU": [7.4, 7.2], "live, second GPU": [4.7, 4.8]},
      "DFlash": {"trained once": [6.1, 7.3, 7.2, 7.0], "live, serving GPU": [4.7, 4.6], "live, second GPU": [4.1, 4.1]}}
w = 0.26
for k, (arm, c) in enumerate(zip(["trained once", "live, serving GPU", "live, second GPU"], [ORANGE, BLUE, GREEN])):
    xs = np.arange(2) + (k - 1) * w
    ds = [tr[dr][arm] for dr in tr]
    bars(a, xs, [np.mean(x) for x in ds], c, w, arm, ds, fmt="{:.1f} s", dy=0.5)
a.set_xticks(range(2)); a.set_xticklabels(list(tr)); a.set_ylim(0, 28)
a.set_ylabel("median end-to-end latency (s)"); a.set_title("(a) WildChat trace A, 52,878 requests, one H100"); a.grid(axis="y"); a.legend(loc="upper right", fontsize=7.8)
a.text(0, 26.2, "−70%", ha="center", color=BLUE, fontsize=9, fontweight="bold"); a.text(1, 9.5, "−33%", ha="center", color=BLUE, fontsize=9, fontweight="bold")
a = ax[1]
rho = np.linspace(0.3, 0.99, 200)
for s, ls, lw in [(1.15, "-", 1.8), (1.05, ":", 1), (1.30, ":", 1)]:
    a.plot(rho, (s - 1) / (s - rho) * 100, ls=ls, color=PURPLE, lw=lw, label=f"M/M/1, s = {s:.2f}" if s == 1.15 else None)
a.text(0.968, 33, "s=1.05", fontsize=7.6, color=PURPLE, ha="left"); a.text(0.6, (0.3 / 0.7) * 100 + 3, "s=1.30", fontsize=7.6, color=PURPLE)
meas = [(0.47, 10, 22), (0.76, 26, 39), (0.95, 76, 75)]
a.scatter([m[0] for m in meas], [m[1] for m in meas], color=BLUE, s=50, zorder=4, edgecolor="white", label="measured, EAGLE-3 live on serving GPU")
for r, m, p in meas: a.text(r - 0.02 if r > 0.9 else r - 0.015, m + (1 if r > 0.9 else 3.5), f"{m}% (pred. {p}%)", fontsize=8, ha="right" if r > 0.9 else "left")
a.set_xlabel("utilisation ρ of trained-once server"); a.set_ylabel("reduction in mean latency (%)"); a.set_ylim(0, 100)
a.set_title("(b) Small capacity gain, large latency cut"); a.grid(); a.legend(loc="upper left", fontsize=7.8)
save(f, "trace")

# 9. LoRA trainer (lora_trainer.csv)
d = pd.read_csv(f"{D}/lora_trainer.csv")
f, ax = fig2()
a = ax[0]
rows = [("LoRA, rank 16", "r16"), ("LoRA, rank 32", "r32"), ("LoRA, rank 208", "r208"), ("Whole drafter", "whole\n(1.05B)")]
for i, (n, lab) in enumerate(rows):
    r = d[d.trainer == n].iloc[0]; ts = [float(t) for t in r.taus.split()]
    a.bar(i, r.tau, 0.55, color=BLUE if "32" in n else ("#222" if "Whole" in n else "#8ab4f8"), zorder=2)
    a.scatter([i] * 3, ts, s=16, color="#222", edgecolor="white", zorder=3)
    a.text(i, max(ts) + 0.005, f"{r.tau:.3f}", ha="center", fontsize=8.4)
a.axhline(3.061, color=ORANGE, ls="--", lw=1.2); a.text(-0.3, 3.0625, "trained once 3.061", color=ORANGE, fontsize=8, va="bottom")
a.set_xticks(range(4)); a.set_xticklabels([l for _, l in rows]); a.set_ylim(3.05, 3.385)
a.set_ylabel("simulated τ, shifting stream (3 seeds)"); a.set_title("(a) Live DFlash trainers: τ"); a.grid(axis="y")
a = ax[1]
mem = [("Whole drafter", "whole\nAdamW"), ("Whole drafter, 16-bit AdamW", "whole\nbf16 state"), ("Whole drafter, AdamW on the CPU", "whole\nCPU state"),
       ("LoRA, rank 208", "LoRA\nr208"), ("LoRA, rank 32", "LoRA\nr32"), ("LoRA, rank 16", "LoRA\nr16")]
for i, (n, lab) in enumerate(mem):
    r = d[d.trainer == n].iloc[0]
    a.bar(i, r.gpu_gib, 0.6, color=BLUE if n == "LoRA, rank 32" else ("#222" if "Whole" in n else "#8ab4f8"), zorder=2)
    a.text(i, r.gpu_gib + 0.4, f"{r.gpu_gib:.1f}", ha="center", fontsize=8.4)
a.set_xticks(range(6)); a.set_xticklabels([l for _, l in mem], fontsize=8.2); a.set_ylim(0, 31)
a.set_ylabel("trainer GPU memory (GiB)"); a.set_title("(b) Trainer memory (comes out of KV cache)"); a.grid(axis="y")
save(f, "lora_trainer")

# 10. Multi-LoRA serving (multilora_throughput.csv, multilora_load.csv)
d = pd.read_csv(f"{D}/multilora_throughput.csv")
f, ax = fig2()
a = ax[0]
cats = [(256, "trained once"), (256, "live"), (64, "trained once"), (64, "live")]
w = 0.36
for k, (srv, c, lab) in enumerate([("vllm", GRAY, "vLLM (tuned) + same drafter/trainer"), ("ours", BLUE, "rank-aware adapter memory")]):
    xs = np.arange(4) + (k - 0.5) * w
    ds = [d[(d.largest_rank == r) & (d.server == srv) & (d.drafter == dr)].tokens_per_s.values for r, dr in cats]
    bars(a, xs, [x.mean() for x in ds], c, w, lab, ds, fmt="{:,.0f}", dy=120)
a.set_xticks(range(4)); a.set_xticklabels([f"{dr}\n{'ranks ≤256' if r == 256 else 'ranks ≤64'}" for r, dr in cats], fontsize=8.6)
a.set_ylim(0, 11000); a.set_ylabel("output tok/s, 64 in flight"); a.set_title("(a) 256 adapters on one H100, long math"); a.grid(axis="y"); a.legend(loc="upper left", fontsize=7.8)
a = ax[1]
m = pd.read_csv(f"{D}/multilora_load.csv")
for (r, srv), c, ls, lab in [((256, "vllm"), GRAY, "-", "vLLM, ranks ≤256"), ((64, "vllm"), GRAY, "--", "vLLM, ranks ≤64"), ((256, "ours"), BLUE, "-", "rank-aware, ranks ≤256")]:
    g = m[(m.largest_rank == r) & (m.server == srv)].groupby("requests_per_s").short_ttft_median_s.mean()
    a.plot(g.index, g.values, ls=ls, marker="o", color=c, label=lab, markeredgecolor="white", ms=7)
a.set_yscale("log"); a.set_xlabel("requests per second (70% short, 30% long)"); a.set_ylabel("median TTFT of short requests (s, log)")
a.set_title("(b) Random arrivals (2 seeds)"); a.grid(); a.legend(loc="upper left", fontsize=7.8)
save(f, "multilora")

# 11. Fleet cost (fleet_scaling.csv)
d = pd.read_csv(f"{D}/fleet_scaling.csv")
f, ax = fig2()
a = ax[0]
n = np.linspace(1, 7.3, 100)
a.plot(n, 100 / n, ls="--", color="#999", lw=1.2, label="break-even 1/N (trainer GPU pays for itself)")
for dr, c in [("EAGLE-3", BLUE), ("DFlash", ORANGE)]:
    g = d[(d.test == "servers per trainer") & (d.drafter == dr)]
    a.plot(g.servers, g.gain_per_server_pct, "-o", color=c, label=f"{dr}: throughput gain / server", markeredgecolor="white", ms=7)
    a.plot(g.servers, g.tau_gain_pct, ":", color=c, lw=1.2)
    for s, v in zip(g.servers, g.gain_per_server_pct): a.text(s + 0.12, v - 0.2, f"{v:.1f}%", fontsize=8, color=c, va="top")
a.set_xticks([1, 3, 7]); a.set_xlabel("live servers fed by one trainer GPU"); a.set_ylabel("gain per server over trained once (%)")
a.set_ylim(0, 40); a.set_title("(a) One trainer, N servers (dotted: τ gain)"); a.grid(axis="y"); a.legend(loc="upper right", fontsize=7.8)
a = ax[1]
cfg = [("7 live + trainer GPU", "7 live +\ntrainer GPU"), ("8 live, shared GPU", "8 live,\nshared GPU"), ("8 live, shared, faster trainer", "8 live, shared,\nfaster trainer"),
       ("8 live, shared, faster, fewer steps", "+ fewer\nsteps")]
w = 0.36
for k, (dr, c) in enumerate([("EAGLE-3", BLUE), ("DFlash", ORANGE)]):
    g = d[(d.test == "same eight GPUs") & (d.drafter == dr)]
    ds = [g[g.config == cf].gain_total_pct.values for cf, _ in cfg]
    bars(a, np.arange(4) + (k - 0.5) * w, [x.mean() for x in ds], c, w, dr, ds, fmt="{:+.1f}", dy=0.25)
a.axhline(0, color="#999", lw=0.8)
a.set_xticks(range(4)); a.set_xticklabels([l for _, l in cfg], fontsize=8.4); a.set_ylim(-11, 9.5)
a.set_ylabel("8-GPU throughput vs 8 trained-once servers (%)"); a.set_title("(b) Counting the trainer's GPU"); a.grid(axis="y"); a.legend(loc="lower right", fontsize=7.8)
save(f, "fleet_cost")


# 12. When to stop training: policies in simulation (E31) and freeze on the WildChat replay (E32)
import json, os
R = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../research/icml/results/live")
pol = json.load(open(f"{R}/policies.json")); tf = json.load(open(f"{R}/trace_freeze.json"))
f, ax = fig2()
a = ax[0]
P = ["freeze 10%", "freeze 1/3", "freeze 50%", "per arrival 100", "per arrival 300"]
PL = ["freeze\nafter 10%", "freeze\nafter 1/3", "freeze\nat half", "train 100 req.\nafter arrivals", "train 300 req.\nafter arrivals"]
F = [("fleet qwen", "Qwen3-8B", BLUE), ("fleet llama", "Llama-3.1-8B", ORANGE), ("fleet gemma", "Gemma-4-12B", GREEN)]
x = np.arange(len(P)); w = 0.26
for k, (key, lab, c) in enumerate(F):
    ms, ds = [], []
    for p in P:
        v = pol[key].get(p, {}).get("share all", {})
        vals = [100 * y for y in v.values()]; ds.append(vals); ms.append(np.mean(vals) if vals else np.nan)
    bars(a, x + (k - 1) * w, ms, c, w, lab, dots=ds, fmt="{:.0f}", lab=False)
tr = [np.mean(list(pol["fleet qwen"][p]["trained"].values())) * 100 for p in P]
a.scatter(x, tr, marker="_", s=420, color="#222", zorder=4, linewidth=2, label="share of steps trained (Qwen)")
a.axhline(100, color="#999", lw=0.8, ls="--")
a.set_xticks(x); a.set_xticklabels(PL, fontsize=8.4); a.set_ylim(0, 118); a.grid(axis="y")
a.set_ylabel("% of continuous live gain over trained once"); a.set_title("(a) Changing fleet: when to stop (E31)"); a.legend(loc="upper left", fontsize=8)
a = ax[1]
arms = ["trained once", "freeze ~10%", "freeze ~50%", "continuous"]; AL = ["trained\nonce", "freeze at\n11–12%", "freeze at\n55–57%", "continuous\nlive"]
x = np.arange(len(arms)); w = 0.36
for k, (dr, c) in enumerate([("EAGLE-3", BLUE), ("DFlash", ORANGE)]):
    ms = [tf[dr][n]["lat_p50"] for n in arms]
    bars(a, x + (k - 0.5) * w, ms, c, w, dr, fmt="{:.1f}", dy=0.3)
    for xi, n in zip(x, arms):
        a.text(xi + (k - 0.5) * w, 0.5, f"τ\n{tf[dr][n]['tau']:.2f}", ha="center", va="bottom", fontsize=7.4, color="white", fontweight="bold")
a.set_xticks(x); a.set_xticklabels(AL, fontsize=8.6); a.set_ylim(0, 27.5); a.grid(axis="y")
a.set_ylabel("median end-to-end latency (s)"); a.set_title("(b) WildChat trace A, trainer on serving GPU (E32)"); a.legend(loc="upper right")
save(f, "freeze")

# 13. Whole trace: per-adapter speed-ups (E26) and SLO goodput (E27)
ta = json.load(open(f"{R}/trace_adapters.json")); gp = json.load(open(f"{R}/goodput.json"))
f, ax = fig2()
a = ax[0]
groups = [("EAGLE-3", False, "EAGLE-3\npresent at start"), ("EAGLE-3", True, "EAGLE-3\narriving later"), ("DFlash", False, "DFlash\npresent at start"), ("DFlash", True, "DFlash\narriving later")]
rng = np.random.default_rng(0)
for k, (dr, late, lab) in enumerate(groups):
    v = [100 * (r["live_over_once"] - 1) for r in ta[dr].values() if r["late"] == late]
    o = [100 * (r["own_over_once"] - 1) for r in ta[dr].values() if r["late"] == late]
    c = BLUE if dr == "EAGLE-3" else ORANGE
    a.scatter(k - 0.12 + rng.uniform(-0.07, 0.07, len(v)), v, s=22, color=c, edgecolor="white", linewidth=0.5, zorder=3)
    a.scatter(k + 0.14 + rng.uniform(-0.05, 0.05, len(o)), o, s=18, facecolor="none", edgecolor=c, linewidth=1.0, zorder=3)
    a.hlines(np.median(v), k - 0.26, k + 0.02, color="#222", lw=1.6, zorder=4)
    a.text(k, 106, f"n = {len(v)}\nmedian +{np.median(v):.1f}%\n{sum(y > 0 for y in v)}/{len(v)} faster", ha="center", va="bottom", fontsize=7.6)
a.axhline(0, color="#999", lw=0.8)
a.scatter([], [], s=22, color=GRAY, label="live, trainer on the serving GPU"); a.scatter([], [], s=18, facecolor="none", edgecolor=GRAY, label="live, trainer on its own GPU")
a.set_xticks(range(4)); a.set_xticklabels([g[2] for g in groups], fontsize=8.4); a.set_ylim(-3, 128); a.grid(axis="y")
a.set_ylabel("decoding speed vs trained once (%)"); a.set_title("(a) Every adapter, whole 2.4 h trace (E26)"); a.legend(loc="center right", fontsize=8)
a = ax[1]
setups = ["1 GPU, trained once", "1 GPU, live on it", "2 GPUs, two trained-once servers", "2 GPUs, two live servers", "2 GPUs, server + trainer GPU"]
SL = ["1 GPU\nonce", "1 GPU\nlive", "2 GPUs\n2× once", "2 GPUs\n2× live", "2 GPUs\nserver +\ntrainer"]
x = np.arange(len(setups)); w = 0.36
for k, (dr, c) in enumerate([("EAGLE-3", BLUE), ("DFlash", ORANGE)]):
    bars(a, x + (k - 0.5) * w, [gp[dr][s][1][0] for s in setups], c, w, dr, fmt="{:.2f}", dy=0.05)
a.axvline(1.5, color="#ccc", lw=0.9)
a.set_xticks(x); a.set_xticklabels(SL, fontsize=8.4); a.set_ylim(0, 6.6); a.grid(axis="y")
a.set_ylabel("goodput (req/s meeting the SLO)"); a.set_title("(b) Goodput, SLO TTFT ≤ 0.5 s and TPOT ≤ 10 ms (E27)"); a.legend(loc="upper left")
save(f, "trace_extra")


# 14. Live training served on Llama-3.1-8B and Gemma-4-12B (E33)
if os.path.exists(f"{R}/xlive.json"):
    xl = json.load(open(f"{R}/xlive.json"))
    G = [(T, r) for T in ("llama", "gemma") if T in xl for r in sorted(xl[T], key=int)]
    arms = [("live", "live, step / 20 pieces", BLUE), ("live160", "live, step / 160 pieces", GREEN), ("pooled", "offline on every adapter (reference)", GRAY)]
    f, ax = fig2(); x = np.arange(len(G)); w = 0.26
    for j, (key, ylab, title) in enumerate([("tau", "Δτ vs trained once (%)", "(a) Draft quality served end to end"),
                                            ("lat_p50", "Δ median latency vs trained once (%)", "(b) Median end-to-end latency")]):
        a = ax[j]
        for k, (arm, lab, c) in enumerate(arms):
            ms, ds = [], []
            for T, r in G:
                once = xl[T][r].get("once"); rows = xl[T][r].get(arm)
                if not once or not rows: ms.append(np.nan); ds.append([]); continue
                base = np.mean([z[key] for z in once]); v = [100 * (z[key] / base - 1) for z in rows]; ms.append(np.mean(v)); ds.append(v)
            bars(a, x + (k - 1) * w, ms, c, w, lab, dots=ds, fmt="{:+.1f}", dy=0.3 if j == 0 else 1.5, lab=arm != "live160")
        a.axhline(0, color="#999", lw=0.8)
        a.set_xticks(x); a.set_xticklabels([f"{'Llama' if T == 'llama' else 'Gemma'}\n{r} req/s" for T, r in G], fontsize=8.6); a.grid(axis="y")
        a.set_ylabel(ylab); a.set_title(title)
    ax[0].set_ylim(-1.5, 21); ax[1].set_ylim(-40, 50)
    ax[0].legend(loc="upper right", fontsize=8)
    save(f, "xlive")


# 0. Method diagram
def box(a, x, y, w, h, txt, fc, ec, fs=9.4, bold=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", fc=fc, ec=ec, lw=1.3))
    a.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(a, p, q, c="#444", ls="-", rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=c, lw=1.3, ls=ls, connectionstyle=f"arc3,rad={rad}"))


f, a = plt.subplots(figsize=(11.2, 6.2)); a.set_xlim(0, 1); a.set_ylim(-0.04, 1); a.axis("off")
LB, LE = "#e8f0fe", "#1a73e8"; OB, OE = "#fef0e6", "#f27427"; GB, GE = "#e6f6f1", "#00a878"; PB, PE = "#f1ebf8", "#7b52ab"; NB, NE = "#f5f5f5", "#999999"
a.text(0.005, 0.975, "Per-adapter specialists (baseline)", fontsize=11, fontweight="bold", va="top")
a.text(0.005, 0.50, "FleetSpec: one shared drafter, trained live", fontsize=11, fontweight="bold", va="top")
cw, ch = 0.20, 0.14
xs = [0.012, 0.262, 0.512, 0.762]
y1 = 0.73
box(a, xs[0], y1, cw, ch, "mixed batch\nreq₁→a₁, req₂→a₂, req₃→a₃", NB, NE, fs=9)
box(a, xs[1], y1, cw, ch, r"target $W + B_{a_j}A_{a_j}$" + "\n(multi-LoRA kernels)", LB, LE, fs=9)
box(a, xs[2], y1, cw, ch, r"N drafters $\theta_{a_1},\dots,\theta_{a_N}$" + "\nroute each request\nto its own weights", OB, OE, fs=9)
box(a, xs[3], y1, cw, ch, "N trainers, N buffers\nrare adapter: few examples\nweights go stale", OB, OE, fs=8.8)
for k, c in [(0, "#444"), (1, LE), (2, OE)]:
    arrow(a, (xs[k] + cw + 0.004, y1 + ch / 2), (xs[k + 1] - 0.004, y1 + ch / 2), c=c)
a.text(xs[1] + cw + 0.022, y1 + ch / 2 + 0.018, r"$h$", fontsize=10, color=LE)
a.text(0.5, 0.635, r"each $\theta_a$ learns only from adapter $a$:  $\theta_a \leftarrow \theta_a - \eta\nabla\mathcal{L}(\theta_a;\,\mathcal{D}_a)$",
       ha="center", fontsize=10.2, color="#444")
y2 = 0.26
box(a, xs[0], y2, cw, ch, "mixed batch\nreq₁→a₁, req₂→a₂, req₃→a₃", NB, NE, fs=9)
box(a, xs[1], y2, cw, ch, r"target $W + B_{a_j}A_{a_j}$" + "\nits hidden states $h$\nalready encode the adapter", LB, LE, fs=8.8)
box(a, xs[2], y2, cw, ch, r"one drafter $\theta$" + "\nEAGLE-3 or DFlash\nno adapter id", GB, GE, fs=9.2)
box(a, xs[3], y2, cw, ch, "live trainer\n8 recent + 24 replayed pieces\n(adapter drawn uniformly)\nAdamW or LoRA r32 step", PB, PE, fs=8.2)
arrow(a, (xs[0] + cw + 0.004, y2 + ch / 2), (xs[1] - 0.004, y2 + ch / 2))
arrow(a, (xs[1] + cw + 0.004, y2 + ch / 2), (xs[2] - 0.004, y2 + ch / 2), c=LE)
a.text(xs[1] + cw + 0.022, y2 + ch / 2 + 0.018, r"$h$", fontsize=10, color=LE)
arrow(a, (xs[2] + cw / 2, y2 - 0.005), (xs[1] + cw / 2, y2 - 0.005), c=GE, rad=-0.35)
a.text(0.43, y2 - 0.115, "k draft tokens, verified in one target pass", ha="center", fontsize=8.6, color=GE)
arrow(a, (xs[2] + cw + 0.004, y2 + ch - 0.03), (xs[3] - 0.004, y2 + ch - 0.03), c=PE)
arrow(a, (xs[3] - 0.004, y2 + 0.03), (xs[2] + cw + 0.004, y2 + 0.03), c=PE, ls="--")
a.text(xs[3] + cw, y2 + ch + 0.035, "① finished requests: tokens + h, cut into 128-token pieces", fontsize=8, color=PE, ha="right")
a.text(xs[3] + cw, y2 - 0.075, "② publish every 16 updates; ~1 ms swap between\n    decode steps; trainer pauses when the queue is busy", fontsize=8, color=PE, ha="right", va="top")
a.text(0.5, -0.02, r"$\mathcal{L}(\theta)=-\frac{1}{Z}\sum_{t\in S}\sum_{i=1}^{k} w_i \log q_\theta(y_{t+i}\mid y_{\leq t}, h_{\leq t})$" +
       r"$\qquad$ DFlash: $k{=}7,\ w_i{=}e^{-(i-1)/4}$;  EAGLE-3: 3 TTT steps, $w_i{=}1$", ha="center", fontsize=10.2, color="#333")
f.savefig(f"{OUT}/method_diagram.png", dpi=200, bbox_inches="tight"); plt.close(f)
print("ok")
