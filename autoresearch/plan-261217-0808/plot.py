"""Plot archive summaries only. Run after audit.py."""
from pathlib import Path
import csv
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
with (here / "trace-results.tsv").open() as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
groups = [("EAGLE-3   0.5×", "eagle3", ["A_k05"]), ("EAGLE-3   0.8×", "eagle3", ["A_k08"]),
          ("EAGLE-3   1.0×", "eagle3", ["A", "A_s1"]), ("DFlash       1.0×", "dflash", ["A", "A_s1"])]
ink, gray, teal, amber = "#132B41", "#42586B", "#007469", "#B24510"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.25), gridspec_kw={"width_ratios": [1, 1.45]})
fig.subplots_adjust(left=.19, right=.96, top=.68, bottom=.23, wspace=.19)
fig.text(.03, .91, "Better drafts can still slow the server", size=18, color=ink, weight="bold")
fig.text(.03, .837, "WildChat A  /  One serving GPU  /  Both arms start with seven weeks of prior traffic", size=11, color=gray)
for ax, metric, title, limits in zip(axes, ["tau", "e2e_p50"],
        ["Change in tokens per step", "Change in median request latency"], [(-.15, 4.3), (-28, 21)]):
    ax.set_xlim(*limits)
    ax.set_ylim(-.6, 3.6)
    ax.set_title(title, loc="left", color=ink, weight="bold", pad=10, size=11)
    ax.set_yticks([3, 2, 1, 0], [g[0] if ax == axes[0] else "" for g in groups])
    ax.tick_params(axis="both", length=0, labelcolor=gray, labelsize=10, pad=7)
    ax.set_xticks([0, 1, 2, 3, 4] if metric == "tau" else [-20, -10, 0, 10, 20])
    ax.xaxis.set_major_formatter("{x:g}%")
    ax.grid(axis="x", color="#DBE4EA", lw=.75, zorder=0)
    ax.axvline(0, color=gray, lw=.9)
    for i, (_, model, samples) in enumerate(groups):
        def avg(every):
            vals = [float(r[metric]) for r in rows if r["model"] == model and r["trace"] in samples
                    and int(r["every"]) == every]
            assert len(vals) == len(samples)
            return mean(vals)
        x = 100 * (avg(40 if model == "eagle3" else 160) / avg(0) - 1)
        color = teal if metric == "tau" or x < 0 else amber
        ax.barh(3-i, x, height=.43, color=color, zorder=2)
        ax.text(x + (.08 if metric == "tau" else (1 if x > 0 else -1)), 3-i, f"{x:+.1f}%",
                va="center", ha="left" if x > 0 else "right", color=color, size=10, weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.text(.03,.075, "Live vs frozen after history. Lower latency is better. Full load averages two overlapping samples.", color=gray, size=9)
fig.text(.03,.03, "Lighter loads have one sample each. EAGLE-3 also updates its vocabulary. Exploratory archived runs.", color=gray, size=9)
fig.savefig(here / "prior-traffic.png", dpi=170)
