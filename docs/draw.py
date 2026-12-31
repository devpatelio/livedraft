"""Draws the README's figures: python docs/draw.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

HERE = Path(__file__).parent
plt.rcParams.update({"font.family": ["Lato", "DejaVu Sans"], "svg.fonttype": "path"})
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", line="#d1d9e0", card="#f6f8fa", box="#ffffff", blue="#257de0", green="#008a68", gray="#818b98", bg="#ffffff"),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", line="#3d444d", card="#151b23", box="#0d1117", blue="#338ced", green="#00a888", gray="#656c76", bg="#0d1117"),
}


def save(fig, name):
    fig.savefig(HERE / f"{name}.svg", transparent=True, bbox_inches="tight", pad_inches=.06, metadata={"Date": None})
    plt.close(fig)


def how_it_works(c, theme):
    fig, ax = plt.subplots(figsize=(12, 4.9))
    ax.set(xlim=(0, 124), ylim=(0, 51))
    ax.axis("off")

    def card(x, y, w, h, fill, edge, lw=1.2, z=1, r=1.4):
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fill, ec=edge, lw=lw, zorder=z))

    def group(x, w, title, sub, edge):
        card(x, 2, w, 45, c["card"], edge, 1.6)
        ax.text(x + 3, 42.3, title, size=15, weight="bold", color=c["ink"], va="center")
        ax.text(x + 3, 38.6, sub, size=10.5, color=c["muted"], va="center")

    def box(x, y, w, title, sub, edge):
        card(x, y, w, 10, c["box"], edge, 1.4, 4, 1)
        ax.text(x + w / 2, y + 6.4, title, size=12.5, weight="bold", color=c["ink"], ha="center", va="center", zorder=5)
        ax.text(x + w / 2, y + 3, sub, size=10, color=c["muted"], ha="center", va="center", zorder=5)

    def arrow(a, b, color, lw=2.2):
        ax.annotate("", xy=b, xytext=a, zorder=6, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=16, shrinkA=0, shrinkB=0))

    def step(n, x, y, text, sub):
        ax.add_patch(Circle((x - 4.6, y + 3.4), 1.55, fc=c["ink"], ec="none", zorder=7))
        ax.text(x - 4.6, y + 3.3, str(n), size=10.5, weight="bold", color=c["bg"], ha="center", va="center", zorder=8)
        ax.text(x - 2.3, y + 3.4, text, size=12, weight="bold", color=c["ink"], va="center", zorder=7)
        ax.text(x, y - 2.9, sub, size=9.6, color=c["muted"], ha="center", va="center", zorder=7, linespacing=1.25)

    for d in (2.2, 1.1):     # more servers behind the first
        card(2 + d, 2 + d, 34, 45, c["card"], c["blue"], 1, 0)
    group(2, 34, "vLLM server", "one or more, one GPU each", c["blue"])
    group(52, 26, "Shared memory", "/dev/shm", c["gray"])
    group(92, 30, "Trainer", "livedraft train", c["green"])
    box(5, 24.5, 28, "Target model", "with its LoRA adapters", c["blue"])
    box(5, 5, 28, "Drafter", "guesses the next tokens", c["blue"])
    box(54.5, 24.5, 21, "Capture ring", "recent traffic", c["gray"])
    box(54.5, 5, 21, "Drafter weights", "two newest versions", c["gray"])
    box(95, 24.5, 24, "Training batch", "16 new pieces + 16 old", c["green"])
    box(95, 5, 24, "Training step", "improves the drafter", c["green"])

    arrow((13, 15), (13, 24.5), c["blue"])
    ax.text(12, 19.7, "drafts", size=10, color=c["muted"], ha="right", va="center")
    arrow((24, 24.5), (24, 15), c["blue"])
    ax.text(25, 19.7, "hidden\nstates", size=10, color=c["muted"], ha="left", va="center", linespacing=1.1)
    arrow((107, 24.5), (107, 15), c["green"])
    arrow((33, 29.5), (54.5, 29.5), c["blue"])
    arrow((75.5, 29.5), (95, 29.5), c["green"])
    arrow((95, 10), (75.5, 10), c["green"])
    arrow((54.5, 10), (33, 10), c["blue"])
    step(1, 45.4, 29.5, "Capture", "hidden states\nand tokens")
    step(2, 85.2, 29.5, "Train", "as traffic\narrives")
    step(3, 85.2, 10, "Publish", "every\n8 steps")
    step(4, 45.4, 10, "Swap", "between two\ndecode steps")
    save(fig, f"how-it-works-{theme}")


# Seconds per request, from arrival to last token, averaged over two runs. Qwen3-8B, EAGLE-3 drafting 3 tokens, one H100.
LOADS = ["2,000 tokens/s", "3,500 tokens/s", "5,000 tokens/s"]
ONCE, LIVE = [3.89, 6.36, 21.61], [3.50, 4.94, 14.34]


def results(c, theme):
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    ax.set_facecolor("none")
    w = .34
    for i, (once, live) in enumerate(zip(ONCE, LIVE)):
        for x, v, color in ((i - w / 2 - .012, once, c["gray"]), (i + w / 2 + .012, live, c["blue"])):
            ax.bar(x, v, w, color=color, zorder=2)
            ax.text(x, v + .35, f"{v:.1f} s", ha="center", va="bottom", size=10.5, color=c["muted"])
        ax.text(i, -3.9, f"{100 * (1 - live / once):.0f}% less time", ha="center", size=11.5, weight="bold", color=c["ink"])
    ax.set_xticks(range(len(LOADS)), LOADS)
    ax.set(ylim=(0, 24), yticks=[0, 10, 20], xlim=(-.6, 2.6))
    ax.tick_params(length=0, labelsize=10.5, colors=c["muted"])
    for t in ax.get_xticklabels():
        t.set_color(c["ink"])
    ax.yaxis.grid(color=c["line"], lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color=c["gray"], lw=1, zorder=3)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c["gray"]), plt.Rectangle((0, 0), 1, 1, color=c["blue"])], ["Drafter trained once", "The same drafter with livedraft"],
              loc="lower left", bbox_to_anchor=(-.012, .99), ncol=2, columnspacing=1.6, frameon=False, fontsize=10.5, labelcolor=c["ink"], handlelength=1, handleheight=1)
    ax.set_title("Average time per request, by load", loc="left", size=12.5, weight="bold", color=c["ink"], pad=30)
    save(fig, f"results-{theme}")


if __name__ == "__main__":
    for theme, c in THEMES.items():
        how_it_works(c, theme)
        results(c, theme)
