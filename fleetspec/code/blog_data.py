"""Embed the data behind the blog's charts into blog.html (between the blog-data script tags), then write index.html.

Uses the same measurements as figures.py, so the blog and the papers show the same numbers.
"""
import csv
import json
import re
from statistics import mean

import numpy as np

import figures as F

DRAFTERS = {"EAGLE-3": "eagle", "DFlash": "dflash"}
STAGE_REQUESTS = (505, 65, 63, 512, 506)
ALTERNATIVES = ("once_s0", "late_s0", "live_s0", "all_s0")
TEACHERS = {"thinking": "Thinking (math)", "medical": "Medical", "Reasoning": "Reasoning", "ESGPT": "ESGPT",
            "french": "French style", "pirate": "Pirate style", "remora": "Remora (agent)", "torchlight": "Torchlight"}
TOKENS = 965_000  # every run of the shifting-work stream produced at least this many at full load
POINTS = 121


def table(name):
    with open(F.OUT / "data" / f"{name}.csv") as file:
        return list(csv.DictReader(file))


def runs(drafter, arm):
    names = ["none_a", "none_b", "none_d"] if arm == "none" else [f"{drafter}_{arm}_{r}" for r in "abc"]
    return [F.read(F.RT / f"s16_{n}.json") for n in names]


def race():
    """The shifting-work stream served at 16 requests: seconds to reach each point of it, and tau around that point."""
    grid = np.linspace(0, TOKENS, POINTS)
    half = TOKENS * .02
    out, starts = {}, []
    for label, drafter in DRAFTERS.items():
        out[label] = {}
        for arm in ("none", "once", "live"):
            seconds, drafts, accepted, data = [], 0, 0, runs(drafter, arm)
            for x in data:
                tick = np.array(x["tick"], float)
                seconds.append(np.interp(grid, tick[:, 1], tick[:, 0]))
                lo, hi = np.clip(grid - half, 0, TOKENS), np.clip(grid + half, 0, TOKENS)
                drafts = drafts + np.interp(hi, tick[:, 1], tick[:, 2]) - np.interp(lo, tick[:, 1], tick[:, 2])
                accepted = accepted + np.interp(hi, tick[:, 1], tick[:, 3]) - np.interp(lo, tick[:, 1], tick[:, 3])
                admitted = sorted(r[1] for r in x["log"])
                starts.append([np.interp(admitted[i], tick[:, 0], tick[:, 1]) for i in np.cumsum(STAGE_REQUESTS)[:-1]])
            out[label][arm] = dict(t=np.mean(seconds, axis=0).round(1).tolist(),
                                   tps=round(mean(round(x["full_tok"] / x["full_s"]) for x in data)))
            if arm != "none":
                out[label][arm]["tau"] = (1 + accepted / drafts).round(3).tolist()
    return dict(stages=[0] + (np.mean(starts, axis=0) / TOKENS).round(4).tolist(), tokens=TOKENS, drafters=out)


def latency():
    rows, out = table("serving_latency"), {}
    for d in DRAFTERS:
        get = lambda arm, load: mean(float(r["mean_s"]) for r in rows if (r["drafter"], r["arm"], r["offered_tokens_per_s"])
                                     == (d, arm, load))
        out[d] = [dict(load=int(load), once=round(get("trained once", load), 3),
                       live=round(get("live, trainer on its own GPU", load), 3)) for load in ("2000", "3500", "5000")]
    return out


def long_answers():
    exact, arm = F.long_summary()["new"], {label: key for key, label in F.LONG_ARMS.items()}
    return {k: round(exact[arm[label]]["all"], 4)
            for k, label in (("public", "Frozen public"), ("short", "Trained once on short answers"),
                             ("live", "Live, from short-trained"), ("long", "Trained once on long answers"))}


def survey():
    """Change in tau (%) that each of the 51 adapters causes, by drafter."""
    out = []
    for r in F.read(F.ROOT / "results/phase0/summary.json")["adapter_table_T0"]:
        name = r["adapter"]
        kind = "style" if name.startswith("style_") else "chat" if "shared_general" in r["prompt_set"] else "own"
        out.append(dict(name=name.replace("style_", "").split("/")[-1], kind=kind,
                        **{k: round(100 * r[k], 1) for k in ("eagle3", "dflash", "base8b")}))
    return out


def sharing():
    """tau per adapter as [public drafter, its own specialist, the one shared drafter]."""
    rows = sorted(table("adapters"), key=lambda r: -float(r["shared"]))
    return [[F.NAMES[r["adapter"]]] + [round(float(r[k]), 3) for k in ("frozen", "specialist", "shared")] for r in rows]


def teachers():
    """tau per adapter as [public drafter, taught by the base model, taught by the adapted model], adapter on and off."""
    rows = [r for r in F.read(F.ROOT / "results/phase1/headroom.json")["rows"] if r["temp"] == 0]
    rows.sort(key=lambda r: r["control"] / r["oracle"])
    name = lambda r: next(v for k, v in TEACHERS.items() if k in r["adapter"])
    return {mode: [[name(r)] + [round(r[k + end], 3) for k in ("vanilla", "control", "oracle")] for r in rows]
            for mode, end in (("on", ""), ("off", "_base"))}


def alternatives():
    """Gain in tau (%) over the public drafter on the shifting-work stream."""
    tau = {(r["drafter"], r["arm"]): float(r["tau_all"]) for r in table("shifting_work")}
    return {d: [round(100 * (tau[d, F.SHIFT_ARMS[arm]] / tau[d, "Frozen public"] - 1), 1) for arm in ALTERNATIVES]
            for d in DRAFTERS}


if __name__ == "__main__":
    data = dict(race=race(), latency=latency(), long=long_answers(), survey=survey(), sharing=sharing(),
                teachers=teachers(), alternatives=alternatives())
    path = F.OUT / "blog.html"
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="blog-data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), path.read_text(), flags=re.S)
    assert n == 1, "blog.html needs one <script id=\"blog-data\" type=\"application/json\"> block"
    path.write_text(html)
    F.blog()
    print("embedded", len(blob) // 1024, "KB of chart data; wrote index.html")
