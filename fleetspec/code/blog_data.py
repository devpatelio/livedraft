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


if __name__ == "__main__":
    data = dict(race=race(), latency=latency(), long=long_answers())
    path = F.OUT / "blog.html"
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="blog-data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), path.read_text(), flags=re.S)
    assert n == 1, "blog.html needs one <script id=\"blog-data\" type=\"application/json\"> block"
    path.write_text(html)
    F.blog()
    print("embedded", len(blob) // 1024, "KB of chart data; wrote index.html")
