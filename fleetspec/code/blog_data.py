"""Embed the data behind the blog's animations (the cover, the real drafts and the race) into blog.html (between the blog-data script tags), then write index.html.

Uses the same measurements as figures.py, so the blog and the papers show the same numbers.
"""
import json
import re
from statistics import mean

import numpy as np

import figures as F

DRAFTERS = {"EAGLE-3": "eagle", "DFlash": "dflash"}
STAGE_REQUESTS = (505, 65, 63, 512, 506)
TOKENS = 965_000  # every run of the shifting-work stream produced at least this many at full load
POINTS = 121


PREWARM = {"eagle": "pwc", "dflash": "pwx"}
STREAM = ("esgpt", "homeomix", "homeopure", "magicoder", "medical", "remora", "thinksafe", "worker",
          "json", "chinese", "french", "pirate")  # the stream's adapters, in the order the timeline colors them


def runs(drafter, arm):
    """Three served runs. The live arms are the ones that share a trainer with the pre-warmed arms."""
    names = {"none": ["s16_none_a", "s16_none_b", "s16_none_d"], "once": [f"s16_{drafter}_once_{r}" for r in "abc"],
             "live": [f"pw_{drafter}_live_{r}" for r in "abc"],
             "both": [f"pw_{drafter}_{PREWARM[drafter]}_{r}" for r in "abc"]}[arm]
    return [F.read(F.RT / f"{n}.json") for n in names]


def timeline():
    """Every request of one served EAGLE-3 run as bars on 16 rows, one row per request in flight.
    A bar is its adapter's letter (a = STREAM[0]) and its length in tenths of a second, in base 36."""
    rel = "probe/rt/out/blog_timeline"
    if rel not in F.SNAP:
        F.SNAP[rel] = dict(starts={})
        for arm, name in (("once", "s16_eagle_once_a"), ("both", "pw_eagle_pwc_a")):
            log = sorted(json.loads((F.RT / f"{name}.json").read_text())["log"], key=lambda r: r[3])
            F.SNAP[rel]["starts"][arm] = [0] + [round(min(r[3] for r in log if r[1] == s), 1) for s in range(1, 5)]
            rows = [dict(end=0., bars=[]) for _ in range(16)]
            for _, _, adapter, start, end, _ in log:
                row = min(rows, key=lambda r: abs(start - r["end"]) if r["end"] <= start + .05 else 1e9)
                tenths = round(10 * end) - round(10 * row["end"])
                row["bars"].append(chr(97 + STREAM.index(adapter)) + np.base_repr(tenths, 36))
                row["end"] = end
            F.SNAP[rel][arm] = ["".join(r["bars"]) for r in rows]
    return dict(adapters=STREAM, **F.SNAP[rel])


def drafts():
    """Real EAGLE-3 drafts for a few answers (see blog_drafts.json)."""
    return json.loads((F.CODE / "blog_drafts.json").read_text())


def race():
    """The shifting-work stream served at 16 requests: seconds to reach each point of it, and tau around that point."""
    grid = np.linspace(0, TOKENS, POINTS)
    half = TOKENS * .02
    out, starts = {}, []
    for label, drafter in DRAFTERS.items():
        out[label] = {}
        for arm in ("none", "once", "live", "both"):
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


if __name__ == "__main__":
    data = dict(race=race(), timeline=timeline(), drafts=drafts())
    path = F.OUT / "blog.html"
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="blog-data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), path.read_text(), flags=re.S)
    assert n == 1, "blog.html needs one <script id=\"blog-data\" type=\"application/json\"> block"
    path.write_text(html)
    F.blog()
    print("embedded", len(blob) // 1024, "KB of chart data; wrote index.html")
