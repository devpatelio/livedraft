"""Embed the data behind the interactive blog charts into blog.html (between the blog-data script tags).

Uses the same snapshot as figures.py, so the blog and the papers are drawn from identical numbers.
"""
import json
import re
from statistics import mean

import numpy as np

import figures as F

LABEL = {"thinking": "Thinking (math)", "medical": "Medical", "Reasoning": "Reasoning-Gen", "ESGPT": "ESGPT",
         "french": "French style", "pirate": "Pirate style", "remora": "Remora (agent)", "torchlight": "Torchlight"}


def survey():
    s = F.read(F.ROOT / "results/phase0/summary.json")
    out = []
    for r in s["adapter_table_T0"]:
        name = r["adapter"]
        kind = "style" if name.startswith("style_") else ("own" if "shared_general" not in r["prompt_set"] else "chat")
        out.append(dict(name=name.replace("style_", "").split("/")[-1], kind=kind,
                        cov=round(s["coverage"].get(name, float("nan")), 4),
                        **{k: round(100 * r[k], 2) for k in ("eagle3", "dflash", "qwen06b", "base8b")}))
    return dict(rows=out, base_cov=round(F.base_coverage(), 4))


def teachers():
    rows = [r for r in F.read(F.ROOT / "results/phase1/headroom.json")["rows"] if r["temp"] == 0]
    return [dict(name=next(v for k, v in LABEL.items() if k in r["adapter"]),
                 **{k: round(r[k], 3) for k in ("vanilla", "control", "oracle", "vanilla_base", "control_base",
                                                "oracle_base")}) for r in rows]


def pooling():
    shared, frozen = F.read(F.POOL / "shared_b40_s0.json"), F.read(F.POOL / "frozen_b40_s0.json")
    rng = np.random.default_rng(17)
    rows, samples = [], []
    for adapter, pairs in shared.items():
        s = np.array(pairs)
        p = np.array(F.read(F.POOL / f"spec_{adapter}_b40_s0.json")[adapter])
        idx = rng.integers(len(s), size=(5000, len(s)))
        boot = p[idx, 1].sum(axis=1) / s[idx, 1].sum(axis=1)
        samples.append(boot)
        rows.append(dict(name=F.NAMES[adapter], prompts=len(s), shared=round(F.tau(s), 3),
                         specialist=round(F.tau(p), 3), frozen=round(F.tau(np.array(frozen[adapter])), 3),
                         lo=round(float(np.quantile(boot, .025)), 4), hi=round(float(np.quantile(boot, .975)), 4)))
    agg = np.exp(np.log(samples).mean(axis=0))
    return dict(rows=rows, ci=[round(float(q), 4) for q in np.quantile(agg, [.025, .975])])


def serving():
    out = {}
    for c in (64, 16):
        for h in (0, 1):
            for drafter in ("EAGLE-3", "DFlash"):
                for arm, names in F.tags(c, h, drafter).items():
                    out[f"{c}|{'AB'[h]}|{drafter}|{arm}"] = dict(
                        tps=round(mean(F.tps(n) for n in names)),
                        tau=round(mean(F.read(F.RT / f"{n}.json")["tau"] for n in names), 3))
            if c == 64:
                out[f"64|{'AB'[h]}|plain"] = dict(tps=round(F.tps(f"none_h{h}")), tau=1.0)
    return out


def timeline():
    out = {}
    for h in (0, 1):
        names = F.tags(16, h, "EAGLE-3")
        end = min(F.read(F.RT / f"{n}.json")["full_s"] for arm in F.ARMS for n in names[arm])
        grid = np.arange(12, end - 8, 4.0)
        curves = {arm: np.mean([np.interp(grid, *F.window(F.read(F.RT / f"{n}.json"))) for n in names[arm]],
                               axis=0).round(3).tolist() for arm in F.ARMS}
        live = F.read(F.RT / f"{names['live'][0]}.json")
        new = set(live["new"])
        starts = np.array([r[1] for r in live["log"]])
        isnew = np.array([r[0] in new for r in live["log"]])
        edges = np.arange(0, end + 10, 10)
        share = [round(float(isnew[(starts >= lo) & (starts < lo + 10)].mean()), 3) for lo in edges[:-1]]
        out["AB"[h]] = dict(t=grid.round(1).tolist(), **curves, swaps=[round(s[0], 1) for s in live["swaps"]],
                            share_t=(edges[:-1] + 5).tolist(), share=share, new=sorted(new))
    return out


def depth():
    out = {}
    for c in (64, 16):
        s = "" if c == 64 else "_c16"
        for h in (0, 1):
            dk = [3, 5, 7, 15] if c == 64 else [5, 7, 15]
            out[f"{c}|{'AB'[h]}"] = dict(
                dflash=[dict(k=k, tau=round(F.read(F.RT / f"dflash_h{h}_k{k}{s}.json")["tau"], 3),
                             tps=round(F.tps(f"dflash_h{h}_k{k}{s}"))) for k in dk],
                eagle=[dict(k=k, tau=round(F.read(F.RT / f"frozen_h{h}_k{k}{s}.json")["tau"], 3),
                            tps=round(F.tps(f"frozen_h{h}_k{k}{s}"))) for k in (3, 5)],
                plain=round(F.tps(f"none_h{h}")) if c == 64 else None)
    return out


def stress():
    text = F.read(F.ROOT / "probe/stress/summary.txt")
    out = []
    for m in re.finditer(r"=+ (\w+) =+\n(.*?)(?=\n\n|\Z)", text, re.S):
        vals = {}
        for line in m.group(2).splitlines():
            parts = line.split()
            if parts and parts[0] in ("static", "naive_stream", "plain_bal"):
                worst = re.search(r"min vs static: ([-+\d.]+)%", line)
                vals[parts[0]] = (float(parts[3]), float(worst.group(1)) if worst else None)
        st = vals["static"][0]
        out.append(dict(name=F.SCEN[m.group(1)].replace("\n", " "),
                        stream=[round(100 * (vals["naive_stream"][0] / st - 1), 2), vals["naive_stream"][1]],
                        equal=[round(100 * (vals["plain_bal"][0] / st - 1), 2), vals["plain_bal"][1]]))
    return out


def long_answers():
    s = F.long_summary()["new"]
    return {arm: dict(all=round(v["all"], 4), bins=[round(v[f"{lo}"], 4) for lo, _ in F.LONG_BINS])
            for arm, v in s.items()}


if __name__ == "__main__":
    data = dict(survey=survey(), teachers=teachers(), pooling=pooling(), serving=serving(), timeline=timeline(),
                depth=depth(), stress=stress(), long=long_answers())
    path = F.OUT / "blog.html"
    html = path.read_text()
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="blog-data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
    assert n == 1, "blog.html needs one <script id=\"blog-data\" type=\"application/json\"> block"
    path.write_text(html)
    F.blog()
    print("embedded", len(blob) // 1024, "KB of chart data; wrote index.html")
