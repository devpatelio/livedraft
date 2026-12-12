"""Embed the data behind the blog's charts into index.html, between the blog-data script tags.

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
TEACHERS = {"thinking": "Thinking (math)", "medical": "Medical", "Reasoning": "Reasoning", "ESGPT": "ESGPT",
            "french": "French style", "pirate": "Pirate style", "remora": "Remora (agent)", "torchlight": "Torchlight"}
TOKENS = 965_000  # every run of the shifting-work stream produced at least this many at full load
POINTS = 121


def table(name):
    with open(F.OUT / "data" / f"{name}.csv") as file:
        return list(csv.DictReader(file))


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


def stages():
    """tau in each stage of the simulated stream, then over all of it, by drafter and arm."""
    arms = dict(frozen="Frozen public", once="Trained once on short chat", late="Retrained at each stage end",
                live="Live (FleetSpec)", both="Live + pre-warm (FleetSpec)", all="Pretrained on all five stages in advance")
    rows = {(r["drafter"], r["arm"]): r for r in table("shifting_work")}
    return {d: {k: [float(rows[d, a][c]) for c in [f"tau_stage{i}" for i in range(1, 6)] + ["tau_all"]]
                for k, a in arms.items()} for d in DRAFTERS}


def newcomers():
    """tau on each new adapter as [live, live + pre-warm], simulated."""
    tau = {(r["drafter"], r["arm"], r["adapter"]): float(r["tau"]) for r in table("shifting_work_style")}
    return {d: [[a] + [tau[d, arm, a] for arm in ("Live (FleetSpec)", "Live + pre-warm (FleetSpec)")]
                for a in ("json", "pirate", "french", "chinese")] for d in DRAFTERS}


def step_time():
    """Where the time of one decoding step goes (ms), and how many tokens it yields."""
    rows = {r["config"]: r for r in table("decode_step_time")}
    return [dict(name=k, tau=float(rows[c]["tau"]), **{p: float(rows[c][p]) for p in ("base", "lora", "check", "draft", "live")})
            for k, c in (("none", "Plain"), ("once", "EAGLE-3, trained once"), ("live", "EAGLE-3, live"))]


def scaling():
    """Gain per server (%) of live learning when one trainer feeds 1, 3 or 7 servers."""
    return {d: [[int(r["servers"]), float(r["gain_per_server_pct"])] for r in table("fleet_scaling")
                if r["test"] == "servers per trainer" and r["drafter"] == d] for d in DRAFTERS}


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


def latency():
    rows, out = table("serving_latency"), {}
    for d in DRAFTERS:
        get = lambda arm, load: mean(float(r["mean_s"]) for r in rows if (r["drafter"], r["arm"], r["offered_tokens_per_s"])
                                     == (d, arm, load))
        out[d] = [dict(load=int(load), once=round(get("trained once", load), 3),
                       live=round(get("live, trainer on its own GPU", load), 3)) for load in ("2000", "3500", "5000")]
    return out


def long_answers():
    """tau by position in a long answer, in four spans: to 512 tokens, to 2K, to 8K and beyond."""
    rows = {r["arm"]: r for r in table("long_answers") if r["study"] == "unseen adapters"}
    return {k: [float(rows[label][f"tau_from_{n}"]) for n in (0, 512, 2048, 8192)]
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


def full_load():
    """Output tokens/s at full load on the new-adapter test, by concurrency, split and drafter:
    [off the shelf, trained once on the known adapters, live], and with no drafter at all (measured at 64 only)."""
    rows = table("serving")
    get = lambda c, h, m: round(mean(float(r["tokens_per_second"]) for r in rows
                                    if (r["concurrency"], r["split"], r["method"]) == (str(c), h, m)))
    return {c: {h: dict(plain=get(c, h, "Plain") if c == 64 else None,
                        **{d: [get(c, h, f"{d} {a}") for a in ("public", "history", "live")] for d in DRAFTERS})
                for h in "AB"} for c in (64, 16)}


def split_tau():
    """The new-adapter test at 16 requests with EAGLE-3: tau in a 20 s window every 2 s (mean of two runs per arm),
    when the live run installed new weights, and the share of requests from unknown adapters in 10 s bins."""
    out = {}
    for h in (0, 1):
        names = F.tags(16, h, "EAGLE-3")
        end = min(F.read(F.RT / f"{n}.json")["full_s"] for a in F.ARMS for n in names[a])
        grid = np.arange(12, end - 8, 2.0)
        tau = {a: np.mean([np.interp(grid, *F.window(F.read(F.RT / f"{n}.json"))) for n in names[a]], axis=0)
               for a in F.ARMS}
        live = F.read(F.RT / f"{names['live'][0]}.json")
        new = set(live["new"])
        starts = np.array([r[1] for r in live["log"]])
        isnew = np.array([r[0] in new for r in live["log"]])
        edges = np.arange(0, end + 10, 10)
        out["AB"[h]] = dict(t0=12, dt=2, end=round(end, 1), swaps=[round(s[0], 1) for s in live["swaps"]],
                            new=[round(float(isnew[(starts >= lo) & (starts < lo + 10)].mean()), 2) for lo in edges[:-1]],
                            **{a: tau[a].round(3).tolist() for a in F.ARMS})
    return out


def depth():
    """Public drafters at each draft depth k, as [k, tau, tokens/s], by concurrency and split; plain decoding at 64."""
    out = {}
    for c, ks, s in ((64, (3, 5, 7, 15), ""), (16, (5, 7, 15), "_c16")):
        out[c] = {"AB"[h]: {"DFlash": [[k, round(F.read(F.RT / f"dflash_h{h}_k{k}{s}.json")["tau"], 3),
                                        round(F.tps(f"dflash_h{h}_k{k}{s}"))] for k in ks],
                            "EAGLE-3": [[k, round(F.read(F.RT / f"frozen_h{h}_k{k}{s}.json")["tau"], 3),
                                         round(F.tps(f"frozen_h{h}_k{k}{s}"))] for k in (3, 5)],
                            "plain": round(F.tps(f"none_h{h}")) if c == 64 else None} for h in (0, 1)}
    return out


def live_sharing():
    """tau gain (%) over trained once of [one live drafter per adapter, one shared live drafter], mean over seeds."""
    rows = table("sharing")
    arms = ("Live, one drafter per adapter (same total training)", "Live, one shared drafter (FleetSpec)")
    def gain(test, d, arm, col):
        seeds = sorted({r["seed"] for r in rows if r["test"] == test and r["drafter"] == d})
        val = lambda a, s: float(next(r[col] for r in rows if (r["test"], r["drafter"], r["arm"], r["seed"]) == (test, d, a, s)))
        return round(mean(100 * (val(arm, s) / val("Trained once on history", s) - 1) for s in seeds), 1)
    tests = (("changing fleet", "Changing fleet"), ("shifting work", "Shifting work"))
    return dict(all=[[name, d] + [gain(t, d, a, "tau_all") for a in arms] for t, name in tests for d in DRAFTERS],
                first25=[["Changing fleet", d] + [gain("changing fleet", d, a, "tau_first25") for a in arms] for d in DRAFTERS])


def eight_gpus():
    """Total tokens/s of eight GPUs with live learning, as % over eight trained-once servers, by setup and drafter."""
    rows = [r for r in table("fleet_scaling") if r["test"] == "same eight GPUs" and r["config"] != "8 trained once"]
    configs = list(dict.fromkeys(r["config"] for r in rows))
    return [[c] + [round(mean(float(r["gain_total_pct"]) for r in rows if (r["config"], r["drafter"]) == (c, d)), 1)
                   for d in DRAFTERS] for c in configs]


def many_adapters():
    """Median seconds until a short answer starts, as [requests/s, vLLM + live drafter, the same with rank-aware memory]."""
    rows = [r for r in table("multilora_load") if r["largest_rank"] == "256"]
    get = lambda server, rate: mean(float(r["short_ttft_median_s"]) for r in rows if (r["server"], r["requests_per_s"]) == (server, rate))
    return [[float(q), round(get("vllm", q), 2), round(get("ours", q), 2)] for q in ("2.0", "3.0", "4.5", "6.0")]


def real_trace():
    """The WildChat replay: load, queue and tau over time for four EAGLE-3 arms, the load sweep (fixed vocabulary), and trainer placement."""
    d = F.trace_inputs(); R, A = d["runs"], d["shape"]["A"]
    r1 = lambda v: None if v is None else round(v, 1)
    arms = {k: {"queue": [r1(v) for v in R[t]["queue"]], "tau": [None if v is None else round(v, 3) for v in R[t]["tau_t"]]}
            for k, t in (("once", "A_fix"), ("prewarm", "Apre_fix"), ("shared", "A_share_vocab"), ("live", "A_live_vocab"))}
    cap = R["A_fix"]["capacity"]
    sweep = [[load, round(R[f"{p}_fix"]["tok_s"] / cap, 3), round(R[f"{p}_fix"]["e2e_p50"], 2), round(R[f"{p}_live"]["e2e_p50"], 2),
              round(1 - R[f"{p}_live"]["e2e_mean"] / R[f"{p}_fix"]["e2e_mean"], 3)] for load, p in ((.5, "A05"), (.8, "A08"), (1, "A"))]
    med = lambda *t: round(mean(R[x]["e2e_p50"] for x in t), 1)
    return {"per_min": A["per_min"], "thinking": A["thinking"], "arrivals": A["arrivals"], "minutes": R["A_fix"]["minutes"],
            "arms": arms, "sweep": sweep, "capacity": [round(cap), round(R["A_live"]["capacity"])],
            "placement": {"EAGLE-3": {"once": med("A_fix"), "shared": med("A_share_vocab"), "own": med("A_live_vocab")},
                          "DFlash": {"once": med("Ad_k3"), "shared": med("Ad3_share"), "own": med("Ad3_live_fix")}}}


def mechanism():
    """Where adapters decide their tokens, how well the features name the adapter, and the base-feature swap."""
    m = F.mech_inputs()
    return {"layers": m["layers"], "prefix": [[round(v, 3) for v in r] for r in m["prefix"]],
            "probe": [[L, round(a, 3)] for L, a in m["probe"]],
            "swap": [[F.NAMES.get(a["name"], a["name"]), round(a["dh33"], 3), round(1 - a["tau_base"] / a["tau"], 4)] for a in m["adapters"]]}


if __name__ == "__main__":
    data = dict(race=race(), timeline=timeline(), stages=stages(), newcomers=newcomers(), steps=step_time(),
                scaling=scaling(), drafts=drafts(), latency=latency(), long=long_answers(), survey=survey(),
                sharing=sharing(), teachers=teachers(), full=full_load(), split=split_tau(),
                depth=depth(), livesharing=live_sharing(), eight=eight_gpus(), many=many_adapters(),
                trace=real_trace(), mech=mechanism())
    path = F.OUT / "index.html"
    blob = json.dumps(data, separators=(",", ":"))
    html, n = re.subn(r'(<script id="blog-data" type="application/json">).*?(</script>)',
                      lambda m: m.group(1) + blob + m.group(2), path.read_text(), flags=re.S)
    assert n == 1, "index.html needs one <script id=\"blog-data\" type=\"application/json\"> block"
    path.write_text(html)
    print("embedded", len(blob) // 1024, "KB of chart data")
