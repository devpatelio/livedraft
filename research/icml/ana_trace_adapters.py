"""ana_trace_adapters.py: per-adapter decoding speed on the full WildChat trace A (2.4 h, 52,878 requests), from the paper's existing runs (two samples each).
Seconds of decoding per output token after the first, pooled over an adapter's requests that finished with >1 token in every compared run. Adapters are split into
those present at the start of the trace and those that arrive during it (first request after t=0 of the replay). S = trained once / live (>1: live faster)."""
import json, collections, statistics as st, numpy as np
L = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/logs/rp_"
RUNS = {"EAGLE-3": dict(none=["A_none"], once=["A_fix", "A_fix_s1"], live=["A_share_lora_lr3e4", "A_share_lora_lr3e4_s1"], own=["A_own_lora_lr3e4", "A_own_lora_lr3e4_s1"]),
        "DFlash": dict(none=["A_none"], once=["Lt_once", "Lt_once_s1"], live=["Ad3_share_lora_e160", "Ad3_share_lora_e160_s1"], own=["Ad3_lora_own", "Ad3_lora_own_s1"])}
def load(t): return [json.loads(l) for l in open(L + t + ".requests.jsonl")]
first = {}
for r in load("A_fix"): first[r["adapter"]] = min(first.get(r["adapter"], 1e9), r["sent"])
late = {a for a, t in first.items() if t > 60}
print(f"{len(first)} adapters; {len(late)} arrive after the first minute")
out = {}
for dr, arms in RUNS.items():
    per = {}
    for arm, tags in arms.items():
        c = collections.defaultdict(lambda: [0., 0])
        for t in tags:
            for r in load(t):
                if r["error"] or not r["done"] or r["tokens"] < 2: continue
                c[r["adapter"]][0] += r["done"] - r["first_token"]; c[r["adapter"]][1] += r["tokens"] - 1
        per[arm] = {a: v[0] / v[1] for a, v in c.items() if v[1] > 200}
    ads = sorted(set.intersection(*(set(p) for p in per.values())), key=lambda a: first[a])
    res = {}
    for a in ads: res[a] = dict(late=a in late, arrive_min=first[a] / 60, **{f"S_{k}": per["none"][a] / per[k][a] for k in ("once", "live", "own")}, live_over_once=per["once"][a] / per["live"][a], own_over_once=per["once"][a] / per["own"][a])
    out[dr] = res
    print(f"== {dr}: {len(ads)} adapters")
    for grp, sel in (("present at start", [a for a in ads if a not in late]), ("arrive during trace", [a for a in ads if a in late])):
        if not sel: continue
        g = lambda k: [res[a][k] for a in sel]
        print(f"  {grp:20s} n={len(sel):2d} | vs plain median: once {st.median(g('S_once')):.2f}x live {st.median(g('S_live')):.2f}x own-GPU {st.median(g('S_own')):.2f}x | live/once median {st.median(g('live_over_once')):.3f} min {min(g('live_over_once')):.3f} live faster on {sum(x > 1 for x in g('live_over_once'))}/{len(sel)} | own/once median {st.median(g('own_over_once')):.3f}, faster on {sum(x > 1 for x in g('own_over_once'))}/{len(sel)}")
    for a in ads: print(f"    {a.split('/')[-1][:34]:34s} arrive {res[a]['arrive_min']:6.1f} min  once {res[a]['S_once']:.2f}x live {res[a]['S_live']:.2f}x own {res[a]['S_own']:.2f}x  live/once {res[a]['live_over_once']:.3f}")
json.dump(out, open("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/trace_adapters.json", "w"), indent=1)
