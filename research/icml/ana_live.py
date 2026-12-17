"""ana_live.py [trace] [rep]: window-D live runs against the same drafter frozen. tau by 15-minute slice (server counters), median latency, paired per-request latency ratio with a bootstrap interval."""
import json, sys, numpy as np
L = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/"; tr = sys.argv[1] if len(sys.argv) > 1 else "D"; rep = sys.argv[2] if len(sys.argv) > 2 else "r1"
ARMS = dict(e=["fix", "live40", "live160", "early", "periodic", "weights", "words"], d=["fix", "live160", "early", "periodic"])
def load(tag):
    try: d = json.load(open(L + tag + ".json"))
    except FileNotFoundError: return None
    m = d["metrics"] if isinstance(d["metrics"], list) else eval(d["metrics"]); lat = {r["i"]: r["done"] - r["sent"] for r in d["requests"] if not r["error"] and r["done"]}
    return m, lat
def slices(m, w=900):
    out = []; t = [x["t"] for x in m]; e = max(t)
    for a in np.arange(0, e, w):
        s = [x for x in m if a <= x["t"] < a + w]
        if len(s) < 2: continue
        dd = s[-1]["spec_decode_num_drafts"] - s[0]["spec_decode_num_drafts"]; da = s[-1]["spec_decode_num_accepted_tokens"] - s[0]["spec_decode_num_accepted_tokens"]
        out.append((1 + da / dd if dd else float("nan"), np.mean([x["num_requests_waiting"] for x in s])))
    return out
rg = np.random.default_rng(0)
for k, arms in ARMS.items():
    base = load(f"lv_{tr}_{k}_fix_{rep}")
    if base is None: continue
    print(f"== {tr} {rep} {'EAGLE-3' if k == 'e' else 'DFlash'}   tau per 15 min | mean waiting per 15 min | p50 | paired median latency ratio vs fix [95% CI] | share faster")
    for a in arms:
        r = load(f"lv_{tr}_{k}_{a}_{rep}")
        if r is None: print(f"{a:9s} missing"); continue
        m, lat = r; sl = slices(m); com = sorted(set(lat) & set(base[1])); x = np.log(np.array([lat[i] / base[1][i] for i in com]))
        bs = [np.median(x[rg.integers(0, len(x), len(x))]) for _ in range(300)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{a:9s} " + " ".join(f"{s[0]:.3f}" for s in sl) + " | " + " ".join(f"{s[1]:.0f}" for s in sl) + f" | {np.median(list(lat.values())):.2f}s | {np.exp(np.median(x)):.3f} [{np.exp(lo):.3f},{np.exp(hi):.3f}] | {np.mean(x < 0):.3f}")
