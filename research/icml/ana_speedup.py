"""ana_speedup.py: per adapter, speed-up over plain decoding of the public drafter (frozen), the drafter trained once and the live drafter (trace A, first 600 s, DFlash k 7).
Plain decoding: serve/bkn_none_r*.json (E14). Drafters: live/sa_<pub|once|live>_r*.json (serve_live.py). Seconds of decoding per token, pooled over an adapter's requests
and runs, on the requests answered in every run. S = plain / drafter; S < 1 means the drafter slows that adapter down."""
import collections, glob, json, statistics as st
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"
R = {"plain": [json.load(open(f))["requests"] for f in sorted(glob.glob(Q + "serve/bkn_none_r[0-9].json"))]}
for a in ("pub", "once", "live"): R[a] = [json.load(open(f))["requests"] for f in sorted(glob.glob(Q + f"live/sa_{a}_r[0-9]*.json")) if f.count(".") == 1]
R = {k: v for k, v in R.items() if v}; print({k: len(v) for k, v in R.items()}, "runs")
ok = set.intersection(*({x["i"] for x in q if not x["error"] and x["tokens"] > 1} for v in R.values() for q in v))


def per(v):
    c = collections.defaultdict(lambda: [0., 0, 0])
    for q in v:
        for x in q:
            if x["i"] in ok: t = c[x["adapter"]]; t[0] += x["done"] - x["first_token"]; t[1] += x["tokens"] - 1; t[2] += 1
    return c


P = per(R["plain"]); D = {a: per(R[a]) for a in R if a != "plain"}; ns = sorted(P, key=lambda n: -P[n][2])
S = {a: {n: (P[n][0] / P[n][1]) / (D[a][n][0] / D[a][n][1]) for n in ns} for a in D}
print(f"requests in every run {len(ok)}, adapters {len(ns)}")
for a in S: v = list(S[a].values()); print(f"{a:5s} median speed-up {st.median(v):.2f}x  min {min(v):.2f}x  slower than plain {sum(x < 1 for x in v)} / {len(v)}  below 1.5x {sum(x < 1.5 for x in v)}")
if "live" in S and "once" in S: print("live faster than once on", sum(S["live"][n] > S["once"][n] for n in ns), "of", len(ns), "adapters; live faster than public on", sum(S["live"][n] > S["pub"][n] for n in ns) if "pub" in S else "-")
for n in ns: print(f"  {n[:48]:48s} n {P[n][2] // len(R['plain']):4d} " + " ".join(f"{a} {S[a][n]:.2f}x" for a in S))
json.dump(dict(S=S, n={n: P[n][2] for n in ns}), open(Q + "live/speedup.json", "w"))
