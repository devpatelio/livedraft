"""ana_plain.py: speed-up of the shared drafter over plain decoding, per adapter (trace A, its own pace, first 600 s; three runs per arm)."""
import json, collections, statistics as st
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/serve/"; R = {a: [json.load(open(Q + f"{a}_r{r}.json"))["requests"] for r in (1, 2, 3)] for a in ("bkn_none", "bkn_plain_k7")}
ok = set.intersection(*({x["i"] for x in q if not x["error"] and x["tokens"] > 1} for v in R.values() for q in v)); pct = lambda v, p: sorted(v)[int(p * len(v))]
for a, v in R.items():
    for r, q in enumerate(v): q = [x for x in q if x["i"] in ok]; print(a, r + 1, "n", len(q), "mean ms/token %.2f" % st.mean(1e3 * (x["done"] - x["first_token"]) / (x["tokens"] - 1) for x in q), "median latency %.2f p95 %.2f" % tuple(pct([x["done"] - x["sent"] for x in q], p) for p in (.5, .95)), "tok/s %.0f" % (sum(x["tokens"] for x in q) / max(x["done"] for x in q)))
def per(v):     # seconds of decoding per token, pooled over an adapter's requests and runs
    c = collections.defaultdict(lambda: [0., 0, 0])
    for q in v:
        for x in q:
            if x["i"] in ok: t = c[x["adapter"]]; t[0] += x["done"] - x["first_token"]; t[1] += x["tokens"] - 1; t[2] += 1
    return c
a, b = per(R["bkn_none"]), per(R["bkn_plain_k7"]); S = sorted((a[n][0] / a[n][1] / (b[n][0] / b[n][1]), n, b[n][2] // 3, 1e3 * a[n][0] / a[n][1], 1e3 * b[n][0] / b[n][1]) for n in a)
print("adapters", len(S), "slower than plain:", sum(x[0] < 1 for x in S), "median speed-up %.2f" % st.median(x[0] for x in S))
for x in S: print("%.2fx  n %4d  %5.1f -> %5.1f ms/token  %s" % (x[0], x[2], x[3], x[4], x[1]))
