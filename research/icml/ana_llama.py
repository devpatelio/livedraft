"""ana_llama.py: lorafleet.py's runs, paired 95 % bootstrap over requests. [llama_] prefix from argv, default llama_."""
import json, sys, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; P = sys.argv[1] if len(sys.argv) > 1 else "llama_"; rng = np.random.default_rng(0)
L = lambda f: json.load(open(Q + P + f))["stream"]; O = {s: L(f"fleetx/once_s{s}.json") for s in (0, 1, 2)}
R = {(a, r, s): L(f"lorafleet/{a}_lr{r}_r32_s{s}.json") for a in ("shared", "own", "both") for r in ("0.0003", "0.001", "0.003") for s in (0, 1, 2)}
for (a, r, s), x in R.items(): assert [z[:4] for z in x] == [z[:4] for z in O[s]]
arr = lambda x: np.array([z[4:6] for z in x], float); tau = lambda z: z[:, 0].sum() / z[:, 1].sum()
def cmp(x, y, keep):
    i = np.where(keep)[0]; x, y = arr(x)[i], arr(y)[i]; w = rng.integers(0, len(i), (1000, len(i))); t = lambda z: z[:, 0][w].sum(1) / z[:, 1][w].sum(1)
    d = 100 * (t(x) / t(y) - 1); return f"{100 * (tau(x) / tau(y) - 1):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
for name, f in (("all", lambda z: True), ("no textflow", lambda z: z[0] != "textflow"), ("first 25 of arrivals", None)):
    print("==", name)
    for s in (0, 1, 2):
        N = set(json.load(open(Q + P + f"fleetx/once_s{s}.json"))["N"]); k = np.array([(f(z) if f else z[0] in N and z[3] < 25) for z in O[s]])
        for r in ("0.0003", "0.001", "0.003"):
            print(f"s{s} lr{r} n{k.sum()} vs once: " + "  ".join(f"{a} {cmp(R[a, r, s], O[s], k)}" for a in ("shared", "own", "both")) + " | vs shared: " + "  ".join(f"{a} {cmp(R[a, r, s], R['shared', r, s], k)}" for a in ("own", "both")))
print("== per tenant, lr 1e-3, own vs shared %, shared vs once % (mean of seeds where present)")
import collections; D = collections.defaultdict(list)
for s in (0, 1, 2):
    T = [z[0] for z in O[s]]
    for n in set(T): i = [j for j, t in enumerate(T) if t == n]; g = lambda x: tau(arr(x)[i]); D[n].append((100 * (g(R["own", "0.001", s]) / g(R["shared", "0.001", s]) - 1), 100 * (g(R["shared", "0.001", s]) / g(O[s]) - 1), len(i), g(O[s])))
for n, v in sorted(D.items()): print(f"{n:10s}", *(f"{x:7.2f}" for x in np.mean(v, 0)), len(v))
