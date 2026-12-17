"""ana_factorial.py: factorial.py's runs, paired 95 % bootstrap over requests."""
import json, glob, collections, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/llama_factorial/"; rng = np.random.default_rng(0); R = {}
for f in glob.glob(Q + "*_r32_s?.json"): d = json.load(open(f)); R[d["stream"], d["group"], d["lr"], d["seed"]] = d
A = lambda d: np.array([z[3:5] for z in d["res"]], float); tau = lambda z: z[:, 0].sum() / z[:, 1].sum()
def cmp(x, y):
    w = rng.integers(0, len(x), (2000, len(x))); t = lambda z: z[:, 0][w].sum(1) / z[:, 1][w].sum(1); d = 100 * (t(x) / t(y) - 1); return f"{100 * (tau(x) / tau(y) - 1):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
G = dict(coupled=["adapter", "random"], crossed=["adapter", "domain", "cell", "random"], fixed=["domain", "random"])
for st, gs in G.items():
    O = [R[st, "once", 1e-3, s] for s in (0, 1, 2)]; print(f"== {st}: trained once {tau(A(O[0])):.3f}, n {len(O[0]['res'])}")
    for lr in (3e-4, 1e-3):
        S = [R[st, "shared", lr, s] for s in (0, 1, 2)]; print(f" lr {lr:g} shared vs once ", " | ".join(cmp(A(a), A(b)) for a, b in zip(S, O)))
        for g in gs:
            X = [R[st, g, lr, s] for s in (0, 1, 2)]
            for a, b in zip(X, S): assert a["rows"] == b["rows"]
            print(f"   {g:8s} vs shared", " | ".join(cmp(A(a), A(b)) for a, b in zip(X, S)), " second half", " ".join(f"{100 * (tau(A(a)[len(a['res']) // 2:]) / tau(A(b)[len(b['res']) // 2:]) - 1):+.2f}" for a, b in zip(X, S)))
        if st == "crossed": print("   adapter vs domain", " | ".join(cmp(A(R[st, "adapter", lr, s]), A(R[st, "domain", lr, s])) for s in (0, 1, 2)))
print("== each arm at its better rate (mean of seeds), vs shared at its better rate")
for st, gs in G.items():
    best = lambda g: max((3e-4, 1e-3), key=lambda lr: np.mean([tau(A(R[st, g, lr, s])) for s in (0, 1, 2)])); b = best("shared")
    for g in gs: l = best(g); print(f" {st} {g} ({l:g}) vs shared ({b:g})", " | ".join(cmp(A(R[st, g, l, s]), A(R[st, "shared", b, s])) for s in (0, 1, 2)))
