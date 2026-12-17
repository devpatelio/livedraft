"""ana_burst.py: the same live training run late in bursts, or on fewer batches, against training every 8 requests (shared LoRA, changing fleet); paired 95 % bootstrap."""
import json, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; rng = np.random.default_rng(0); tau = lambda z: z[:, 0].sum() / z[:, 1].sum()
L = lambda f: json.load(open(Q + f))["stream"]; A = lambda x: np.array([z[4:6] for z in x], float)
def cmp(x, y):
    w = rng.integers(0, len(x), (2000, len(x))); t = lambda z: z[:, 0][w].sum(1) / z[:, 1][w].sum(1); d = 100 * (t(x) / t(y) - 1); return f"{100 * (tau(x) / tau(y) - 1):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
for P in ("", "llama_"):
    for v in ("", "_burst240", "_burst600", "_burst1200", "_every2", "_every4"):
        o = []; g = []; f = []
        for s in (0, 1, 2):
            O, V, X = L(P + f"fleetx/once_s{s}.json"), L(P + f"lorafleet/shared_lr0.001_r32_s{s}.json"), L(P + f"lorafleet/shared_lr0.001_r32_s{s}{v}.json"); assert [z[:4] for z in O] == [z[:4] for z in X]
            g.append(f"{100 * (tau(A(X)) / tau(A(O)) - 1):+.2f}"); o.append(cmp(A(X), A(V)) if v else "-"); N = set(json.load(open(Q + P + f"fleetx/once_s{s}.json"))["N"]); k = np.array([z[0] in N and z[3] < 25 for z in X]); f.append(f"{100 * (tau(A(X)[k]) / tau(A(V)[k]) - 1):+.2f}")
        print(P or "qwen_", v or "every batch", "vs once", " ".join(g), "| vs every batch", " | ".join(o), "| first 25 of arrivals", " ".join(f))
