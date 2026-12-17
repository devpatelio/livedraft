"""ana_steady.py: the fleet that keeps its incumbents (fleet_stream.steady): is live training still worth it, by share of requests from new adapters? Paired 95 % bootstrap over requests."""
import json, os, sys, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; rng = np.random.default_rng(0); tau = lambda z: z[:, 0].sum() / z[:, 1].sum(); SD = range(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
L = lambda P, c, v, s: json.load(open(Q + f"{P}steady/shared_lr0.001_r32_s{s}{v if v.startswith('_stop') else ''}_u{c}{v if v.startswith('_b') else ''}.json")); A = lambda d: np.array([z[4:6] for z in d["stream"]], float)
def cmp(x, y):
    if not len(x): return "-"
    w = rng.integers(0, len(x), (2000, len(x))); t = lambda z: z[:, 0][w].sum(1) / z[:, 1][w].sum(1); d = 100 * (t(x) / t(y) - 1); return f"{100 * (tau(x) / tau(y) - 1):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
for P in ("", "llama_"):
    for c in ("0", "0.05", "0.15", "0.3", "0.6", "back0.6"):
        try: D = {(v, s): L(P, c, v, s) for v in ("_stop0", "", "_burst240", "_burst696", "_stop696") for s in SD}
        except FileNotFoundError as e: print(P or "qwen_", c, "missing", e.filename.split("/")[-1]); continue
        for s in SD: assert len({json.dumps([z[:5] for z in D[v, s]["stream"]]) for v in ("_stop0", "", "_burst240", "_burst696", "_stop696")}) == 1
        new = [np.array([z[0] in D["", s]["N"] for z in D["", s]["stream"]]) for s in SD]; tok = [A(D["", s])[:, 0] for s in SD]
        print(f"== {P or 'qwen_'}new-adapter requests {c}: token share " + " ".join(f"{100 * t[n].sum() / t.sum():.0f}%" for n, t in zip(new, tok)))
        for v, name in (("", "live"), ("_burst240", "burst 240"), ("_burst696", "one refresh"), ("_stop696", "stop at half")):
            x, y = [A(D[v, s]) for s in SD], [A(D["_stop0", s]) for s in SD]
            print(f"   {name:13s} vs frozen", " | ".join(cmp(a, b) for a, b in zip(x, y)), " incumbents", " ".join(cmp(a[~n], b[~n]).split()[0] for a, b, n in zip(x, y, new)), " new", " ".join(cmp(a[n], b[n]).split()[0] for a, b, n in zip(x, y, new)), " last third", " ".join(cmp(a[928:], b[928:]).split()[0] for a, b in zip(x, y)))
