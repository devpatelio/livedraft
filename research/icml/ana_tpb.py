"""ana_tpb.py: fixed batch size (40 sequences), varying number of adapters per batch (inherit.py TPB=m: m adapters, 40/m rows each, same rows and steps).
Pooled DFlash drafter vs one specialist per adapter, scored on each adapter's held-out prompts: geometric mean over adapters of pooled / specialist tau.
Default batches (random draws from the pooled rows) as reference. Also the geometric-mean tau over adapters, relative to default batches (Qwen3-8B and
Llama-3.1-8B have no offline DFlash specialists). Writes live/tpb.json."""
import glob, json, math, os, re
import numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"
tau = lambda ts: sum(a for a, _ in ts) / sum(b for _, b in ts); gm = lambda v: math.exp(np.mean([math.log(x) for x in v]))
out = {}
for T, P, pre in (("qwen", Q + "inherit/", ""), ("llama", Q + "llama_inherit/", "llama_"), ("gemma", Q + "gemma_inherit/", "gemma_")):
    ref = P + f"{pre}all_pooled_k7_s0.json"
    if not os.path.exists(ref): continue
    ns = list(json.load(open(ref))["res"]["own"])
    spec = {n: tau(json.load(open(f))["res"]["own"][n]["ts"]) for n in ns if os.path.exists(f := P + f"{pre}only_{n}_pooled_k7_s0.json")}
    runs = {"default": [ref] + sorted(glob.glob(P + f"{pre}all_pooled_rand_k7_s*.json"))}
    for f in glob.glob(P + f"{pre}all_pooled_tpb*_k7_s*.json"): runs.setdefault(int(re.search(r"tpb(\d+)_", f)[1]), []).append(f)
    for m, fs in sorted(runs.items(), key=lambda kv: (kv[0] != "default", kv[0] if kv[0] != "default" else 0)):
        rs, gs = [], []
        for f in fs:
            own = json.load(open(f))["res"]["own"]; gs.append(gm([tau(own[n]["ts"]) for n in ns]))
            if spec: rs.append(gm([tau(own[n]["ts"]) / spec[n] for n in spec]))
        if m == "default": g0 = gs[0]
        out.setdefault(T, {})[str(m)] = dict(vs_specialists=rs, gm_tau=gs, vs_default=[g / g0 for g in gs])
        print(f"{T:6s} {'adapters per batch ' + str(m) if m != 'default' else 'default batches':24s} gm tau " + " ".join(f"{g:.4f} ({100 * (g / g0 - 1):+.2f}%)" for g in gs) + (" | pooled / specialist " + " ".join(f"{r:.4f}" for r in rs) + f" ({len(spec)} specialists)" if rs else ""))
json.dump(out, open(Q + "live/tpb.json", "w"), indent=1)
