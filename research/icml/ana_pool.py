"""ana_pool.py <target>: one pooled DFlash drafter vs one specialist per adapter, trained offline with the same recipe (inherit.py: all pooled vs only_<adapter> pooled,
3 passes over the training rows, full fine-tune from the public drafter), scored on each adapter's held-out prompts. Also the public drafter (all frozen) and the
pooled drafter with an adapter vector (all aemb). Ratio pooled / specialist per adapter and its geometric mean."""
import json, math, os, sys
import numpy as np
T = sys.argv[1]; P = f"/mnt/work/dev_patel/lora_research/specdecode/probe/icml/{T}_inherit/"
tau = lambda ts: sum(a for a, _ in ts) / sum(b for _, b in ts)
pool = json.load(open(P + f"{T}_all_pooled_k7_s0.json"))["res"]["own"]; ns = list(pool)
spec = {n: json.load(open(P + f"{T}_only_{n}_pooled_k7_s0.json"))["res"]["own"][n] for n in ns if os.path.exists(P + f"{T}_only_{n}_pooled_k7_s0.json")}
fz = json.load(open(P + f"{T}_all_frozen_k7_s0.json"))["res"]["own"] if os.path.exists(P + f"{T}_all_frozen_k7_s0.json") else None
gm = lambda v: math.exp(np.mean([math.log(x) for x in v]))
r = {n: tau(pool[n]["ts"]) / tau(spec[n]["ts"]) for n in spec}
print(f"{T}: {len(spec)} specialists; pooled / specialist geometric mean {gm(r.values()):.4f}, pooled ahead on {sum(x > 1 for x in r.values())}, range {min(r.values()):.3f} to {max(r.values()):.3f}")
print(f"  geometric-mean tau: pooled {gm(tau(pool[n]['ts']) for n in spec):.4f}  specialists {gm(tau(spec[n]['ts']) for n in spec):.4f}" + (f"  public {gm(tau(fz[n]['ts']) for n in spec):.4f}" if fz else ""))
for n in spec: print(f"  {n:12s} pooled {tau(pool[n]['ts']):.3f} specialist {tau(spec[n]['ts']):.3f}" + (f" public {tau(fz[n]['ts']):.3f}" if fz else "") + f"  ratio {r[n]:.3f}")
