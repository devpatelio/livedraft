"""donors.py <seed> <donor> [donor ...]: train the public DFlash drafter on ONE adapter's answers, score it on held-out prompts of all 21.
Same number of steps and rows for every donor (STEPS x 40, drawn with replacement only when a donor runs out). `none` = no training."""
import json, random, sys, time
from common import *
import dfl; from dfl import DF
seed, donors = int(sys.argv[1]), sys.argv[2:]; K, STEPS, NT, LR = 7, int(os.environ.get("STEPS", 64)), int(os.environ.get("NT", 64)), float(os.environ.get("LR", 1e-4)); OUT = out("donors"); t0 = time.time()
for n in ALL: dfl.load(n)
m = DF.make(); ps = list(m.parameters()); start = [p.detach().clone() for p in ps]
for d in donors:
    torch.manual_seed(seed); np.random.seed(seed); rng = random.Random(seed)
    with torch.no_grad(): torch._foreach_copy_(ps, start)
    if d != "none":
        rows = [(d, "train", j) for j in range(len(dfl.META[d]["train"]))]; fl = []
        while len(fl) < STEPS * 40: e = list(rows); rng.shuffle(e); fl += e
        opt = torch.optim.AdamW(ps, lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
        for i in range(STEPS):
            for g in opt.param_groups: g["lr"] = lr_at(i, STEPS, LR)
            step(m, opt, ps, fl[i * 40:i * 40 + 40], K)
        del opt
    r = {n: [score_row(m, K, n, "test", j) for j in range(min(NT, len(dfl.META[n]["test"])))] for n in ALL}
    json.dump(dict(donor=d, seed=seed, steps=STEPS, res=r), open(OUT + f"{d}_s{seed}.json", "w"))
    print(f"[donors] {d} s{seed} {time.time() - t0:.0f}s " + " ".join(f"{n}={tau(r[n]):.3f}" for n in ALL), flush=True)
