"""fleetx.py <arm> <seed>: does serving other tenants make a tenant faster that never contributes training data?
The changing fleet of the paper (3,600 requests; 6 known adapters, 12 arrive, 3 change version), DFlash on cached features, score first, then train.
One step of 32 rows per 8 requests in every training arm, learning rate 3e-5.
hist      train the starting drafter on the known adapters' history
once      never trained again
histonly  keeps training, on history alone: what extra optimisation is worth without fresh traffic
live      8 newest requests + 24 replayed equally over tenants (FleetSpec)
others0/1 as live, but arriving tenants with even (0) / odd (1) arrival index never enter training, in any version
donly0/1  as others, and history is left out of replay too: fresh traffic of other tenants only"""
import json, random, sys, time, collections
from common import *
arm, seed = sys.argv[1], int(sys.argv[2]); K, NR, BS = 7, 3600, 32; OUT = out("fleetx"); E = os.environ.get; LR = float(E("LR", 3e-5)); TAG = E("TAG", "")
import fleet_stream; S, H, N, HR, AL, upd = fleet_stream.build(seed, NR)
import dfl; from dfl import DF
for n in AL: dfl.load(n)
torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); ps = list(m.parameters()); CK = W + f"fleetx_hist_s{seed}.pt"; tr = random.Random(900 + seed); t0 = time.time()
mk = lambda lr: torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0, fused=True)
if arm == "hist":
    fl = []
    for _ in range(3): e = list(HR); tr.shuffle(e); fl += e
    B = [fl[i:i + 40] for i in range(0, len(fl) - 39, 40)]; o = mk(1e-4)
    for i, b in enumerate(B):
        for g in o.param_groups: g["lr"] = lr_at(i, len(B), 1e-4)
        step(m, o, ps, b, K)
    torch.save({k: v.bfloat16() for k, v in m.state_dict().items()}, CK + ".tmp"); os.rename(CK + ".tmp", CK); print("[fleetx] hist steps", len(B)); sys.exit()
t1 = time.time()
while not os.path.exists(CK):
    if time.time() - t1 > 3600: sys.exit("no history checkpoint")
    time.sleep(3)
m.load_state_dict({k: v.float() for k, v in torch.load(CK, map_location="cuda").items()})
held = {n for i, n in enumerate(N) if arm[-1] in "01" and i % 2 == int(arm[-1])}; opt = mk(LR); by = collections.defaultdict(list); res = []; steps = trained = 0
if not arm.startswith("donly"):
    for x in HR: by[x[0]].append(x)
for i in range(0, NR, 8):
    new = []
    for t, a, p, j, c in S[i:i + 8]:
        res.append([t, a, i, c, *score_row(m, K, a, p, j)])
        if t not in held and arm != "histonly": by[t].append((a, p, j)); new.append((a, p, j))
    if arm == "once" or not by: continue
    ks = list(by); b = new + [tr.choice(by[k]) for k in tr.choices(ks, k=BS - len(new))]; step(m, opt, ps, b, K); steps += 1; trained += len(new)
    if i % 400 == 0: print(f"  {arm} s{seed} req {i} {time.time() - t0:.0f}s", flush=True)
json.dump(dict(arm=arm, seed=seed, H=H, N=N, upd=upd, held=sorted(held), stream=res, steps=steps, fresh=trained), open(OUT + f"{arm}{TAG}_s{seed}.json", "w"))
t = lambda f: tau([r[4:] for r in res if f(r)]); odd = lambda q: (lambda r: r[0] in N[q::2])
print(f"[fleetx] {arm}{TAG} s{seed} steps {steps} all {t(lambda r: 1):.3f} known {t(lambda r: r[0] in H):.3f} arrivals-even {t(odd(0)):.3f} arrivals-odd {t(odd(1)):.3f} {time.time() - t0:.0f}s", flush=True)
