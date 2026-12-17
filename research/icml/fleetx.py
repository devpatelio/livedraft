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
# --- request stream: copied from probe/pool/fleet.py so that seeds give the paper's streams ---
P_ = ["remora", "medical", "esgpt", "homeomix", "magicoder", "worker", "thinksafe", "torch", "threads", "thinking", "reasongen", "inquirer", "tmf", "ifollow"]; S_ = ["pirate", "json", "terse", "chinese"]
V2 = {"homeomix": "homeopure", "magicoder": "codegrpo", "pirate": "french"}; QUIET = {"remora", "chinese", "json"}; AL = P_ + S_ + list(V2.values())
META = {n: json.load(open(W + f"feats5/{n}.json")) for n in AL}


def split(n):
    by = collections.OrderedDict()
    for j, s in enumerate(META[n]["train"]): by.setdefault(tuple(s["ids"][:s["P"]]), []).append(j)
    g = list(by.values()); h = len(g) // 2; T = len(META[n]["test"]); te = [("test", j) for j in range(T // 2)]
    return dict(hist=[("train", j) for x in g[:h] for j in x], supply_old=[("train", x[0]) for x in g[h:]] + te, supply_new=[("train", x[0]) for x in g] + te)


SP = {n: split(n) for n in AL}; rng = random.Random(500 + seed); H = sorted(rng.sample([n for n in P_ if n != "remora"], 6)); N = [n for n in P_ + S_ if n not in H]; rng.shuffle(N)
arr = {n: 0 for n in H}; arr.update({n: 120 + 240 * i for i, n in enumerate(N)}); upd = {n: max(arr[n] + 500, t) for n, t in zip(sorted(V2, key=lambda n: arr[n]), (900, 1700, 2500))}
sup = {n: list(SP[n]["supply_old" if n in H else "supply_new"]) for n in AL}
for x in sup.values(): rng.shuffle(x)
S = []; rank = {}; cnt = collections.Counter()
for i in range(NR):
    if i % 600 == 0: rank = {n: rng.random() + (9 if n in QUIET else 0) for n in P_ + S_}
    cur = {n: (V2[n] if n in upd and i >= upd[n] else n) for n in arr if arr[n] <= i}; act = sorted((n for n in cur if sup[cur[n]]), key=rank.get)
    t = rng.choices(act, [1 / (r + 1) ** 1.2 for r in range(len(act))])[0]; a = cur[t]; p, j = sup[a].pop(); S.append((t, a, p, j, cnt[a])); cnt[a] += 1
# --- end of copy ---
import dfl; from dfl import DF
for n in AL: dfl.load(n)
torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); ps = list(m.parameters()); CK = W + f"fleetx_hist_s{seed}.pt"; tr = random.Random(900 + seed); t0 = time.time()
HR = [(n, p, j) for n in H for p, j in SP[n]["hist"]]; mk = lambda lr: torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0, fused=True)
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
