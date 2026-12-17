"""point.py <fold> <seed>: pointer over recalled continuations on the fold's frozen pooled DFlash. The pointer is fitted ONLY on held-out prompts of the
fold's SEEN adapters (each recalling from its own training answers, store of 4/16/64/all prompts); unseen adapters are scored with their own store.
Keys: hid (target hidden state), sfx (token suffix), both. M continuations per key."""
import json, sys, time
from common import *
import torch.nn.functional as F, dfl, recall_lib as RL, pointer as PT; from dfl import DF, load, fetch
fold, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; K, NT, M = 7, int(E("NT", 96)), int(E("M", 4)); CK = E("CK", f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k7_s{seed}.pt"); tag = f"{fold}{E('TAG', '')}_m{M}_s{seed}"; OUT = out("point"); t0 = time.time()
SEEN = HALF[int(fold[1])]; U = [n for n in PUB if n not in SEEN]; LIMS = {"4": 4, "16": 16, "64": 64, "all": None}; m = DF.make()
if CK != "public": m.load_state_dict({k: v.float() for k, v in torch.load(CK, map_location="cuda").items()})
ST = {}
for n in ALL:
    J = load(n); ST[n] = RL.Store(K); seen = {}
    for j, s in enumerate(J["train"]): ST[n].add(*fetch([(n, "train", j)])[0], seen.setdefault(tuple(s["ids"][:s["P"]]), len(seen)))
wrong = lambda n: PUB[(PUB.index(n) + 5) % 16] if n in PUB else STY[(STY.index(n) + 2) % 5]


@torch.no_grad()
def run(n, j, conds):
    """drafter outputs of one request and, per condition (source adapter, store limit), M hid + M sfx continuations with the drafter's log-probs of them"""
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2); key = RL.unit(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda(); R = []
    for a, lim in conds:
        q = [ST[a].top(key, tok, prev, how, M, lim) for how in ("hid", "sfx")]; R.append((torch.cat([q[0][0], q[1][0]], 1), torch.cat([q[0][1], q[1][1]], 1)))
    o = dict(lp1=[], t1=[], lpt=[], tg=[]); lc = [[] for _ in conds]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            x, t = m.blocks([(ids, h, P)], [c[i:i + 64]], K); lp = F.linear(x.to(torch.bfloat16), m.U[0]).float().log_softmax(-1); a, b = lp.max(-1)
            o["lp1"].append(a); o["t1"].append(b); o["tg"].append(t); o["lpt"].append(lp.gather(2, t.clamp(min=0)[..., None])[..., 0])
            for z, (_, tk) in enumerate(R): lc[z].append(lp.gather(2, tk[i:i + 64].clamp(min=0).transpose(1, 2)).transpose(1, 2))
    return {k: torch.cat(v) for k, v in o.items()}, [(sc, tk, torch.cat(l)) for (sc, tk), l in zip(R, lc)]


def pack(d, r, keys):
    sc, tk, lpc = r; kind = torch.arange(2 * M, device="cuda")[None].expand(len(sc), -1) >= M; tk = tk.clone()
    if keys == "hid": tk[:, M:] = -1; sc = torch.where(kind, -1., sc)
    if keys == "sfx": tk[:, :M] = -1; sc = torch.where(kind, sc, -1.)
    x, ok = PT.feats(d["lp1"], d["t1"], lpc, sc, kind, tk); return dict(x=x, ok=ok, tk=tk, lpc=lpc, lpt=d["lpt"], tg=d["tg"])


NN = lambda n: range(min(NT, len(load(n)["test"]))); CF = lambda n: [(n, l) for l in LIMS.values()] + [(wrong(n), None)]; CN = list(LIMS) + ["wrong"]
D = {n: [run(n, j, CF(n)) for j in NN(n)] for n in ALL}; print(f"scored {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True); acc = lambda p, d: ((p == d["tg"]) & (d["tg"] >= 0)).long().cumprod(1).sum(1).cpu().numpy()
T = {"draft": {n: [[int(v) for v in tau_from_acc(acc(d["t1"], d))] for d, _ in D[n]] for n in ALL}}; W_ = {}
for keys in ("hid", "sfx", "both"):
    tr = [pack(d, r[z], keys) for n in SEEN for d, r in D[n] for z in range(len(LIMS))]; data = {k: torch.cat([x[k] for x in tr]) for k in tr[0]}; pm, l = PT.fit(data, seed=seed); W_[keys] = {k: v.cpu() for k, v in pm.state_dict().items()}; del tr, data
    for z, cn in enumerate(CN):
        T[f"{keys}:{cn}"] = {n: [[int(v) for v in tau_from_acc(acc(pm.choose(*[p[k] for k in ("x", "ok", "tk")], d["lp1"], d["t1"], p["lpc"]), d))] for d, r in D[n] for p in [pack(d, r[z], keys)]] for n in ALL}
    print(f"  {keys} fitted, loss {l:.4f} {time.time() - t0:.0f}s", flush=True)
json.dump(dict(fold=fold, seen=SEEN, res=T, ck=CK), open(OUT + tag + ".json", "w")); torch.save(W_, OUT + tag + ".pt")
for k in T: g = lambda ns: 100 * (gmean(tau(T[k][n]) / tau(T["draft"][n]) for n in ns) - 1); print(f"[point] {tag} {k:10s} vs drafter: seen(fit) {g(SEEN):+6.2f} unseen-public {g(U):+6.2f} style {g(STY):+6.2f} | " + " ".join(f"{n[:6]}{100 * (tau(T[k][n]) / tau(T['draft'][n]) - 1):+.1f}" for n in U + STY), flush=True)
print(f"[point] done {time.time() - t0:.0f}s")
