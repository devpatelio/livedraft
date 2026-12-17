"""knn.py <fold> <seed>: ceiling of a hidden-state-keyed memory, no training. At a block's anchor s the server knows token s and the target's
state at s-1. Look up the stored position j whose layer-33 state is nearest to state s-1 and whose next token is token s; propose the K
tokens that followed it. Compared and combined with the fold's pooled DFlash on held-out prompts.
Stores: own N = first N stored prompts of this adapter (N = 4, 16, 64, all); others = all other adapters' history; every = own all + others.
oracle = better of the two drafts at every position; gate = pick by expected length, the memory's calibrated on the fold's SEEN adapters only."""
import json, sys, time
from common import *
import torch.nn.functional as F, dfl; from dfl import DF, fetch
fold, seed = sys.argv[1], int(sys.argv[2]); K, H, NT = 7, dfl.H, int(os.environ.get("NT", 64)); OUT = out("knn"); t0 = time.time()
SEEN = HALF[int(fold[1])]
for n in ALL: dfl.load(n)
m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k{K}_s{seed}.pt", map_location="cuda").items()})
unit = lambda x: F.normalize(x.float(), dim=-1).bfloat16()
ST = {}


def store(n):
    """keys [T, H] (state j), nxt [T, K+1] tokens j+1..j+K+1 (-1 past the end), prompt number of each row; greedy or sampled answers alike"""
    J, ks, nx, pn, seen = dfl.META[n], [], [], [], {}
    for s in J["train"]:
        p = tuple(s["ids"][:s["P"]]); q = seen.setdefault(p, len(seen)); a, b = s["P"] - 2, s["L"] - 1
        f = torch.from_numpy(np.array(dfl.MM[n][s["off"] + a:s["off"] + b, 4 * H:]).view(np.int16)).cuda().view(torch.bfloat16); ks.append(unit(f))
        ids = torch.tensor(s["ids"] + [-1] * (K + 1)); nx.append(torch.stack([ids[a + 1 + d:b + 1 + d] for d in range(K + 1)], 1)); pn.append(torch.full((b - a,), q))
    return torch.cat(ks), torch.cat(nx).cuda(), torch.cat(pn).cuda()


for n in ALL: ST[n] = store(n)
print("stores", {n: len(v[0]) for n, v in ST.items()}, f"{torch.cuda.memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)


def look(key, tok, names, lim=None):
    """best similarity and the K proposed tokens for each query, over the stores `names`"""
    best = torch.full((len(key),), -1., device="cuda"); prop = torch.full((len(key), K), -2, device="cuda")
    for n in names:
        k, nx, pn = ST[n]; s = (key @ k.T).float(); ok = nx[:, 0][None] == tok[:, None]
        if lim: ok = ok & (pn < lim)[None]
        v, i = s.masked_fill(~ok, -1.).max(1); b = v > best; best = torch.where(b, v, best); prop[b] = nx[i[b], 1:]
    return best, prop


@torch.no_grad()
def one(n, j):
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); A, C = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            x, t = m.blocks([(ids, h, P)], [c[i:i + 64]], K); p, pr = F.linear(x.to(torch.bfloat16), m.U[0]).float().softmax(-1).max(-1)
            A.append(((pr == t) & (t >= 0)).long().cumprod(1).sum(1)); C.append(p.cumprod(1).sum(1))
    a = torch.cat(A); conf = torch.cat(C); s = torch.from_numpy(c).cuda(); idc = torch.cat([ids, torch.full((K + 1,), -1)]).cuda(); tg = torch.stack([idc[s + 1 + d] for d in range(K)], 1)
    key = unit(h[c - 1, 4 * H:].cuda().view(torch.bfloat16)); tok = idc[s]; r = {}
    for name, (ns, lim) in dict(own4=([n], 4), own16=([n], 16), own64=([n], 64), own=([n], None), others=([x for x in ALL if x != n], None), every=(ALL, None)).items():
        sim, pr = look(key, tok, ns, lim); r[name] = (sim.cpu().numpy(), ((pr == tg) & (tg >= 0)).long().cumprod(1).sum(1).cpu().numpy())
    return a.cpu().numpy(), conf.cpu().numpy(), r


D = {n: [one(n, j) for j in range(min(NT, len(dfl.META[n]["test"])))] for n in ALL}; print(f"scored {time.time() - t0:.0f}s", flush=True)
res = {"draft": {n: [tau_from_acc(x[0]) for x in D[n]] for n in ALL}}; info = {}
for name in ("own4", "own16", "own64", "own", "others", "every"):
    S = np.concatenate([x[2][name][0] for n in SEEN for x in D[n]]); L = np.concatenate([x[2][name][1] for n in SEEN for x in D[n]]); q = np.unique(np.quantile(S[S > -1], np.linspace(0, 1, 41))); bn = np.clip(np.searchsorted(q, S, "right"), 0, len(q))
    cal = np.maximum.accumulate(np.array([L[bn == b].mean() if (bn == b).any() else 0. for b in range(len(q) + 1)])); ex = lambda s: np.where(s > -1, cal[np.clip(np.searchsorted(q, s, "right"), 0, len(q))], 0)
    cd = np.concatenate([x[1] for n in SEEN for x in D[n]]); ad = np.concatenate([x[0] for n in SEEN for x in D[n]]); qc = np.quantile(cd, np.linspace(0, 1, 41)); bc = np.clip(np.searchsorted(qc, cd, "right"), 0, 41)
    cc = np.maximum.accumulate(np.array([ad[bc == b].mean() if (bc == b).any() else 0. for b in range(42)])); ed = lambda v: cc[np.clip(np.searchsorted(qc, v, "right"), 0, 41)]
    res[name + ":alone"] = {n: [tau_from_acc(x[2][name][1]) for x in D[n]] for n in ALL}; res[name + ":oracle"] = {n: [tau_from_acc(np.maximum(x[0], x[2][name][1])) for x in D[n]] for n in ALL}
    res[name + ":gate"] = {n: [tau_from_acc(np.where(ex(x[2][name][0]) > ed(x[1]), x[2][name][1], x[0])) for x in D[n]] for n in ALL}
U = [n for n in PUB if n not in SEEN]; T = {k: {n: float(tau(v[n])) for n in ALL} for k, v in res.items()}; json.dump(dict(fold=fold, seen=SEEN, tau=T), open(OUT + f"{fold}_s{seed}.json", "w"))
for k in res: g = lambda ns: 100 * (gmean(T[k][n] / T["draft"][n] for n in ns) - 1); print(f"[knn] {fold} {k:14s} vs pooled drafter: seen {g(SEEN):+6.1f} unseen-public {g(U):+6.1f} style {g(STY):+6.1f} | " + " ".join(f"{n[:6]}{100 * (T[k][n] / T['draft'][n] - 1):+.0f}" for n in U + STY), flush=True)
print(f"[knn] done {time.time() - t0:.0f}s")
