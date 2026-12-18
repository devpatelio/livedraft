"""lattice_sim.py <fold> [NT]: static draft trees from DFlash's per-position distributions (one drafter pass; every node is a top-r token at its
position, as Medusa builds trees from per-position heads), with and without one recalled branch, against the chain. The tree is fixed for all requests:
nodes picked greedily by the expected acceptance of their path (product of per-position rank hit rates, estimated on even prompts, scored on odd
ones). A step accepts the longest path whose tokens all match the target. Reports tau and nodes verified per step."""
import itertools, json, sys, time
from common import *
import torch.nn.functional as F, dfl, recall_lib as RL; from dfl import DF, load, fetch
fold = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 48; K, TOP = int(os.environ.get("K", 7)), 4; t0 = time.time(); OUT = out("lattice")
m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k7_s0.pt", map_location="cuda").items()})
pf = torch.load(ICML + "serve/ptr_d64_s0.pt", map_location="cuda", weights_only=True); PM = (pf["mean"].float(), pf["basis"].float()); ST = {}
for n in ALL:
    ST[n] = RL.Store(7, pmap=PM); seen = {}
    for j, s in enumerate(load(n)["train"]): ST[n].add(*fetch([(n, "train", j)])[0], seen.setdefault(tuple(s["ids"][:s["P"]]), len(seen)))
B = []


@torch.no_grad()
def run(n, j, q):
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2)
    key = ST[n].enc(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda()
    rk = ST[n].top(key, tok, prev, "hid", 1)[1][:, 0]; rk = F.pad(rk, (0, K - rk.shape[1]), value=-1) if rk.shape[1] < K else rk[:, :K]; TT, TG, LP = [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64): x, t = m.blocks([(ids, h, P)], [c[i:i + 64]], K); tk = F.linear(x.to(torch.bfloat16), m.U[0]).float().log_softmax(-1).topk(TOP, -1); TT.append(tk.indices); LP.append(tk.values); TG.append(t)
    tt, tg, lp = torch.cat(TT), torch.cat(TG), torch.cat(LP); hit = (tt == tg[..., None]) & (tg[..., None] >= 0)        # [n, K, TOP]: rank r at position j is the target token
    B.append(dict(hit=hit.cpu(), lp=lp.half().cpu(), rec=((rk == tg) & (tg >= 0)).cpu(), n=len(c), q=q))


q = 0
for n in ALL:
    for j in range(min(NT, len(load(n)["test"]))): run(n, j, q); q += 1
fitb, test = [b for b in B if b["q"] % 2 == 0], [b for b in B if b["q"] % 2]
H = torch.cat([b["hit"] for b in fitb]).float().mean(0)                            # [K, TOP] marginal rank hit rates
print(f"{sum(b['n'] for b in B)} blocks {time.time() - t0:.0f}s; rank hit rates by position:\n" + "\n".join(" ".join(f"{v:.3f}" for v in H[j]) for j in range(K)), flush=True)


def greedy(N):
    """the N paths (tuples of ranks) of highest expected acceptance; prefix-closed since the products fall along a path"""
    best, frontier = [], [((r,), float(H[0, r])) for r in range(TOP)]
    while len(best) < N and frontier:
        frontier.sort(key=lambda x: -x[1]); p, v = frontier.pop(0); best.append(p)
        if len(p) < K: frontier += [(p + (r,), v * float(H[len(p), r])) for r in range(TOP)]
    return best


def accept(hit, nodes, rec=None):
    """longest accepted path per block: a node is accepted if every rank on its path hit"""
    a = torch.zeros(hit.shape[0], dtype=torch.long)
    for p in nodes:
        ok = torch.ones(hit.shape[0], dtype=torch.bool)
        for j, r in enumerate(p): ok &= hit[:, j, r]
        a = torch.where(ok, torch.clamp(a, min=len(p)), a)
    if rec is not None: a = torch.maximum(a, rec.long().cumprod(-1).sum(-1))
    return a


def tau_of(nodes, with_rec):
    tot = steps = 0
    for b in test:
        acc = accept(b["hit"], nodes, b["rec"] if with_rec else None).numpy(); p = 0
        while p < b["n"]: p += min(int(acc[p]) + 1, b["n"] - p); steps += 1
        tot += b["n"]
    return tot / steps


chain = [tuple([0] * (i + 1)) for i in range(K)]; base = tau_of(chain, False); res = {}
for nm, nodes in [("chain", chain)] + [(f"greedy tree {N} nodes", greedy(N)) for N in (8, 12, 16, 24, 32, 48, 64)]:
    for wr in (False, True):
        t = tau_of(nodes, wr); res[f"{nm}{' + recall' if wr else ''}"] = (t, len(nodes) + (K if wr else 0))
        print(f"[lattice] {fold} K{K} {nm + (' + recall branch' if wr else ''):40s} nodes {len(nodes) + (K if wr else 0):3d}  tau {t:.3f} ({100 * (t / base - 1):+5.1f}%)", flush=True)
# dynamic trees: candidate paths with at most two ranks off the top (prefix-closed), scored per block by the drafter's own log-probabilities
paths = sorted({p[:d] for p in itertools.product(range(TOP), repeat=K) if sum(r > 0 for r in p) <= 2 for d in range(1, K + 1)}, key=len)
L = torch.tensor([list(p) + [0] * (K - len(p)) for p in paths]); D = torch.tensor([len(p) for p in paths]); on = torch.arange(K)[None] < D[:, None]      # [Np, K]
print(f"{len(paths)} candidate paths", flush=True)


def path_stats(b):
    """per block and path: summed log-probability, and accepted (all ranks on it hit)"""
    hit, lp = b["hit"].cuda(), b["lp"].cuda().float(); Lc, onc = L.cuda(), on.cuda(); jj = torch.arange(K, device="cuda")[None].expand_as(Lc)
    h = hit[:, jj, Lc]; v = lp[:, jj, Lc]                    # [n, Np, K]
    return (v * onc).sum(-1), (h | ~onc).all(-1)


def tau_dyn(N, glob=False, with_rec=False):
    tot = steps = 0; Dc = D.cuda()
    for b in test:
        sc, ok = path_stats(b)
        if glob:          # one budget for a batch of 64 consecutive blocks: requests with surer drafts get more nodes
            keep = torch.zeros_like(ok)
            for i in range(0, len(sc), 64):
                s_ = sc[i:i + 64].flatten(); top = s_.topk(min(N * len(sc[i:i + 64]), len(s_))).indices; k_ = torch.zeros_like(s_, dtype=torch.bool); k_[top] = True; keep[i:i + 64] = k_.view(-1, len(paths))
        else:
            keep = torch.zeros_like(ok); keep.scatter_(1, sc.topk(N, 1).indices, True)
        acc = torch.where(keep & ok, Dc[None], 0).max(1).values.cpu()
        if with_rec: acc = torch.maximum(acc, b["rec"].long().cumprod(-1).sum(-1))
        acc = acc.numpy(); p = 0
        while p < b["n"]: p += min(int(acc[p]) + 1, b["n"] - p); steps += 1
        tot += b["n"]
    return tot / steps


for N in (8, 12, 16, 24, 32, 48, 64):
    for glob in (False, True):
        for wr in (False, True):
            t = tau_dyn(N, glob, wr); nm = f"dynamic tree {N} nodes{' (batch budget)' if glob else ''}{' + recall branch' if wr else ''}"; res[nm] = (t, N + (K if wr else 0))
            print(f"[lattice] {fold} K{K} {nm:40s} nodes {N + (K if wr else 0):3d}  tau {t:.3f} ({100 * (t / base - 1):+5.1f}%)", flush=True)
json.dump(res, open(OUT + f"{fold}_K{K}_nt{NT}.json", "w"))
