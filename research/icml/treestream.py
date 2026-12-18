"""treestream.py <once|live> <seed>: headroom of verifying the drafter's chain and recalled chains together, in the changing fleet with stores learned
from the stream itself (as streamrec.py / E5: each tenant's store starts with its history and grows with its own served answers; prompts never repeat).
Keys: 64-d PCA of the target state, map from the history. Every request is scored by: the drafter alone; trees with the best hidden-key branch, the best
suffix branch, both, and all 2M branches. Also counts verified tokens. live: the drafter keeps training as lorafleet.py shared (rank-32 LoRA, LR 1e-3)."""
import json, random, sys, time, collections
from common import *
import fleet_stream, torch.nn as nn, torch.nn.functional as F, dfl, recall_lib as RL; from dfl import DF, fetch, micro
arm, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; K, NR, M = 7, int(E("NR", 3600)), 4; OUT = out("treestream"); S, H, N, HR, AL, upd = fleet_stream.build(seed, NR); t0 = time.time()
for n in AL: dfl.load(n)
X = []
for x in random.Random(0).sample(HR, min(400, len(HR))): ids, h, P = fetch([x])[0]; X.append(h[P - 2:len(ids) - 1:4, 4 * RL.H:].cuda().view(torch.bfloat16).float())
X = torch.cat(X); mu = X.mean(0); PM = (mu, torch.linalg.eigh((X - mu).T @ (X - mu) / len(X))[1][:, -64:]); del X
torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(W + f"fleetx_hist_s{seed}.pt", map_location="cuda").items()}); m.requires_grad_(False); tr = random.Random(900 + seed)


class Lo(nn.Module):
    def __init__(s, base): super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(32, base.in_features, device="cuda") / 32 ** 0.5 / 8); s.B = nn.Parameter(torch.zeros(base.out_features, 32, device="cuda"))
    def forward(s, x): return s.base(x) + (x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)


PS = []
if arm == "live":
    for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
        for n, c in list(par.named_children()):
            if isinstance(c, nn.Linear): b = Lo(c); setattr(par, n, b); PS += [b.A, b.B]
    opt = torch.optim.AdamW(PS, lr=1e-3, betas=(0.9, 0.95), weight_decay=0, fused=True)
ST = collections.defaultdict(lambda: RL.Store(K, pmap=PM)); by = collections.defaultdict(list)
for x in HR: by[x[0]].append(x); ST[x[0]].add(*fetch([x])[0], 0)
POL = ["drafter", "tree hid1", "tree sfx1", "tree hid1+sfx1", "tree all", "dyn 8", "dyn 16", "dyn 8 + hid1", "dyn 16 + hid1"]
import itertools
TOP = 4; paths = sorted({p[:d] for p in itertools.product(range(TOP), repeat=K) if sum(r > 0 for r in p) <= 2 for d in range(1, K + 1)}, key=len)
LP_ = torch.tensor([list(p) + [0] * (K - len(p)) for p in paths], device="cuda"); DP_ = torch.tensor([len(p) for p in paths], device="cuda"); ON_ = torch.arange(K, device="cuda")[None] < DP_[:, None]; JJ_ = torch.arange(K, device="cuda")[None].expand_as(LP_)


def dyn(tt, lp, tg, N):
    """accepted length of the N best paths per block (by the drafter's log-probabilities), from its per-position top-4"""
    hit = (tt == tg[..., None]) & (tg[..., None] >= 0); sc = (lp[:, JJ_, LP_] * ON_).sum(-1); ok = (hit[:, JJ_, LP_] | ~ON_).all(-1)
    keep = torch.zeros_like(ok); keep.scatter_(1, sc.topk(N, 1).indices, True); return torch.where(keep & ok, DP_[None], 0).max(1).values


def walk(acc, cost):
    p, steps, ver, n = 0, 0, 0, len(acc)
    while p < n: ver += int(cost[p]); p += min(int(acc[p]) + 1, n - p); steps += 1
    return [n, steps, ver]


@torch.no_grad()
def serve(t, x):
    ids, h, P = fetch([x])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2); Z = ST[t]
    key = Z.enc(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda()
    TT, LQ, TG = [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64): a, g = m.blocks([(ids, h, P)], [c[i:i + 64]], K); tk = F.linear(a.to(torch.bfloat16), m.U[0]).float().log_softmax(-1).topk(TOP, -1); TT.append(tk.indices); LQ.append(tk.values); TG.append(g)
    tt, lq, tg = torch.cat(TT), torch.cat(LQ), torch.cat(TG); t1 = tt[..., 0]; d8, d16 = dyn(tt, lq, tg, 8), dyn(tt, lq, tg, 16); ok = tg >= 0; run = lambda d: ((d == tg) & ok).long().cumprod(-1).sum(-1); a_d = run(t1); base = torch.full_like(a_d, K + 1)
    if not Z.n: return sum([walk(a.cpu().numpy(), q.cpu().numpy()) for a, q in [(a_d, base)] * 5 + [(d8, base + 1), (d16, base + 9), (d8, base + 1), (d16, base + 9)]], []), (ids, h, P)
    tk = torch.cat([Z.top(key, tok, prev, w, M)[1] for w in ("hid", "sfx")], 1); a_r = torch.stack([run(tk[:, b]) for b in range(2 * M)], 1)
    ex = torch.where(tk[..., 0] >= 0, K - (tk == t1[:, None]).long().cumprod(-1).sum(-1), 0)
    pol = [(a_d, base), (torch.maximum(a_d, a_r[:, 0]), base + ex[:, 0]), (torch.maximum(a_d, a_r[:, M]), base + ex[:, M]),
           (torch.maximum(a_d, torch.maximum(a_r[:, 0], a_r[:, M])), base + ex[:, 0] + ex[:, M]), (torch.maximum(a_d, a_r.max(1).values), base + ex.sum(1)),
           (d8, base + 1), (d16, base + 9), (torch.maximum(d8, a_r[:, 0]), base + 1 + K), (torch.maximum(d16, a_r[:, 0]), base + 9 + K)]
    return sum([walk(a.cpu().numpy(), q.cpu().numpy()) for a, q in pol], []), (ids, h, P)


def train(rows):
    opt.zero_grad(set_to_none=True); n = 0.
    for g in micro(fetch(rows), 8):
        with torch.autocast("cuda", dtype=torch.bfloat16): l, cnt = m.loss(g, K)
        l.backward(); n += cnt
    torch._foreach_div_([p.grad for p in PS], n); torch.nn.utils.clip_grad_norm_(PS, 1., foreach=True); opt.step()


res = []
for i in range(0, NR, 8):
    new, done = [], []
    for t, a, p, j, c in S[i:i + 8]: r, sq = serve(t, (a, p, j)); res.append([t, a, i, c, *r]); new.append((a, p, j)); done.append((t, sq))
    for (t, sq), x in zip(done, new): ST[t].add(*sq, 0); by[t].append(x)
    if arm == "live": ks = list(by); train(new + [tr.choice(by[k]) for k in tr.choices(ks, k=32 - len(new))])
    if i % 800 == 0: print(f"  {arm} s{seed} req {i} {time.time() - t0:.0f}s", flush=True)
json.dump(dict(arm=arm, seed=seed, H=H, N=N, pol=POL, stream=res), open(OUT + f"{arm}_s{seed}" + (f"_n{NR}" if NR < 3600 else "") + ".json", "w"))
g = lambda k, f: sum(r[4 + 3 * k] for r in res if f(r)) / max(sum(r[5 + 3 * k] for r in res if f(r)), 1); v = lambda k: sum(r[6 + 3 * k] for r in res) / sum(r[4 + 3 * k] for r in res)
pc = lambda k, f: 100 * (g(k, f) / g(0, f) - 1) if g(0, f) else float("nan")
for k, nm in enumerate(POL):
    print(f"[treestream] {arm} s{seed} {nm:15s} tau all {g(k, lambda r: 1):.3f} ({pc(k, lambda r: 1):+5.1f}%) arrivals ({pc(k, lambda r: r[0] in N):+5.1f}%) known ({pc(k, lambda r: r[0] in H):+5.1f}%) | verified per output token {v(k):.2f}", flush=True)
