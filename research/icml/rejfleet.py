"""rejfleet.py <sel> <seed>: rejection-targeted live training of the shared drafter LoRA, in simulation (changing fleet, or COND= the steady fleet).
Same stream, start (history-trained DFlash) and batches as lorafleet.py shared (8 newest requests + 24 replayed per 8 requests, rank-32 LoRA, LR 1e-3).
What differs is WHERE in each example the 32 training blocks start. While a request is served we record what the server can see: the drafts that
were actually made (block starts p, p + a_p + 1, ...) and how many tokens of each were accepted (a_p). sel:
  uniform  32 random block starts, as now (the baseline; equals lorafleet shared)
  rej      starts drawn from the drafts that were made, with weight (K - a): rejected early = more weight; fully accepted drafts never
  span     starts drawn uniformly from every position whose block covers a rejected token (p .. p + a for each rejected draft)
  mix      half uniform, half rej
History rows (never served) are uniform in every arm. EVERY=n trains one batch in n (n x less trainer compute). MBLK: blocks per example (32).
TGT=all (LoRA on every linear map) | qo (q_proj and o_proj only: the context keys and values need no backward). Logs trainer GPU seconds."""
import collections, json, random, sys, time
from common import *
import torch.nn as nn, torch.nn.functional as F, fleet_stream, dfl; from dfl import DF, fetch
sel, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get
K, BS, LR, RK, EVERY, MB, COND, TGT = 7, 32, float(E("LR", 1e-3)), int(E("RK", 32)), int(E("EVERY", 1)), int(E("MBLK", 32)), E("COND"), E("TGT", "all")
S, H, N, HR, AL, upd = fleet_stream.steady(seed, COND) if COND else fleet_stream.build(seed, 3600); S = S[:int(E("NR", 10 ** 9))]; NR = len(S); t0 = time.time()
KD = E("KD", "")      # "" hard cross-entropy | soft: cross-entropy to the target's top-16 distribution | mix: half each
TAG = (f"kd{KD}_" if KD else "") + f"{sel}_e{EVERY}_m{MB}_{TGT}_lr{LR:g}" + (f"_u{COND}" if COND else "") + f"_s{seed}"; OUT = out("rejfleet")
for n in AL: dfl.load(n)
torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(W + f"fleetx_hist_s{seed}.pt", map_location="cuda").items()}); m.requires_grad_(False)
tr, rng = random.Random(900 + seed), np.random.default_rng(seed)


class Lo(nn.Module):
    def __init__(s, base): super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8); s.B = nn.Parameter(torch.zeros(base.out_features, RK, device="cuda"))
    def forward(s, x): return s.base(x) + (x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)


PS = []
for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
    for n, c in list(par.named_children()):
        if isinstance(c, nn.Linear) and (TGT == "all" or n in ("q_proj", "o_proj")): b = Lo(c); setattr(par, n, b); PS += [b.A, b.B]
opt = torch.optim.AdamW(PS, lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
OBS = {}      # row -> (draft starts, accepted) as the server saw them


def observe(acc):
    p, st, ac = 0, [], []
    while p < len(acc): a = int(acc[p]); st.append(p); ac.append(a); p += min(a + 1, len(acc) - p)
    return np.array(st), np.array(ac)


def starts_for(row, P, L):
    c = np.arange(P - 1, L - 1); M = min(MB, len(c)); uni = lambda k: rng.choice(c, k, replace=False)
    if sel == "uniform" or row not in OBS: return np.sort(uni(M))
    st, ac = OBS[row]; bad = ac < np.minimum(K, L - P - st)      # rejected inside the answer (not cut by its end)
    if not bad.any(): return np.sort(uni(M))
    if sel in ("rej", "mix"):
        k = M if sel == "rej" else M // 2; w = (K - ac[bad]).astype(float); cand = P - 1 + st[bad]; k = min(k, len(cand))
        pick = rng.choice(cand, k, replace=False, p=w / w.sum())
        if sel == "mix": rest = np.setdiff1d(c, pick); pick = np.concatenate([pick, rng.choice(rest, min(M - k, len(rest)), replace=False)])
        return np.sort(pick)
    cover = np.unique(np.concatenate([np.arange(P - 1 + s, P - 1 + s + a + 1) for s, a in zip(st[bad], ac[bad])])); cover = cover[cover < L - 1]
    return np.sort(rng.choice(cover, min(M, len(cover)), replace=False))


SOFT = {}


def soft(a):
    if a not in SOFT: SOFT[a] = (np.load(W + f"soft16/{a}_i.npy", mmap_mode="r"), np.load(W + f"soft16/{a}_p.npy", mmap_mode="r"))
    return SOFT[a]


def loss(seqs, starts, rows=None):
    x, t = m.blocks(seqs, starts, K); w = torch.exp(-torch.arange(K, device="cuda") / 4.).expand(t.shape); v = t >= 0
    lp = F.linear(x[v].to(torch.bfloat16), m.U[0]).float().log_softmax(-1); ce = -lp.gather(1, t[v][:, None])[:, 0]
    if KD and rows is not None:
        I, Pq = [], []
        for (a, p, j), (ids, _, P), st in zip(rows, seqs, starts):
            off = dfl.load(a)[p][j]["off"]; L = len(ids); tp = np.minimum(st[:, None] + 1 + np.arange(K), L - 1) + off; si, sp = soft(a); I.append(np.asarray(si[tp])); Pq.append(np.asarray(sp[tp]))
        # blocks() keeps blocks in (sequence, start) order, as here
        I = torch.from_numpy(np.concatenate(I)).cuda().long()[v]; q = torch.from_numpy(np.concatenate(Pq).astype(np.float32)).cuda()[v].softmax(-1)
        sce = -(q * lp.gather(1, I)).sum(-1); ce = sce if KD == "soft" else 0.5 * (ce + sce)
    return (ce * w[v]).sum(), float(w[v].sum())


TT = [0.]


def train(rows):
    torch.cuda.synchronize(); a0 = time.perf_counter(); opt.zero_grad(set_to_none=True); tot = n = 0.
    items = sorted(zip(rows, fetch(rows)), key=lambda z: len(z[1][0]))
    for i in range(0, len(items), 8):
        g = items[i:i + 8]; st = [starts_for(r, s[2], len(s[0])) for r, s in g]
        with torch.autocast("cuda", dtype=torch.bfloat16): l, c = loss([s for _, s in g], st, [r for r, _ in g])
        l.backward(); tot += float(l.detach()); n += c
    torch._foreach_div_([p.grad for p in PS], n); torch.nn.utils.clip_grad_norm_(PS, 1., foreach=True); opt.step(); torch.cuda.synchronize(); TT[0] += time.perf_counter() - a0; return tot / n


rows = collections.defaultdict(list); res = []; cur = {}; l = 0.; steps = 0
for x in HR: rows[x[0]].append(x)
for i in range(0, NR, 8):
    new = []
    for t, a, p, j, c in S[i:i + 8]:
        if cur.get(t, t) != a: rows.pop(cur.get(t, t), None)
        cur[t] = a
        with torch.autocast("cuda", dtype=torch.bfloat16): acc = m.acc(fetch([(a, p, j)])[0], K)
        res.append([t, a, i, c, *[int(v) for v in tau_from_acc(acc)]]); OBS[(a, p, j)] = observe(acc); rows[a].append((a, p, j)); new.append((a, p, j))
    if (i // 8) % EVERY == 0:
        ks = list(rows); l = train(new + [tr.choice(rows[k]) for k in tr.choices(ks, k=BS - len(new))]); steps += 1
    if i % 400 == 0: print(f"  {TAG} req {i} loss {l:.3f} steps {steps} train {TT[0]:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)
json.dump(dict(sel=sel, every=EVERY, mblk=MB, tgt=TGT, lr=LR, seed=seed, H=H, N=N, stream=res, steps=steps, train_s=TT[0]), open(OUT + TAG + ".json", "w")); f = lambda g: tau([r[4:] for r in res if g(r)])
print(f"[rejfleet] {TAG} all {f(lambda r: 1):.4f} known {f(lambda r: r[0] in H):.4f} arrivals {f(lambda r: r[0] in N):.4f} last third {f(lambda r: r[2] >= 2 * NR // 3):.4f} steps {steps} train {TT[0]:.0f}s ({TT[0] / max(steps, 1):.3f} s/step) {time.time() - t0:.0f}s", flush=True)
