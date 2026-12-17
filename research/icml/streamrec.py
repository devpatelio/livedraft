"""streamrec.py <once|live> <seed>: recall in the changing fleet (fleet_stream.py), everything learned from the stream itself.
Each tenant's store starts empty (known tenants: their history) and grows with its own served answers. The pointer is refitted every 200 requests on
requests already served, and does nothing before the first refit. Every request is scored by the drafter alone and with recall (hidden-state and
suffix keys), so one run gives both.
GUARD=1: gradient clipping, and a refit goes live only if it beats the pointer in use and the drafter alone on held-out served rows; the unguarded
fit on the same rows is scored too, for diagnosis. KEY=pca<d>|rp<d>: smaller hidden keys, map from the history only. SHARE=1: one store for all
tenants. LAST=<n>: search only a tenant's latest n rows. FREEZE=<r>: no refit after request r. WAYS=<w>: a hash table on the
next token (4093 buckets per store) that keeps the latest w rows of each bucket. once: the drafter never changes. live: FleetSpec's updates, as in fleetx.py."""
import json, random, sys, time, collections
from common import *
import fleet_stream, torch.nn.functional as F, dfl, recall_lib as RL, pointer as PT; from dfl import DF, fetch
arm, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; K, NR, M, EV = 7, 3600, int(E("M", 4)), int(E("EV", 200)); TAG = E("TAG", ""); GUARD, KEY, SHARE, LAST, FREEZE, WAYS = int(E("GUARD", 0)), E("KEY", ""), int(E("SHARE", 0)), int(E("LAST", 0)) or None, int(E("FREEZE", 0)) or NR, int(E("WAYS", 0)) or None; OUT = out("streamrec"); S, H, N, HR, AL, upd = fleet_stream.build(seed, NR); t0 = time.time()
for n in AL: dfl.load(n)


def keymap():
    if not KEY: return None
    kind, d = KEY.rstrip("0123456789"), int(KEY.lstrip("acpr")); g = torch.Generator(device="cuda").manual_seed(0); X = []
    for x in random.Random(0).sample(HR, min(400, len(HR))): ids, h, P = fetch([x])[0]; X.append(h[P - 2:len(ids) - 1:4, 4 * RL.H:].cuda().view(torch.bfloat16).float())
    X = torch.cat(X); mu = X.mean(0); B = torch.linalg.eigh((X - mu).T @ (X - mu) / len(X))[1][:, -d:] if kind == "pca" else torch.linalg.qr(torch.randn(RL.H, d, device="cuda", generator=g))[0]
    print(f"  keys {KEY}: map from {len(X)} history rows", flush=True); return mu, B


torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); ps = list(m.parameters()); m.load_state_dict({k: v.float() for k, v in torch.load(W + f"fleetx_hist_s{seed}.pt", map_location="cuda").items()}); tr = random.Random(900 + seed)
opt = torch.optim.AdamW(ps, lr=3e-5, betas=(0.9, 0.95), weight_decay=0, fused=True); by = collections.defaultdict(list); PM = keymap(); ST = collections.defaultdict(lambda: RL.Store(K, pmap=PM, last=LAST, ways=WAYS)); sid = (lambda t: "*") if SHARE else (lambda t: t); pid = collections.Counter()
for x in HR: by[x[0]].append(x); ST[sid(x[0])].add(*fetch([x])[0], 0)
HOW = ("hid", "sfx"); P_ = {h: None for h in HOW}; buf = {h: collections.deque(maxlen=800) for h in HOW}; res, guard = [], []; acc = lambda p, t: ((p == t) & (t >= 0)).long().cumprod(1).sum(1).cpu().numpy(); steps = 0


@torch.no_grad()
def serve(t, x):
    ids, h, P = fetch([x])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2); Z = ST[sid(t)]; key = Z.enc(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda()
    q = {w: (Z.top(key, tok, prev, w, M) if Z.n else None) for w in HOW}; o = dict(lp1=[], t1=[], lpt=[], tg=[]); lc = {w: [] for w in HOW}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            a, g = m.blocks([(ids, h, P)], [c[i:i + 64]], K); lp = F.linear(a.to(torch.bfloat16), m.U[0]).float().log_softmax(-1); u, v = lp.max(-1); o["lp1"].append(u); o["t1"].append(v); o["tg"].append(g); o["lpt"].append(lp.gather(2, g.clamp(min=0)[..., None])[..., 0])
            for w in HOW:
                if q[w]: lc[w].append(lp.gather(2, q[w][1][i:i + 64].clamp(min=0).transpose(1, 2)).transpose(1, 2))
    d = {k: torch.cat(v) for k, v in o.items()}; r = [tau_from_acc(acc(d["t1"], d["tg"]))]
    for w in HOW:
        if not q[w]: r.append(r[0]); continue
        lpc = torch.cat(lc[w]); sc, tk = q[w]; f, ok = PT.feats(d["lp1"], d["t1"], lpc, sc, torch.full_like(sc, float(w == "sfx")), tk); z = np.sort(np.random.choice(len(c), min(64, len(c)), replace=False)); z = torch.from_numpy(z).cuda()
        buf[w].append({k: v[z] for k, v in dict(x=f, ok=ok, tk=tk, lpc=lpc, lpt=d["lpt"], tg=d["tg"], t1=d["t1"], lp1=d["lp1"]).items()}); r.append(r[0] if P_[w] is None else tau_from_acc(acc(P_[w].choose(f, ok, tk, d["lp1"], d["t1"], lpc), d["tg"])))
    return [int(v) for p in r for v in p], (ids, h, P)


for i in range(0, NR, 8):
    new, done = [], []
    for t, a, p, j, c in S[i:i + 8]: r, sq = serve(t, (a, p, j)); res.append([t, a, i, c, *r]); new.append((a, p, j)); done.append((t, sq))
    for (t, sq), x in zip(done, new): ST[sid(t)].add(*sq, 0); by[t].append(x)
    if arm == "live": ks = list(by); step(m, opt, ps, new + [tr.choice(by[k]) for k in tr.choices(ks, k=32 - len(new))], K); steps += 1
    if (i + 8) % EV == 0:
        for w in HOW if i + 8 <= FREEZE else ():
            cat = lambda bs: {k: torch.cat([b[k] for b in bs]) for k in bs[0]}; bs = list(buf[w])
            if not GUARD: 
                P_[w], l = PT.fit(cat(bs), steps=1500, seed=seed); c_ = cat(bs); v_ = PT.alen(P_[w], c_, c_["t1"], c_["lp1"]); n_ = PT.alen(None, c_, c_["t1"], c_["lp1"]); print(f"    refit {w} loss {l:.3f} fit rows: none {n_:.3f} new {v_:.3f}", flush=True)
                if v_ < n_: torch.save(dict(sd=P_[w].state_dict(), data={k: x.cpu() for k, x in c_.items()}, req=i + 8, key=w, loss=l), OUT + f"badfit_{arm}{TAG}_s{seed}_{w}_{i + 8}.pt")
                continue
            ho = cat(bs[::8]); tr_ = cat([b for q, b in enumerate(bs) if q % 8]); new, l = PT.fit(tr_, steps=1500, seed=seed, clip=1.); raw, lr_ = PT.fit(tr_, steps=1500, seed=seed); sc = [PT.alen(p, ho, ho["t1"], ho["lp1"]) for p in (None, P_[w] or None, new, raw)]
            guard.append([i + 8, w, l, lr_, *sc]); best = max((sc[0], 0), (sc[1], 1), (sc[2], 2))[1]; P_[w] = (None, P_[w], new)[best]; print(f"    refit {w} loss {l:.3f} unguarded {lr_:.3f} | held-out none {sc[0]:.3f} old {sc[1]:.3f} new {sc[2]:.3f} unguarded {sc[3]:.3f} -> {('none', 'old', 'new')[best]}", flush=True)
        z = res[-EV:]; print(f"  {arm} s{seed} req {i + 8} drafter {tau([r[4:6] for r in z]):.3f} hid {tau([r[6:8] for r in z]):.3f} sfx {tau([r[8:10] for r in z]):.3f} rows {sum(s.n for s in ST.values())} {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)
torch.save({w: p.state_dict() for w, p in P_.items() if p}, OUT + f"{arm}{TAG}_s{seed}.ptr.pt"); torch.save(PM, OUT + f"{arm}{TAG}_s{seed}.map.pt"); json.dump(dict(arm=arm, seed=seed, H=H, N=N, upd=upd, stream=res, steps=steps, guard=guard, conf=dict(GUARD=GUARD, KEY=KEY, SHARE=SHARE, LAST=LAST, FREEZE=FREEZE, WAYS=WAYS, M=M), rows=sum(s.n for s in ST.values())), open(OUT + f"{arm}{TAG}_s{seed}.json", "w")); g = lambda c, f: tau([r[c:c + 2] for r in res if f(r)])
for nm, f in dict(all=lambda r: 1, known=lambda r: r[0] in H, arrivals=lambda r: r[0] in N, first25=lambda r: r[0] in N and r[3] < 25).items(): a = g(4, f); print(f"[streamrec] {arm}{TAG} s{seed} {nm:9s} drafter {a:.3f} | hid {g(6, f):.3f} ({100 * (g(6, f) / a - 1):+.1f}%) | sfx {g(8, f):.3f} ({100 * (g(8, f) / a - 1):+.1f}%)", flush=True)
