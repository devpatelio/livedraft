"""lorafleet.py <arm> <seed>: one shared LoRA on the drafter, one per adapter, or both, all trained live in the changing fleet (fleet_stream.py).
Every arm starts from the same history-trained DFlash, sees the same rows in the same order (8 newest requests + 24 replayed equally over the adapters
now in use, per 8 requests) and runs the same forward and backward passes; only what the gradient may change differs. Rank-32 LoRA on every linear map.
shared  one LoRA                                  own   a LoRA per adapter, zero at arrival, trained on its own rows
both    shared + per-adapter LoRA, trained together
A per-adapter LoRA steps only when the batch holds rows of its adapter; its gradient is averaged and clipped over those rows. LR from the environment; STOP=n freezes the LoRA after n requests (adapt, then freeze);
EVERY=n trains on one batch in n; BURST=n runs the same batches late, together, every n requests.
COND=x uses the fleet that keeps its incumbents (fleet_stream.steady); STOP=0 is the drafter trained once."""
import collections, json, random, sys, time
from common import *
import torch.nn as nn, fleet_stream, dfl; from dfl import DF, fetch, micro
arm, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; K, NR, BS, LR, RK, STOP = 7, int(E("NR", 3600)), 32, float(E("LR", 1e-3)), int(E("RK", 32)), int(E("STOP", 10 ** 9)); ARRIVE = int(E("ARRIVE", 0));   # ARRIVE=n: adapt only during the n requests after each event (an adapter's first request or a new version), frozen otherwise
OUT = out("steady" if E("COND") else "lorafleet"); COND = E("COND"); S, H, N, HR, AL, upd = fleet_stream.steady(seed, COND) if COND else fleet_stream.build(seed, 3600); S = S[:NR]; NR = len(S); t0 = time.time()
if E("STOPF"): STOP = int(float(E("STOPF")) * NR) // 8 * 8   # STOPF=f: adapt on the first fraction f of the stream, then freeze
for n in AL: dfl.load(n)
CK = W + f"fleetx_hist_s{seed}.pt"
while not os.path.exists(CK):
    if time.time() - t0 > 3600: sys.exit("no history checkpoint")
    time.sleep(3)
torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); INIT = E("INIT"); m.load_state_dict({k: v.float() for k, v in torch.load(INIT or W + f"fleetx_hist_s{seed}.pt", map_location="cuda").items()}); m.requires_grad_(False); tr = random.Random(900 + seed)   # INIT: another starting drafter, e.g. one trained offline on every adapter


class Banks(nn.Module):
    """a frozen linear map plus the LoRAs of the active banks"""
    on = ()
    def __init__(s, base): super().__init__(); s.base = base; s.A0 = torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8; s.P = {}
    def add(s, b): s.P[b] = (nn.Parameter(s.A0.clone()), nn.Parameter(torch.zeros(s.base.out_features, RK, device="cuda"))); return s.P[b]
    def forward(s, x):
        y = s.base(x)
        for b in Banks.on: A, B = s.P[b]; y = y + (x @ A.T.to(x.dtype)) @ B.T.to(x.dtype)
        return y


MAPS = os.environ.get("MAPS", "all"); KEEP = dict(all=None, qo={"q_proj", "o_proj"}, qomlp={"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})[MAPS]   # qo / qomlp: LoRA only on maps that leave the cached context keys and values valid
mods = []
for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
    for n, c in list(par.named_children()):
        if isinstance(c, nn.Linear) and (KEEP is None or n in KEEP): b = Banks(c); setattr(par, n, b); mods.append(b)
OPT = {}


def use(a):
    """make the banks that serve adapter a active"""
    Banks.on = dict(shared=("*",), own=(a,), both=("*", a))[arm]
    for b in Banks.on:
        if b not in OPT: OPT[b] = torch.optim.AdamW([p for q in mods for p in q.add(b)], lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)


def train(rows):
    by_ = collections.defaultdict(list); cnt = collections.Counter(); tot = 0.
    for x in rows: by_[x[0]].append(x)
    for o in OPT.values(): o.zero_grad(set_to_none=True)
    for a, xs in by_.items():
        use(a)
        for g in micro(fetch(xs), 8):
            with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(g, K)
            l.backward(); tot += float(l.detach())
            for b in Banks.on: cnt[b] += c
    for b, c in cnt.items(): G = [p.grad for p in OPT[b].param_groups[0]["params"]]; torch._foreach_div_(G, c); torch.nn.utils.clip_grad_norm_(G, 1., foreach=True); OPT[b].step()
    return tot / max(sum(c for b, c in cnt.items() if arm != "both" or b == "*"), 1e-9)


EVERY, BURST = int(E("EVERY", 1)), int(E("BURST", 8)); assert BURST % 8 == 0; wait, l = [], 0.; TAG = ("" if MAPS == "all" else f"_maps{MAPS}") + (f"_init{os.path.basename(INIT).removesuffix('.pt')}" if INIT else "") + (f"_u{COND}" if COND else "") + (f"_every{EVERY}" if EVERY > 1 else "") + (f"_burst{BURST}" if BURST > 8 else "")
rows = collections.defaultdict(list); res = []; cur = {}; seen = set(); last_ev = -10 ** 9; TAG += f"_arrive{ARRIVE}" if ARRIVE else ""
for x in HR: rows[x[0]].append(x); seen.add(x[0])
for i in range(0, NR, 8):
    new = []
    for t, a, p, j, c in S[i:i + 8]:
        if cur.get(t, t) != a: rows.pop(cur.get(t, t), None)        # a new version: the old adapter's rows leave replay
        if a not in seen: seen.add(a); last_ev = i                     # an event: a new adapter or a new version of one
        cur[t] = a; use(a); res.append([t, a, i, c, *score_row(m, K, a, p, j)]); rows[a].append((a, p, j)); new.append((a, p, j))
    if i >= STOP: continue                                         # adapt, then freeze
    if ARRIVE and i - last_ev >= ARRIVE: continue                   # adapt only after events
    ks = list(rows); wait.append(new + [tr.choice(rows[k]) for k in tr.choices(ks, k=BS - len(new))])
    if (i // 8) % EVERY: wait.pop()                                  # train on one batch in EVERY
    if i + 8 >= NR or (i + 8) % BURST == 0:                          # BURST=n: hold the same batches back and run them together every n requests
        for b in wait: l = train(b)
        wait.clear()
    if i % 400 == 0: print(f"  {arm} lr{LR:g} s{seed} req {i} loss {l:.3f} banks {len(OPT)} {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)
json.dump(dict(arm=arm, lr=LR, rank=RK, seed=seed, H=H, N=N, upd=upd, stream=res, banks=len(OPT)), open(OUT + f"{arm}_lr{LR:g}_r{RK}_s{seed}" + (f"_stop{STOP}" if STOP < NR else "") + TAG + ".json", "w")); t = lambda f: tau([r[4:] for r in res if f(r)])
print(f"[lorafleet] {arm} maps {MAPS} lr{LR:g} r{RK} s{seed} stop {STOP if STOP < NR else None}{TAG} all {t(lambda r: 1):.3f} known {t(lambda r: r[0] in H):.3f} arrivals {t(lambda r: r[0] in N):.3f} first25 {t(lambda r: r[0] in N and r[3] < 25):.3f} later {t(lambda r: r[0] in N and r[3] >= 100):.3f} {time.time() - t0:.0f}s", flush=True)
