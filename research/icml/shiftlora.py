"""shiftlora.py <arm> <seed>: lorafleet.py's comparison on the paper's shifting stream, where the paper reports that sharing helps most.
The stream, the starting drafter, the scoring and the loss are probe/pool/shift.py's own code, executed up to its first arm. DFlash, 7 drafts.
once     no training (must reproduce the paper's 3.061 at seed 0)
shared   one LoRA; per tick the 16 new pieces + 16 replayed equally over adapters, history included (the paper's live recipe)
own      a LoRA per adapter on the same rows as `shared`           both   shared + per-adapter LoRA on the same rows
ownp     a LoRA per adapter with the paper's specialist recipe: a step per 16 new pieces of that adapter + 16 replayed from that adapter
LR, RK (rank) and STAGES (order of the five stages) from the environment. The seed changes the order of requests and the replay, not the starting drafter."""
import collections, json, os, random, sys, time
arm, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; LR, RK = float(E("LR", 1e-3)), int(E("RK", 32)); STOPF, ARRIVE = float(E("STOPF", 1)), int(E("ARRIVE", 0))   # STOPF=f: adapt while the first fraction f of the requests start, then freeze; ARRIVE=n: adapt only while n requests start after an event (a new stage or a new adapter)
from common import POOL, out
import torch.nn as nn
OUT = out("shiftlora"); SRC = open(POOL + "shift.py").read(); CUT = 'if arm=="ckall":'; assert SRC.count(CUT) == 1
sys.argv = ["shift.py", "dflash", "live", str(seed)]; _arm = arm; W0 = "/mnt/work/dev_patel/lora_research/specdecode/probe/shm_backup/"
HEAD = SRC.split(CUT)[0]; A, B = 'ONCE=W+f"dhist_0', 'elif arm!="frozen": put(ONCE)'; assert HEAD.count(A) == 1 and HEAD.count(B) == 1
exec(compile(HEAD.replace(A, 'ONCE=W0+f"dhist_0'), "shift.py", "exec")); arm = _arm; OUT = out("shiftlora"); m.requires_grad_(False); SEG_, t0 = SEG, time.time()


class Banks(nn.Module):
    """a frozen linear map plus the LoRAs of the active banks"""
    on = ()
    def __init__(s, base): super().__init__(); s.base = base; s.A0 = torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8; s.P = {}
    def add(s, b): s.P[b] = (nn.Parameter(s.A0.clone()), nn.Parameter(torch.zeros(s.base.out_features, RK, device="cuda"))); return s.P[b]
    def forward(s, x):
        y = s.base(x)
        for b in Banks.on: P, Q = s.P[b]; y = y + (x @ P.T.to(x.dtype)) @ Q.T.to(x.dtype)
        return y


MAPS = os.environ.get("MAPS", "all"); KEEP = dict(all=None, qo={"q_proj", "o_proj"}, qomlp={"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})[MAPS]   # qo / qomlp: LoRA only on maps that leave the cached context keys and values valid
mods, OPT = [], {}
for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
    for n, c in list(par.named_children()):
        if isinstance(c, nn.Linear) and (KEEP is None or n in KEEP): b = Banks(c); setattr(par, n, b); mods.append(b)


def use(a):
    Banks.on = dict(once=(), shared=("*",), own=(a,), ownp=(a,), both=("*", a))[arm]
    for b in Banks.on:
        if b not in OPT: OPT[b] = torch.optim.AdamW([p for q in mods for p in q.add(b)], lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)


passes = 0
def train(rows):
    """each bank's gradient is averaged and clipped over the rows of the adapters it serves"""
    global nstep, passes
    by_ = collections.defaultdict(list); cnt = collections.Counter(); passes += len(rows)
    for z in rows: by_["*" if arm == "shared" else X[z[0]]["a"]].append(z)
    for o in OPT.values(): o.zero_grad(set_to_none=True)
    for a, zs in by_.items():
        use(a); zs.sort(key=lambda z: X[z[0]]["P"] + z[2])
        for q in range(0, len(zs), MB):
            with torch.autocast("cuda", dtype=torch.bfloat16): l, c = loss(zs[q:q + MB])
            if c:
                l.backward()
                for b in Banks.on: cnt[b] += c
    for b, c in cnt.items(): G = [p.grad for p in OPT[b].param_groups[0]["params"]]; torch._foreach_div_(G, c); torch.nn.utils.clip_grad_norm_(G, 1., foreach=True); OPT[b].step()
    nstep += 1


tr = random.Random(70 + seed); ORD = E("STAGES", "01234"); assert sorted(ORD) == list("01234"); todo = [(s, i) for s in map(int, ORD) for i in ST[s]]; act = {}; tick = 0; by = collections.defaultdict(list); buf = collections.defaultdict(list)
for z in HS: by[X[z[0]]["a"]].append(z)
NTOT = len(todo); started = 0; last_ev = -10 ** 9; prev = None; seen = set(by); frozen = lambda: started > STOPF * NTOT or (ARRIVE and started - last_ev > ARRIVE)
while todo or act:
    while todo and len(act) < SL:
        s, i = todo.pop(0); act[i] = (s, 0); started += 1
        if s != prev or X[i]["a"] not in seen: last_ev = started; prev = s; seen.add(X[i]["a"])
    now = []
    for i in list(act):
        s, p = act[i]; q = min(p + SEG, N[i]); use(X[i]["a"]); score(s, i, p, q, tick)
        if q - p > 7: now.append((i, p, q))
        act[i] = (s, q)
        if q >= N[i]: del act[i]
    if arm == "ownp":
        for z in now: buf[X[z[0]]["a"]].append(z)
        for a in list(buf):
            while len(buf[a]) >= 16:
                b, buf[a] = buf[a][:16], buf[a][16:]; by[a] += b
                if not frozen(): train(b + [tr.choice(by[a]) for _ in range(16)])
    else:
        for z in now: by[X[z[0]]["a"]].append(z)
        if now and arm != "once" and not frozen(): ks = list(by); train(now + [tr.choice(by[a]) for a in tr.choices(ks, k=32 - len(now))])
    tick += 1
    if tick % 50 == 0: print(f"  {arm} lr{LR:g} s{seed} tick {tick} left {len(todo)} banks {len(OPT)} {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)
json.dump(dict(arm=arm, lr=LR, rank=RK, seed=seed, res=res, info=[(x["a"], x["kind"], n) for x, n in zip(X, N)], steps=nstep, passes=passes, banks=len(OPT)), open(OUT + f"{arm}_lr{LR:g}_r{RK}_s{seed}" + ("" if ORD == "01234" else "_o" + ORD) + ("" if MAPS == "all" else f"_maps{MAPS}") + (f"_stopf{STOPF:g}" if STOPF < 1 else "") + (f"_arrive{ARRIVE}" if ARRIVE else "") + ".json", "w")); t = lambda z: sum(r[4] for r in z) / max(1, sum(r[5] for r in z))
print(f"[shiftlora] {arm} maps {MAPS} stopf {STOPF:g} arrive {ARRIVE} lr{LR:g} r{RK} s{seed} order {ORD} steps {nstep} passes {passes} by stage " + " ".join(f"{s + 1}:{t([r for r in res if r[0] == s]):.3f}" for s in range(5)) + f" all {t(res):.4f} {time.time() - t0:.0f}s", flush=True)
