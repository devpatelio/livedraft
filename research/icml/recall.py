"""recall.py <fold> <hid|sfx> <seed>: pooled one-time training on a fold as in inherit.py, with recalled drafts in the mask slots (recall_lib.py).
In training each sequence recalls from its own adapter's other training answers, with a random store size, and a quarter recall nothing.
Scored on held-out prompts of all adapters with: none | own store of 4, 16, 64, all prompts | wrong (another adapter's store)."""
import json, random, sys, time
from common import *
import recall_lib as RL; from dfl import load, fetch, micro
fold, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); E = os.environ.get; K, LR, EP, NT, LIM = 7, float(E("LR", 1e-4)), int(E("EP", 3)), int(E("NT", 128)), int(E("LIM", 0)); tag = f"{fold}_{how}{E('TAG', '')}_s{seed}"; OUT = out("recall")
SEEN = dict(h0=HALF[0], h1=HALF[1], all=ALL)[fold]; torch.manual_seed(seed); np.random.seed(seed); t0 = time.time(); m = RL.make(how); ST, PID = {}, {}
for n in ALL:
    J = load(n); ST[n] = RL.Store(K); seen = {}; PID[n] = [seen.setdefault(tuple(s["ids"][:s["P"]]), len(seen)) for s in J["train"]]
    for j in range(len(J["train"])): ST[n].add(*fetch([(n, "train", j)])[0], PID[n][j])
print("stores", f"{torch.cuda.memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)
ps = list(m.parameters()); rng = random.Random(seed); rr = random.Random(77 + seed); fl = []
for _ in range(EP):
    ep = [(n, "train", j) for n in SEEN for j in range(len(load(n)["train"]) // 4 * 4)]; rng.shuffle(ep); fl += ep
B = [fl[i:i + 40] for i in range(0, len(fl) - 39, 40)][:LIM or None]; opt = torch.optim.AdamW([dict(params=[p for k, p in m.named_parameters() if k[:2] not in ("A.", "b.")], x=1.), dict(params=[*m.A.parameters(), *m.b.parameters()], x=float(E("XR", 3)))], lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
for i, b in enumerate(B):
    for g in opt.param_groups: g["lr"] = lr_at(i, len(B), LR) * g["x"]
    opt.zero_grad(set_to_none=True); n = tot = 0.; b = sorted(b, key=lambda x: load(x[0])["train"][x[2]]["L"])
    for q in range(0, len(b), 8):
        g = b[q:q + 8]; m.ctx = [None if rr.random() < .25 else (ST[a], PID[a][j], rr.choice([4, 16, 64, None, None])) for a, _, j in g]
        with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(fetch(g), K)
        l.backward(); n += c; tot += float(l.detach())
    G = [p.grad for p in ps]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True); opt.step()
    if i % 40 == 0 or i == len(B) - 1: print(f"  step {i}/{len(B)} loss {tot / n:.4f} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True)
wrong = lambda n: PUB[(PUB.index(n) + 5) % 16] if n in PUB else STY[(STY.index(n) + 2) % 5]; res = {}; U = [n for n in PUB if n not in SEEN]
for name, c in dict(none=lambda n: None, own4=lambda n: (ST[n], None, 4), own16=lambda n: (ST[n], None, 16), own64=lambda n: (ST[n], None, 64), own=lambda n: (ST[n], None, None), wrong=lambda n: (ST[wrong(n)], None, None)).items():
    r = res[name] = {}
    for n in ALL: m.ctx = [c(n)]; r[n] = [score_row(m, K, n, "test", j) for j in range(min(NT, len(load(n)["test"])))]
    g = lambda ns: gmean(tau(r[n]) for n in ns); print(f"[recall] {tag} {name}: seen {g(SEEN):.4f} unseen-public {g(U):.4f} style {g(STY):.4f} | " + " ".join(f"{n}={tau(r[n]):.3f}" for n in ALL), flush=True)
json.dump(dict(fold=fold, how=how, seed=seed, seen=SEEN, res=res), open(OUT + tag + ".json", "w"))
if not LIM: torch.save({k: v.bfloat16() for k, v in m.state_dict().items()}, f"/dev/shm/dev_patel_pool/rec_{tag}.pt")
print(f"[recall] {tag} done {time.time() - t0:.0f}s", flush=True)
