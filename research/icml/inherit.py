"""inherit.py <fold> <arm> <seed>: can a shared drafter specialise to an adapter it has never seen, from the adapter's weights alone?
fold: h0 / h1 = train on one half of the 16 public adapters; pub = train on all 16; all = train on all 21 (ceiling: every adapter seen).
Everything is tested on held-out prompts of all 21 adapters (16 public, 5 style); adapters outside the fold are unseen.
arm: frozen | pooled | scalar (one learned weight per drafter module and target layer) | bridge (scalar + rank-64 residual maps)
     | fscalar / fbridge (same, with the drafter itself frozen).
Grafted arms are scored three ways: own (the request's adapter), none (graft off), wrong (another adapter's weights)."""
import sys, os, json, random, time, math
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/mnt/work/dev_patel/lora_research/specdecode/probe/pool"]
import numpy as np, torch
import dfl; from dfl import DF, load, fetch; from tg import HALF, IDS
from pcommon import tau_from_acc
import graft

fold, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
E = os.environ.get; K, LR, LRA, LRB = int(E("K", 7)), float(E("LR", 1e-4)), float(E("LRA", 3e-3)), float(E("LRB", 3e-4))
EP, BS, NT, LIM = int(E("EP", 3)), 40, int(E("NT", 128)), int(E("LIM", 0)); tag = f"{fold}_{arm}{E('TAG', '')}_k{K}_s{seed}"
OUT = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/inherit/"; os.makedirs(OUT, exist_ok=True)
STY = ["json", "chinese", "french", "pirate", "terse"]; PUB = HALF[0] + HALF[1]; ALL = PUB + STY
SEEN = dict(h0=HALF[0], h1=HALF[1], pub=PUB, all=ALL).get(fold)
if E("TARGET") in ("llama", "gemma"):    # second target: common configures dfl for Llama-3.1-8B; every adapter is "public", none style
    import common; ALL = PUB = list(common.ALL); STY = []; SEEN = [fold[5:]] if fold.startswith("only_") else dict(all=ALL)[fold]; T_ = E("TARGET"); tag = T_ + "_" + tag; OUT = OUT.replace("/inherit/", f"/{T_}_inherit/"); os.makedirs(OUT, exist_ok=True)   # only_<name>: a specialist
MAN = {e["id"]: e["path"] for e in json.load(open("/mnt/work/dev_patel/lora_research/specdecode/adapters/manifest.json"))}
torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
for n in ALL: load(n)
m = DF.make(); dense = list(m.parameters()); st = None; groups = []
if arm not in ("frozen", "pooled", "aemb"):
    st, al, br = graft.attach(m, bridge=64 if arm.endswith("bridge") else 0)
    GR = {n: graft.load_adapter(MAN[IDS[n] if n in IDS else "style_" + n], "cuda") for n in ALL}
    groups += [dict(params=al, lr=LRA, base=LRA)] + ([dict(params=br, lr=LRB, base=LRB)] if br else [])
if arm == "aemb":     # pooled drafter + an explicit adapter embedding: a learned vector per adapter added to the drafter's view of the target features
    st = {"cur": None}; AE = torch.nn.Parameter(torch.zeros(len(ALL), dfl.H, device="cuda")); AIX = {n: i for i, n in enumerate(ALL)}; GR = {n: n for n in ALL}; al, br = [AE], []
    m.hidden_norm.register_forward_hook(lambda mod, inp, o: o + AE[AIX[st["cur"]]].to(o.dtype) if st["cur"] is not None else o)
    groups += [dict(params=[AE], lr=LRA, base=LRA)]
if arm[0] == "f" and arm != "frozen":
    for p in dense: p.requires_grad_(False)
elif arm != "frozen": groups.insert(0, dict(params=dense, lr=LR, base=LR))


def use(n):
    if st is not None: st["cur"] = GR[n] if n else None


def train():
    rng = random.Random(seed); fl = []
    for _ in range(EP):
        ep = [(n, "train", j) for n in SEEN for j in range(len(load(n)["train"]) // 4 * 4)]; rng.shuffle(ep); fl += ep
    B = [fl[i:i + BS] for i in range(0, len(fl) - BS + 1, BS)][:LIM or None]
    if E("TPB"):       # TPB=m: every batch of 40 holds exactly m adapters, 40/m rows each; same rows, same number of steps, only the mixing changes
        m_, B = int(E("TPB")), []; c = BS // m_; assert c * m_ == BS
        for _ in range(EP):
            ch = []
            for n in SEEN:
                xs = [(n, "train", j) for j in range(len(load(n)["train"]) // 4 * 4)]; rng.shuffle(xs); ch += [xs[i:i + c] for i in range(0, len(xs) - c + 1, c)]
            rng.shuffle(ch)
            while True:
                pick, used = [], set()
                for k in ch:
                    if k[0][0] not in used: pick.append(k); used.add(k[0][0])
                    if len(pick) == m_: break
                if len(pick) < m_: break
                for k in pick: ch.remove(k)
                B.append([x for k in pick for x in k])
        rng.shuffle(B)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0, fused=True)
    ps = [p for g in groups for p in g["params"]]
    for i, b in enumerate(B):
        for g in opt.param_groups: g["lr"] = g["base"] * min(1, (i + 1) / int(E("WARM", 20))) * (0.5 + 0.5 * math.cos(math.pi * i / len(B)))
        opt.zero_grad(set_to_none=True); n = tot = 0.
        for a in sorted({x[0] for x in b}):        # one adapter per micro-batch, the same for every arm
            use(a); s = sorted(fetch([x for x in b if x[0] == a]), key=lambda x: len(x[0]))
            for q in range(0, len(s), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(s[q:q + 8], K)
                l.backward(); n += c; tot += float(l)
        G = [p.grad for p in ps if p.grad is not None]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True); opt.step()
        if i % 20 == 0 or i == len(B) - 1: print(f"  step {i}/{len(B)} adapters/batch {len({x[0] for x in b})} loss {tot / n:.4f} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True)


def score(wear):
    """Per adapter: [tokens, steps] of every test prompt, and how many drafts survive to each depth over all positions."""
    r = {}
    for n in ALL:
        use(wear(n)); ts, sv = [], np.zeros(K + 1, dtype=np.int64)
        for j in range(min(NT, len(load(n)["test"]))):
            with torch.autocast("cuda", dtype=torch.bfloat16): a = m.acc(fetch([(n, "test", j)])[0], K)
            ts.append([int(x) for x in tau_from_acc(a)]); sv += np.array([(a >= d).sum() for d in range(K + 1)])
        r[n] = dict(ts=ts, surv=sv.tolist())
    return r


if arm != "frozen": train()
wrong = lambda n: (PUB if n in PUB else STY)[((PUB if n in PUB else STY).index(n) + 5 if n in PUB else STY.index(n) + 2) % (len(PUB) if n in PUB else 5)]
res = dict(own=score(lambda n: n))
if st is not None: res |= dict(none=score(lambda n: None), wrong=score(wrong))
tau = lambda r, ns: math.exp(np.mean([math.log(sum(a for a, _ in r[n]["ts"]) / sum(b for _, b in r[n]["ts"])) for n in ns]))
extra = {} if st is None else dict(alpha=[[float(x) for x in a] for a in al]) if arm != "aemb" else dict(aemb_norm=[float(x) for x in AE.norm(dim=-1)])
json.dump(dict(fold=fold, arm=arm, seed=seed, seen=SEEN, res=res, **extra), open(OUT + tag + ".json", "w"))
if arm != "frozen" and not LIM and not fold.startswith("only_") and not E("TPB"):
    torch.save({k: v.bfloat16() for k, v in m.state_dict().items() if v.requires_grad or arm == "pooled"} if arm == "pooled" else {f"g{i}.{j}": p.detach().cpu() for i, g in enumerate(groups[-(2 if br else 1):]) for j, p in enumerate(g["params"])}, "/dev/shm/dev_patel_pool/inh_" + tag + ".pt")
for w, r in res.items():
    U = [n for n in ALL if n not in SEEN]
    print(f"[inherit] {tag} {w}: seen {tau(r, SEEN):.4f} unseen-public {tau(r, [n for n in U if n in PUB]) if set(U) & set(PUB) else float('nan'):.4f} style {tau(r, STY):.4f} | " + " ".join(f"{n}={tau(r, [n]):.3f}" for n in ALL), flush=True)
print(f"[inherit] {tag} done {time.time() - t0:.0f}s", flush=True)
