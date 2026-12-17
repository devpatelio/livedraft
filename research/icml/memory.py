"""memory.py <fold> <arm> <seed>: give the shared drafter earlier requests of the same tenant as extra context, instead of tenant weights.
A DFlash block attends to target features at earlier positions, so a memory is just features of MEMN earlier answers of that adapter (last 32
prompt tokens + first SPAN-32 answer tokens each) placed before the request. Folds and test prompts as in inherit.py.
arm: zero  = the fold's pooled drafter, never trained with a memory (loads inh_<fold>_pooled)
     rand  = trained with random earlier answers of the same adapter in front of 3 of 4 sequences
     near  = trained with the nearest earlier answers (cosine of the layer-33 state at the last prompt token)
Scored with: none | own (as trained; `zero` gets both rand and near) | wrong (same selection, from another adapter)."""
import sys, os, json, random, time, math
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/mnt/work/dev_patel/lora_research/specdecode/probe/pool"]
import numpy as np, torch
import dfl; from dfl import DF, load, cpu_seq; from tg import HALF
from pcommon import tau_from_acc

fold, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); E = os.environ.get
K, LR, MEMN, SPAN, NT, LIM, EP, BS = int(E("K", 7)), float(E("LR", 1e-4)), int(E("MEMN", 4)), int(E("SPAN", 256)), int(E("NT", 128)), int(E("LIM", 0)), int(E("EP", 3)), 40
tag = f"{fold}_{arm}{E('TAG', '')}_m{MEMN}x{SPAN}_k{K}_s{seed}"; OUT = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/memory/"; os.makedirs(OUT, exist_ok=True)
STY = ["json", "chinese", "french", "pirate", "terse"]; PUB = HALF[0] + HALF[1]; ALL = PUB + STY
SEEN = dict(h0=HALF[0], h1=HALF[1], pub=PUB, all=ALL)[fold]; torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
m = DF.make(); H = dfl.H; KEY = {}


def keys(n):
    """Unit layer-33 state at the last prompt token of every train and test sequence of adapter n."""
    if n not in KEY:
        J, o = load(n), {}
        for part in ("train", "test"):
            x = np.stack([np.array(dfl.MM[n][s["off"] + s["P"] - 1, 4 * H:]) for s in J[part]])
            x = torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).float(); o[part] = x / x.norm(dim=1, keepdim=True)
        KEY[n] = o
    return KEY[n]


for n in ALL: keys(n)
PK = {n: [tuple(s["ids"][:s["P"]]) for s in load(n)["train"]] for n in ALL}


def pick(n, part, j, src, how, rng):
    """MEMN train sequences of `src`, never the request's own prompt and no prompt twice."""
    me = tuple(load(n)[part][j]["ids"][:load(n)[part][j]["P"]])
    if how == "near": order = (keys(src)["train"] @ keys(n)[part][j]).argsort(descending=True).tolist()
    else: order = rng.sample(range(len(PK[src])), min(len(PK[src]), 8 * MEMN))
    out, used = [], {me}
    for q in order:
        if PK[src][q] not in used: out.append(q); used.add(PK[src][q])
        if len(out) == MEMN: break
    return out[::-1]                                # nearest ends up closest to the request


def build(n, part, j, mem):
    """The request with its memory in front; mem = (source adapter, train indices) or None."""
    ids, h, P = cpu_seq((n, part, j))
    if not mem: return ids, h, P
    I, F = [], []
    for q in mem[1]:
        a, b, p = cpu_seq((mem[0], "train", q)); s = max(0, p - 32); I.append(a[s:s + SPAN]); F.append(b[s:s + SPAN])
    L = sum(map(len, I)); return torch.cat(I + [ids]), torch.cat(F + [h]), P + L


def train(how):
    ps = list(m.parameters()); rng = random.Random(seed); fl = []; mr = random.Random(900 + seed)
    for _ in range(EP):
        ep = [(n, "train", j) for n in SEEN for j in range(len(load(n)["train"]) // 4 * 4)]; rng.shuffle(ep); fl += ep
    B = [fl[i:i + BS] for i in range(0, len(fl) - BS + 1, BS)][:LIM or None]; opt = torch.optim.AdamW(ps, lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
    for i, b in enumerate(B):
        for g in opt.param_groups: g["lr"] = LR * min(1, (i + 1) / 20) * (0.5 + 0.5 * math.cos(math.pi * i / len(B)))
        opt.zero_grad(set_to_none=True); n = tot = 0.
        s = [build(*x, (x[0], pick(*x, x[0], how, mr)) if mr.random() < 0.75 else None) for x in b]; s.sort(key=lambda x: len(x[0]))
        for q in range(0, len(s), 4):
            with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(s[q:q + 4], K)
            l.backward(); n += c; tot += float(l.detach())
        G = [p.grad for p in ps]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True); opt.step()
        if i % 20 == 0 or i == len(B) - 1: print(f"  step {i}/{len(B)} loss {tot / n:.4f} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True)


def score(how, src):
    r = {}; rng = random.Random(5)
    for n in ALL:
        ts, sv = [], np.zeros(K + 1, dtype=np.int64)
        for j in range(min(NT, len(load(n)["test"]))):
            s = build(n, "test", j, (src(n), pick(n, "test", j, src(n), how, rng)) if how else None)
            with torch.autocast("cuda", dtype=torch.bfloat16): a = m.acc(s, K)
            ts.append([int(x) for x in tau_from_acc(a)]); sv += np.array([(a >= d).sum() for d in range(K + 1)])
        r[n] = dict(ts=ts, surv=sv.tolist())
    return r


if arm == "zero":
    f = f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k{K}_s{seed}.pt"; m.load_state_dict({k: v.float() for k, v in torch.load(f, map_location="cuda").items()})
else: train(arm)
wrong = lambda n: PUB[(PUB.index(n) + 5) % 16] if n in PUB else STY[(STY.index(n) + 2) % 5]; own = lambda n: n
todo = dict(none=(None, own), **({"own": (arm, own), "wrong": (arm, wrong)} if arm != "zero" else {"own_rand": ("rand", own), "own_near": ("near", own), "wrong_near": ("near", wrong)}))
tau = lambda r, ns: math.exp(np.mean([math.log(sum(a for a, _ in r[n]["ts"]) / sum(b for _, b in r[n]["ts"])) for n in ns])); U = [n for n in PUB if n not in SEEN]; res = {}
for w, (how, src) in todo.items():
    r = res[w] = score(how, src)
    print(f"[memory] {tag} {w}: seen {tau(r, SEEN):.4f} unseen-public {tau(r, U) if U else float('nan'):.4f} style {tau(r, STY):.4f} | " + " ".join(f"{n}={tau(r, [n]):.3f}" for n in ALL), flush=True)
json.dump(dict(fold=fold, arm=arm, seed=seed, seen=SEEN, res=res), open(OUT + tag + ".json", "w"))
if arm != "zero" and not LIM: torch.save({k: v.bfloat16() for k, v in m.state_dict().items()}, "/dev/shm/dev_patel_pool/mem_" + tag + ".pt")
print(f"[memory] {tag} done {time.time() - t0:.0f}s", flush=True)
