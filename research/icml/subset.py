"""subset.py <fold> <arm> <seed>: how much of the drafter has to learn? Pooled one-time training on a fold's adapters as in inherit.py, with only part of
DFlash trainable. Scored on held-out prompts of seen and unseen adapters. LR from the environment; LoRA has alpha = rank (scale 1).
whole | last (last layer) | lastmlp | down (last MLP down projection, dense) | cols<r> (r random columns of it: W + B P)
all_r32 | qo_r32 | qv_r32 (EvoSpec's placement) | qomlp_r32 | qonly_r32 ...   LoRA on those projections of every layer, rank after _r"""
import json, random, re, sys, time
from common import *
import torch.nn as nn, dfl; from dfl import DF
fold, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); E = os.environ.get; K, LR, EP, NT, LIM = 7, float(E("LR", 1e-4)), int(E("EP", 3)), int(E("NT", 128)), int(E("LIM", 0)); tag = f"{fold}_{arm}_lr{LR:g}_s{seed}"; OUT = out("subset")
SEEN = dict(h0=HALF[0], h1=HALF[1])[fold]; torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
for n in ALL: dfl.load(n)
m = DF.make()


class LoRA(nn.Module):
    def __init__(s, base, r): super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(r, base.in_features, device="cuda") / r ** 0.5 / 8); s.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda"))
    def forward(s, x): return s.base(x) + (x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)


class Cols(nn.Module):
    def __init__(s, base, r): super().__init__(); s.base = base; s.ix = torch.randperm(base.in_features)[:r].cuda(); s.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda"))
    def forward(s, x): return s.base(x) + x[..., s.ix] @ s.B.T.to(x.dtype)


last = m.layers[-1]
if arm != "whole":
    for p in m.parameters(): p.requires_grad_(False)
    if arm in ("last", "lastmlp", "down"):
        for p in dict(last=last, lastmlp=last.mlp, down=last.mlp.down_proj)[arm].parameters(): p.requires_grad_(True)
    elif arm.startswith("cols"): last.mlp.down_proj = Cols(last.mlp.down_proj, int(arm[4:]))
    else:
        kind, r = re.fullmatch(r"(\w+)_r(\d+)", arm).groups(); A, M = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
        want = dict(all=A + M, qo=("q_proj", "o_proj"), qv=("q_proj", "v_proj"), qomlp=("q_proj", "o_proj") + M, mlp=M)[kind]
        for l in m.layers:
            for par in (l.self_attn, l.mlp):
                for n in want:
                    if hasattr(par, n): setattr(par, n, LoRA(getattr(par, n), int(r)))
        if kind == "all": m.fc = LoRA(m.fc, int(r))
ps = [p for p in m.parameters() if p.requires_grad]; np_ = sum(p.numel() for p in ps); rng = random.Random(seed); fl = []
for _ in range(EP):
    ep = [(n, "train", j) for n in SEEN for j in range(len(dfl.META[n]["train"]) // 4 * 4)]; rng.shuffle(ep); fl += ep
B = [fl[i:i + 40] for i in range(0, len(fl) - 39, 40)][:LIM or None]; opt = torch.optim.AdamW(ps, lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True); torch.cuda.reset_peak_memory_stats(); ts = []
for i, b in enumerate(B):
    for g in opt.param_groups: g["lr"] = lr_at(i, len(B), LR)
    torch.cuda.synchronize(); t = time.perf_counter(); l = step(m, opt, ps, b, K); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    if i % 40 == 0 or i == len(B) - 1: print(f"  step {i}/{len(B)} loss {l:.4f} {time.time() - t0:.0f}s", flush=True)
peak = torch.cuda.max_memory_allocated() / 2**30; r = {n: [score_row(m, K, n, "test", j) for j in range(min(NT, len(dfl.META[n]["test"])))] for n in ALL}
json.dump(dict(fold=fold, arm=arm, lr=LR, seed=seed, params=np_, peak=peak, step_s=float(np.median(ts)), res=r), open(OUT + tag + ".json", "w")); g = lambda ns: gmean(tau(r[n]) for n in ns)
print(f"[subset] {tag} params {np_ / 1e6:.2f}M peak {peak:.1f}GiB step {np.median(ts):.2f}s seen {g(SEEN):.4f} unseen-public {g([n for n in PUB if n not in SEEN]):.4f} style {g(STY):.4f} {time.time() - t0:.0f}s", flush=True)
