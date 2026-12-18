"""refine.py <arm> <seed>: self-conditioned multi-pass DFlash. DFlash predicts the k tokens of a block in one parallel pass from [known, mask*k]; the
tokens never see each other's values. A refinement pass feeds the block back as [known, guess_1..guess_k] (the previous pass's argmax) and predicts the
block again. arm: ctrl = a rank-R LoRA on the pooled drafter trained with the ordinary one-pass loss; refine = the same LoRA trained on both the one-pass
loss and the second pass on its own (detached) first-pass guesses. Same steps, same rows. Scored on every adapter's held-out prompts: pass 1, pass 2, pass 3,
and pass 2 that keeps pass-1 tokens wherever pass 1 is more confident (per position)."""
import json, random, sys, time
from common import *
import torch.nn as nn, torch.nn.functional as F, dfl; from dfl import DF, fetch, micro, load, MASK, NH, NKV, D, H
arm, seed = sys.argv[1], int(sys.argv[2]); E = os.environ.get; K, RK, LR, STEPS, NT = 7, int(E("RK", 64)), float(E("LR", 3e-4)), int(E("STEPS", 1500)), int(E("NT", 48)); OUT = out("refine"); t0 = time.time()
TAG = f"{arm}_r{RK}_lr{LR:g}_n{STEPS}_s{seed}"; torch.manual_seed(seed); np.random.seed(seed); rng = random.Random(seed)
m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load("/dev/shm/dev_patel_pool/inh_all_pooled_k7_s0.pt", map_location="cuda").items()}); m.requires_grad_(False)


class Lo(nn.Module):
    def __init__(s, base): super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8); s.B = nn.Parameter(torch.zeros(base.out_features, RK, device="cuda"))
    def forward(s, x): return s.base(x) + (x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)


PS = []
for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
    for n, c in list(par.named_children()):
        if isinstance(c, nn.Linear) and n != "fc": b = Lo(c); setattr(par, n, b); PS += [b.A, b.B]
# the guess slots get a learned offset so the model can tell a guess from the known token
m.gemb = nn.Parameter(torch.zeros(H, device="cuda")); PS.append(m.gemb)


def blocks(s, seqs, starts, k, fill=None):
    """dfl.DF.blocks with an optional fill [n blocks, k] of guesses for slots 1..k (MASK where None)."""
    B = len(seqs); Ls = [len(x[0]) for x in seqs]; A = max(Ls); Ms = [len(x) for x in starts]; M = max(Ms); b = k + 1
    h = torch.cat([x[1] for x in seqs]).pin_memory().cuda(non_blocking=True).view(torch.bfloat16); bi = torch.from_numpy(np.repeat(np.arange(B), Ls)).cuda(); pi = torch.from_numpy(np.concatenate([np.arange(l) for l in Ls])).cuda()
    ids = torch.full((B, A + b + 1), -1).pin_memory()
    for i, x in enumerate(seqs): ids[i, :Ls[i]] = x[0]
    st = torch.full((B, M), -1)
    for i, x in enumerate(starts): st[i, :Ms[i]] = torch.from_numpy(x)
    ids, st = ids.cuda(), st.cuda(); ok = st >= 0; s0 = st.clamp(min=0); ctx = torch.zeros(B, A, H, device="cuda", dtype=torch.bfloat16).index_put((bi, pi), s.hidden_norm(s.fc(h)).bfloat16())
    tok = torch.full((B, M, b), MASK, device="cuda"); tok[:, :, 0] = ids.gather(1, s0).clamp(min=0)
    if fill is not None: t_ = tok[:, :, 1:].clone(); t_[ok] = fill; tok[:, :, 1:] = t_
    x = s.E[0][tok]
    if fill is not None: x = x + torch.cat([torch.zeros_like(x[:, :, :1]), s.gemb.to(x.dtype).expand_as(x[:, :, 1:])], 2)
    x = x.view(B, M * b, H); pos = (s0[:, :, None] + torch.arange(b, device="cuda")).view(B, M * b); apos = torch.arange(A, device="cuda")[None].expand(B, A)
    mc = apos[:, None, :] < s0[:, :, None]; mc = mc.repeat_interleave(b, 1); own = torch.eye(M, dtype=torch.bool, device="cuda").repeat_interleave(b, 0).repeat_interleave(b, 1)[None].expand(B, M * b, M * b); mask = torch.cat([mc, own], -1)[:, None]; R = NH // NKV
    for l in s.layers:
        t = l.self_attn; z = l.input_layernorm(x); q = s.rope(t.q_norm(t.q_proj(z).view(B, M * b, NH, D)), pos)
        kk = torch.cat([s.rope(t.k_norm(t.k_proj(ctx).view(B, A, NKV, D)), apos), s.rope(t.k_norm(t.k_proj(z).view(B, M * b, NKV, D)), pos)], 1); v = torch.cat([t.v_proj(ctx), t.v_proj(z)], 1).view(B, A + M * b, NKV, D)
        kk, v = [y.transpose(1, 2).repeat_interleave(R, 1).to(q.dtype) for y in (kk, v)]
        x = x + t.o_proj(F.scaled_dot_product_attention(q.transpose(1, 2), kk, v, attn_mask=mask).transpose(1, 2).reshape(B, M * b, NH * D)); x = x + l.mlp(l.post_attention_layernorm(x))
    x = s.norm(x).view(B, M, b, H)[:, :, 1:][ok]; tp = (s0[:, :, None] + 1 + torch.arange(k, device="cuda")); tg = ids.gather(1, tp.view(B, -1)).view(B, M, k)[ok]; return x, tg


logits = lambda x: F.linear(x.to(torch.bfloat16), m.U[0]).float()
W8 = torch.exp(-torch.arange(K, device="cuda") / 4.)


def loss(seqs, starts):
    x, t = blocks(m, seqs, starts, K); v = t >= 0; w = W8.expand(t.shape); lg = logits(x); l1 = (F.cross_entropy(lg[v], t[v], reduction="none") * w[v]).sum()
    if arm == "ctrl": return l1, float(w[v].sum())
    g = lg.detach().argmax(-1)
    if arm == "commit":     # keep a random prefix of the guesses, re-mask the rest
        c = torch.randint(1, K, (len(g), 1), device="cuda"); g = torch.where(torch.arange(K, device="cuda")[None] < c, g, MASK)
    x2, _ = blocks(m, seqs, starts, K, fill=g); l2 = (F.cross_entropy(logits(x2)[v], t[v], reduction="none") * w[v]).sum(); return l1 + l2, 2 * float(w[v].sum())


TR = [(n, "train", j) for n in ALL for j in range(len(load(n)["train"]))]; opt = torch.optim.AdamW(PS, lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
for it in range(STEPS):
    for gr in opt.param_groups: gr["lr"] = lr_at(it, STEPS, LR)
    opt.zero_grad(set_to_none=True); n = tot = 0.
    for g in micro(fetch(rng.sample(TR, 32)), 8):
        st = [np.sort(np.random.choice(np.arange(P - 1, len(ids) - 1), min(32, len(ids) - P), replace=False)) for ids, _, P in g]
        with torch.autocast("cuda", dtype=torch.bfloat16): l, c = loss(g, st)
        l.backward(); n += c; tot += float(l.detach())
    G = [p.grad for p in PS if p.grad is not None]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1., foreach=True); opt.step()
    if it % 100 == 0: print(f"  {TAG} step {it} loss {tot / n:.3f} {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB {time.time() - t0:.0f}s", flush=True)

POL = ["pass 1", "pass 2", "pass 3", "pass 2, keep surer"] + ([f"commit conf > {c}" for c in (0.5, 0.7, 0.9)] + ["commit oracle (accepted prefix)"] if arm == "commit" else []); run_ = lambda d, tg: ((d == tg) & (tg >= 0)).long().cumprod(-1).sum(-1)


@torch.no_grad()
def score(n, j):
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); out = {p: [] for p in POL}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            st = [c[i:i + 64]]; x, tg = blocks(m, [(ids, h, P)], st, K); p1 = logits(x).softmax(-1).max(-1); out["pass 1"].append(run_(p1.indices, tg))
            if arm == "ctrl": continue
            if arm == "commit":
                ar = torch.arange(K, device="cuda")[None]
                for cth in (0.5, 0.7, 0.9):
                    cc = (p1.values > cth).long().cumprod(-1).sum(-1, keepdim=True).clamp(min=1, max=K - 1); f = torch.where(ar < cc, p1.indices, MASK)
                    x2, _ = blocks(m, [(ids, h, P)], st, K, fill=f); out[f"commit conf > {cth}"].append(run_(torch.where(ar < cc, p1.indices, logits(x2).argmax(-1)), tg))
                a1 = run_(p1.indices, tg)[:, None]; f = torch.where(ar < a1, p1.indices, MASK)
                x2, _ = blocks(m, [(ids, h, P)], st, K, fill=f); out["commit oracle (accepted prefix)"].append(run_(torch.where(ar < a1, p1.indices, logits(x2).argmax(-1)), tg))
            x2, _ = blocks(m, [(ids, h, P)], st, K, fill=p1.indices); p2 = logits(x2).softmax(-1).max(-1); out["pass 2"].append(run_(p2.indices, tg))
            x3, _ = blocks(m, [(ids, h, P)], st, K, fill=p2.indices); out["pass 3"].append(run_(logits(x3).argmax(-1), tg))
            out["pass 2, keep surer"].append(run_(torch.where(p1.values >= p2.values, p1.indices, p2.indices), tg))
    return {p: [int(v) for v in tau_from_acc(torch.cat(a).cpu().numpy())] for p, a in out.items() if a}


R = {n: [score(n, j) for j in range(min(NT, len(load(n)["test"])))] for n in ALL}; json.dump(R, open(OUT + TAG + ".json", "w"))
for p in POL:
    if p not in R[ALL[0]][0]: continue
    g = lambda ns: tau([r[p] for n in ns for r in R[n]]); print(f"[refine] {TAG} {p:20s} tau {g(ALL):.3f} | " + " ".join(f"{n[:6]} {g([n]):.2f}" for n in ALL), flush=True)
