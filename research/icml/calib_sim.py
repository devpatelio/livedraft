"""calib_sim.py <fold> [NT]: how well adaptive verification's budget could be spent. vLLM admits the draft slots with the highest survival score
(running product of the drafter's per-position confidence) up to a global budget. At the same budget, compare the accepted tokens of: raw confidence
(vLLM), a calibrated per-position acceptance model (logistic, fit on one half of the adapters' prompts, scored on the other), the same plus recall
features (does the best recalled continuation agree with the drafter at this position, its score), and an oracle that knows which slots are accepted.
Batches of 64 random blocks; budget = average draft slots per request admitted."""
import json, sys, time, random
from common import *
import torch.nn.functional as F, dfl, recall_lib as RL; from dfl import DF, load, fetch
fold = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 48; K = 7; t0 = time.time(); OUT = out("calib")
m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k7_s0.pt", map_location="cuda").items()})
pf = torch.load(ICML + "serve/ptr_d64_s0.pt", map_location="cuda", weights_only=True); PM = (pf["mean"].float(), pf["basis"].float()); ST = {}
for n in ALL:
    ST[n] = RL.Store(K, pmap=PM); seen = {}
    for j, s in enumerate(load(n)["train"]): ST[n].add(*fetch([(n, "train", j)])[0], seen.setdefault(tuple(s["ids"][:s["P"]]), len(seen)))
rows = []        # per block: conf [K], ok [K] (slot accepted: all slots up to it correct), agree [K], rscore, entropy1, adapter, prompt id


@torch.no_grad()
def run(ai, n, j):
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2)
    key = ST[n].enc(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda()
    sc, tk = ST[n].top(key, tok, prev, "hid", 1); C, T1, TG, EN = [], [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            x, t = m.blocks([(ids, h, P)], [c[i:i + 64]], K); lp = F.linear(x.to(torch.bfloat16), m.U[0]).float().log_softmax(-1); u, v = lp.max(-1)
            C.append(u.exp()); T1.append(v); TG.append(t); EN.append(-(lp.exp() * lp).sum(-1))
    cf, t1, tg, en = torch.cat(C), torch.cat(T1), torch.cat(TG), torch.cat(EN); ok = ((t1 == tg) & (tg >= 0)).long().cumprod(-1); valid = tg >= 0
    ag = (tk[:, 0] == t1) & (tk[:, 0] >= 0); hit = (tk[:, 0, 0] >= 0).float()
    rows.append(dict(cf=cf.cpu(), ok=ok.cpu(), valid=valid.cpu(), ag=ag.cpu(), rs=(sc[:, 0] * hit).cpu(), hit=hit.cpu(), en=en.cpu(), a=torch.full((len(c),), ai), q=torch.full((len(c),), len(rows))))


for ai, n in enumerate(ALL):
    for j in range(min(NT, len(load(n)["test"]))): run(ai, n, j)
R = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}; N = len(R["ok"]); print(f"{N} blocks, {time.time() - t0:.0f}s", flush=True)
# features per (block, slot); the slot's own and the running product so far
pos = torch.arange(K)[None].expand(N, K).float(); lc = R["cf"].clamp(1e-6, 1).log(); cum = lc.cumsum(-1); agc = R["ag"].float().cumprod(-1)
base = [lc, cum, pos / K, R["en"], R["en"].cumsum(-1) / (pos + 1)]
rec = [R["ag"].float(), agc, R["rs"][:, None].expand(N, K), R["hit"][:, None].expand(N, K), agc * R["rs"][:, None]]
# conditional target: slot accepted given every earlier slot accepted, so the score of a slot is a survival product like vLLM's
prev_ok = torch.cat([torch.ones(N, 1, dtype=torch.long), R["ok"][:, :-1]], 1).bool(); y = R["ok"].float()
half = (R["q"] % 2 == 0)        # fit on even prompts, score on odd ones (prompts of every adapter in both)


def fit(feats):
    X = torch.stack(feats, -1).cuda(); mu, sd = X[half].reshape(-1, X.shape[-1]).mean(0), X[half].reshape(-1, X.shape[-1]).std(0) + 1e-6; X = (X - mu) / sd
    w = torch.zeros(X.shape[-1] + 1, device="cuda", requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")
    sel = (half[:, None] & prev_ok & R["valid"]).cuda(); Xs, ys = X[sel], y.cuda()[sel]
    def cl():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(Xs @ w[:-1] + w[-1], ys); l.backward(); return l
    opt.step(cl); p = torch.sigmoid(X @ w[:-1] + w[-1]).detach().cpu(); return p.log().cumsum(-1)        # log survival


S = {"vLLM: raw confidence": cum, "calibrated": fit(base), "calibrated + recall": fit(base + rec), "oracle": torch.where(R["ok"].bool(), 0., -1e9) - pos * 1e-3}
test = torch.nonzero(~half).squeeze(1); g = torch.Generator().manual_seed(0); out = {}
for nm, sc in S.items():
    res = []
    for B in (1, 2, 3, 4, 5):
        acc = ver = 0
        for _ in range(400):
            b = test[torch.randperm(len(test), generator=g)[:64]]; s = sc[b].masked_fill(~R["valid"][b], -1e18).flatten(); top = s.topk(B * 64).indices
            acc += int(R["ok"][b].flatten()[top].sum()); ver += B * 64
        res.append(acc / ver)
    out[nm] = res; print(f"[calib] {fold} {nm:24s} accepted per admitted draft slot at budget 1..5 per request: " + " ".join(f"{v:.3f}" for v in res), flush=True)
fullacc = float(R["ok"][test].sum()) / (len(test) * K); print(f"[calib] {fold} all 7 slots: {fullacc:.3f} accepted per slot", flush=True)
json.dump(out, open(OUT + f"{fold}_nt{NT}.json", "w"))
