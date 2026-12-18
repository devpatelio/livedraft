"""tree_sim.py <fold> [NT]: headroom of verifying the drafter's chain AND recalled chains in one tree pass, against the drafter alone (simulation, DFlash k=7).
Store: each adapter's own training answers (as point.py); queries: its held-out prompts. At every block start the drafter's chain and the M best recalled
continuations (hidden-state key, and token-suffix key) are each scored by how many of their tokens the target accepts; a tree accepts the best branch.
Also reports verified tokens per step (the tree's extra cost: tokens of a recalled branch not shared with the drafter's prefix) and an oracle depth bound."""
import json, sys, time
from common import *
import torch.nn.functional as F, dfl, recall_lib as RL; from dfl import DF, load, fetch
fold = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 48; K, M = 7, 4; t0 = time.time(); OUT = out("tree")
m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(f"/dev/shm/dev_patel_pool/inh_{fold}_pooled_k7_s0.pt", map_location="cuda").items()})
ST = {}; pf = torch.load(ICML + "serve/ptr_d64_s0.pt", map_location="cuda", weights_only=True); PM = (pf["mean"].float(), pf["basis"].float())     # 64-d keys (E5: ~91 % of the 4096-d gain)
for n in ALL:
    J = load(n); ST[n] = RL.Store(K, pmap=PM); seen = {}
    for j, s in enumerate(J["train"]): ST[n].add(*fetch([(n, "train", j)])[0], seen.setdefault(tuple(s["ids"][:s["P"]]), len(seen)))


def walk(acc, cost):
    """decode along the answer: at position p the policy accepts acc[p] tokens and verifies cost[p]; returns (tokens, steps, verified)"""
    p, steps, ver, n = 0, 0, 0, len(acc)
    while p < n: ver += int(cost[p]); p += min(int(acc[p]) + 1, n - p); steps += 1
    return n, steps, ver


@torch.no_grad()
def run(n, j):
    ids, h, P = fetch([(n, "test", j)])[0]; c = np.arange(P - 1, len(ids) - 1); s = torch.from_numpy(c); x_ = F.pad(ids, (RL.NSUF, 0), value=-2)
    key = ST[n].enc(h[s - 1, 4 * RL.H:].cuda().view(torch.bfloat16)); prev = x_[RL.NSUF + s[:, None] - 1 - torch.arange(RL.NSUF)].cuda(); tok = ids[s].cuda()
    rec = [ST[n].top(key, tok, prev, how, M) for how in ("hid", "sfx")]; tk = torch.cat([rec[0][1], rec[1][1]], 1)          # [n, 2M, K]
    T1, TG = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(c), 64):
            x, t = m.blocks([(ids, h, P)], [c[i:i + 64]], K); T1.append(F.linear(x.to(torch.bfloat16), m.U[0]).argmax(-1)); TG.append(t)
    t1, tg = torch.cat(T1), torch.cat(TG); ok = tg >= 0
    run_ = lambda d: ((d == tg) & ok).long().cumprod(-1).sum(-1)
    a_d = run_(t1); a_r = torch.stack([run_(tk[:, b]) for b in range(2 * M)], 1)                                         # [n], [n, 2M]
    hit = (tk[..., 0] >= 0)
    # extra verified tokens of branch b: its tokens after the longest prefix it shares with the drafter's chain (only if it has a continuation)
    share = (tk == t1[:, None]).long().cumprod(-1).sum(-1); extra = torch.where(hit, K - share, 0)
    pol = {"drafter": (a_d, torch.full_like(a_d, K + 1)),
           "tree hid1": (torch.maximum(a_d, a_r[:, 0]), K + 1 + extra[:, 0]),
           "tree sfx1": (torch.maximum(a_d, a_r[:, M]), K + 1 + extra[:, M]),
           "tree hid1+sfx1": (torch.maximum(a_d, torch.maximum(a_r[:, 0], a_r[:, M])), K + 1 + extra[:, 0] + extra[:, M]),
           "tree all 8": (torch.maximum(a_d, a_r.max(1).values), K + 1 + extra.sum(1)),
           "recall only (hid1, else drafter)": (torch.where(hit[:, 0], a_r[:, 0], a_d), torch.full_like(a_d, K + 1)),
           "oracle depth (drafter, verify a+1)": (a_d, torch.clamp(a_d + 1, max=K + 1))}
    return {k: walk(a.cpu().numpy(), cst.cpu().numpy()) for k, (a, cst) in pol.items()}


R = {n: [run(n, j) for j in range(min(NT, len(load(n)["test"])))] for n in ALL}
json.dump(R, open(OUT + f"{fold}_nt{NT}.json", "w")); print(f"scored {time.time() - t0:.0f}s", flush=True)
pols = list(R[ALL[0]][0]); g = lambda pol, ns: sum(r[pol][0] for n in ns for r in R[n]) / sum(r[pol][1] for n in ns for r in R[n])
vt = lambda pol, ns: sum(r[pol][2] for n in ns for r in R[n]) / sum(r[pol][0] for n in ns for r in R[n])
for pol in pols:
    print(f"[tree] {fold} {pol:36s} tau all {g(pol, ALL):.3f} ({100 * (g(pol, ALL) / g('drafter', ALL) - 1):+5.1f}%)  verified tokens per output token {vt(pol, ALL):.2f} | "
          + " ".join(f"{n[:6]} {100 * (g(pol, [n]) / g('drafter', [n]) - 1):+.0f}" for n in ALL), flush=True)
