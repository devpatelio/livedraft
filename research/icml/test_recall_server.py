"""Run on a GPU. The server's Recall must find the rows that the simulation's Store finds and pick the tokens that the simulation's pointer picks,
when requests of several adapters run together, with rejected drafts, chunked prompts and reused slots."""
import importlib.util, sys, torch, torch.nn.functional as F
from common import *; import pointer as PT, recall_lib as RL
sp = importlib.util.spec_from_file_location("srv", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/recall.py"); srv = importlib.util.module_from_spec(sp); sp.loader.exec_module(srv)
torch.manual_seed(0); g = torch.Generator().manual_seed(0); K, H, D, L, V = 7, RL.H, 64, 160, 12; ri = lambda a, b: int(torch.randint(a, b, (1,), generator=g))
mu = torch.randn(H).cuda(); B = torch.linalg.qr(torch.randn(H, D).cuda())[0]; pm = PT.Pointer().cuda(); pm.f[-1].bias.data.fill_(1.); torch.nn.init.normal_(pm.f[-1].weight, std=.5)
r = srv.Recall(mu, B, pm.state_dict(), k=K, slots=5, length=L, adapters=3, rows=4096); ST = [RL.Store(K, pmap=(mu, B)) for _ in range(3)]
new = lambda: dict(a=ri(0, 3), P=ri(3, 30), ids=torch.randint(0, V, (ri(60, L),), generator=g), h=torch.randn(L, H, generator=g).bfloat16())
free, live, todo, n_cmp, n_hit = list(range(5)), {}, [new() for _ in range(40)], 0, 0
while todo or live:
    while todo and free: q = todo.pop(); q["done"] = 0; live[free.pop(0)] = q       # `done`: rows the target has finished
    S = sorted(live); tok, pos, st, start, rej, smp, at = [], [], [], [0], [], [], []
    for s in S:
        q = live[s]; n = len(q["ids"]); d = q["done"]
        if d < q["P"]: c, bad = min(q["P"] - d, 9), 0
        else: good = min(ri(1, K + 2), n - 1 - d); bad = ri(0, K + 1); c = good + bad
        idx = torch.arange(d, d + c); t = q["ids"][idx.clamp(max=n - 1)].clone(); x = q["h"][idx.clamp(max=L - 1)].clone()
        if bad: t[-bad:] = torch.randint(0, V, (bad,), generator=g); x[-bad:] = torch.randn(bad, H, generator=g).bfloat16()
        tok.append(t); pos.append(idx.clamp(max=L - 1)); st.append(x); start.append(start[-1] + c); rej.append(bad); q["done"] = d + c - bad; smp.append(int(q["ids"][q["done"]])); at.append(q["done"])
    cu = lambda x: torch.as_tensor(x).cuda()
    r.step(cu([live[s]["a"] for s in S]), cu(S), cu(start), cu(torch.cat(tok)), cu(torch.cat(pos)), cu(torch.cat(st)), cu(rej), cu(smp))
    logits = torch.randn(len(S) * K, V).cuda() * 3; out = r.raise_logits(logits); pick = out.argmax(-1).view(len(S), K); assert torch.allclose(out.exp().sum(-1).log(), out.logsumexp(-1), atol=1e-3)
    for i, s in enumerate(S):
        q = live[s]; e = at[i]; store = ST[q["a"]]
        if q["done"] < q["P"] or not store.n: continue
        lp = logits.view(len(S), K, V)[i:i + 1].log_softmax(-1); l1, t1 = lp.max(-1); key = store.enc(q["h"][e - 1:e].cuda()); sc, tk = store.top(key, cu([smp[i]]), torch.zeros(1, RL.NSUF, dtype=torch.long).cuda(), "hid", 4)
        assert torch.allclose(sc[0], r.hit_score[i], atol=1e-2) and torch.equal(tk[0], r.hit_tok[i].long()), (sc, r.hit_score[i]); lpc = lp.gather(2, tk.clamp(min=0).transpose(1, 2)).transpose(1, 2)
        x, ok = PT.feats(l1, t1, lpc, sc, torch.zeros_like(sc), tk); assert torch.equal(pm.choose(x, ok, tk, l1, t1, lpc)[0], pick[i]); n_cmp += 1; n_hit += int((pick[i] != t1[0]).any())
    for s in S:
        q = live[s]
        if q["done"] >= len(q["ids"]) - 1: r.finish(s, q["a"], q["P"]); ST[q["a"]].add(q["ids"], F.pad(q["h"][:len(q["ids"])].float(), (4 * H, 0)).bfloat16().view(torch.int16), q["P"], 0); del live[s]; free.append(s)
assert [int(x) for x in r.head] == [s.n for s in ST]; print(f"ok: {n_cmp} lookups equal, {n_hit} of them changed the draft; rows {[s.n for s in ST]}")
