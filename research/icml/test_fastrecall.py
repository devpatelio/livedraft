"""test_fastrecall.py: (1) FastRecall.select == argmax(Recall.raise_logits) on the same hits; (2) with buckets that never overflow, FastRecall finds
what the full scan finds; (3) with small buckets, each keeps exactly its latest `ways` rows; (4) GPU time per engine step against vLLM's argmax."""
import importlib.util, sys, time, torch
sp = importlib.util.spec_from_file_location("srv", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/recall.py"); srv = importlib.util.module_from_spec(sp); sp.loader.exec_module(srv)
PTR = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/serve/ptr_d64_s0.pt"; f = torch.load(PTR, map_location="cpu", weights_only=True); torch.manual_seed(0); cu = dict(device="cuda")
V, H = 151936, 4096
# (1) selection
for K in (7, 3):
    old = srv.Recall(f["mean"], f["basis"], f["pointer"], k=K, slots=64, length=512, adapters=2, rows=64, depth=7); new = srv.FastRecall(f["mean"], f["basis"], f["pointer"], k=K, slots=64, length=512, adapters=2, depth=7)
    for trial in range(20):
        n = 64; L = (torch.randn(n * K, V, **cu) * 3).bfloat16(); top = L.argmax(-1).view(n, K)
        tk = torch.randint(0, V, (n, 4, K), **cu); tk = torch.where(torch.rand(n, 4, K, **cu) < .5, top[:, None].expand(-1, 4, -1), tk)   # recalled tokens often agree with the drafter
        tk = torch.where(torch.rand(n, 4, 1, **cu) < .3, -1, tk); sc = torch.where(tk[..., 0] >= 0, torch.rand(n, 4, **cu), -1.)
        for r in (old, new): r.hit_tok[:n] = tk.int(); r.hit_score[:n] = sc
        a, b = old.raise_logits(L).argmax(-1), new.select(L); assert torch.equal(a, b), (trial, (a != b).sum()); top, arg, lse = srv.row_stats(L)
        assert torch.equal(arg, L.argmax(-1)) and torch.allclose(lse, L.float().logsumexp(-1), atol=1e-3) and torch.equal(top, L.float().max(-1).values)
        new.compile(); assert torch.equal(new.select(L), b), "compiled select differs"
    print(f"(1) k={K}: select equals argmax(raise_logits), changed {(b != L.argmax(-1)).sum()} of {n * K} tokens in the last trial")
# (2) + (3) lookups through the same random serving loop as test_recall_server.py
def serve(rs, adapters=3, slots=5, Lmax=160, Vs=12, reqs=40, seed=0, check=None):
    g = torch.Generator().manual_seed(seed); ri = lambda a, b: int(torch.randint(a, b, (1,), generator=g)); K = rs[0].k
    new = lambda: dict(a=ri(0, adapters), P=ri(3, 30), ids=torch.randint(0, Vs, (ri(60, Lmax),), generator=g), h=torch.randn(Lmax, H, generator=g).bfloat16())
    free, live, todo, nc = list(range(slots)), {}, [new() for _ in range(reqs)], 0
    while todo or live:
        while todo and free: q = todo.pop(); q["done"] = 0; live[free.pop(0)] = q
        S = sorted(live); tok, pos, st, start, rej, smp = [], [], [], [0], [], []
        for s in S:
            q = live[s]; n = len(q["ids"]); d = q["done"]
            if d < q["P"]: c, bad = min(q["P"] - d, 9), 0
            else: good = min(ri(1, K + 2), n - 1 - d); bad = ri(0, K + 1); c = good + bad
            idx = torch.arange(d, d + c); t = q["ids"][idx.clamp(max=n - 1)].clone(); x = q["h"][idx.clamp(max=Lmax - 1)].clone()
            if bad: t[-bad:] = torch.randint(0, Vs, (bad,), generator=g); x[-bad:] = torch.randn(bad, H, generator=g).bfloat16()
            tok.append(t); pos.append(idx.clamp(max=Lmax - 1)); st.append(x); start.append(start[-1] + c); rej.append(bad); q["done"] = d + c - bad; smp.append(int(q["ids"][q["done"]]))
        c_ = lambda x: torch.as_tensor(x).cuda()
        for r in rs: r.step(c_([live[s]["a"] for s in S]), c_(S), c_(start), c_(torch.cat(tok)), c_(torch.cat(pos)), c_(torch.cat(st)), c_(rej), c_(smp))
        if check: nc += check(rs, len(S))
        for s in S:
            q = live[s]
            if q["done"] >= len(q["ids"]) - 1:
                for r in rs: r.finish(s, q["a"], q["P"])
                del live[s]; free.append(s)
    return nc
def same(rs, n):
    a, b = rs; sa, sb = a.hit_score[:n], b.hit_score[:n]; assert torch.allclose(sa, sb, atol=1e-2), (sa, sb)
    return int((sa[:, 0] > -1).sum())      # equal scores (above); tokens are not compared: this loop makes many exact ties
mk = lambda cls, **kw: cls(f["mean"], f["basis"], f["pointer"], k=7, slots=5, length=160, adapters=3, **kw)
fr = mk(srv.FastRecall, ways=2048, buckets=13); fr.compile(); print("(2) lookups equal to the full scan (compiled):", serve([mk(srv.Recall, rows=8192), fr], check=same))
# (3) eviction: replay what finish() stored, with a python reference of each bucket's latest rows
r = mk(srv.FastRecall, ways=4, buckets=5); r.compile(); ref = {}; orig = r.finish
def fin(slot, store, P):
    end = int(r.live_len[slot]); t = r.live_tok[slot].tolist() + [-1] * 8
    for p in range(max(P - 2, 0), end - 1):
        nxt = [t[p + 1 + i] if p + 1 + i < end else -1 for i in range(8)]
        if nxt[0] >= 0: ref.setdefault((store, nxt[0] % 5), []).append(nxt)
    orig(slot, store, P)
r.finish = fin; serve([r], reqs=25, seed=3)
for (a, b), rows in ref.items():
    got = sorted(map(tuple, r.tok[a, b * 4:(b + 1) * 4].tolist())); want = sorted(map(tuple, rows[-4:])); want += [(-1,) * 8] * (4 - len(want)); assert got == sorted(want), (a, b, got, want)
print(f"(3) every bucket holds its latest rows ({len(ref)} buckets checked)")
# (4) timing at 64 requests, full stores
def t(name, fn, n=200):
    for _ in range(10): fn()
    torch.cuda.synchronize(); a = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f"(4) {name:44s} {1e6 * (time.perf_counter() - a) / n:8.1f} us", flush=True)
for K in (7, 3):
    R = 64; r = srv.FastRecall(f["mean"], f["basis"], f["pointer"], k=K, slots=R, length=10752, adapters=32, ways=32, buckets=2048, depth=7); r.compile(); r.key.normal_(); r.tok.random_(0, 2000); n = R * (K + 1)
    stores, slots = torch.randint(0, 24, (R,), **cu), torch.arange(R, **cu); starts = torch.arange(R + 1, **cu) * (K + 1); pos = (torch.arange(K + 1, **cu) + 500).repeat(R); tok = torch.randint(0, 2000, (n,), **cu); st = torch.randn(n, H, **cu).bfloat16(); rej = torch.randint(0, K + 1, (R,), **cu); smp = torch.randint(0, 2000, (R,), **cu)
    L = (torch.randn(R * K, V, **cu) * 3).bfloat16(); print(f"(4) k={K}, {R} requests, {r.bytes() / 2**30:.2f} GiB of stores")
    t("lookup step()", lambda: r.step(stores, slots, starts, tok, pos, st, rej, smp)); t("select() (incl. one pass over logits)", lambda: r.select(L)); t("vLLM's own argmax (baseline)", lambda: L.argmax(-1)); t("row_stats alone", lambda: srv.row_stats(L))
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): r.select(L); r.step(stores, slots, starts, tok, pos, st, rej, smp)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g): r.step(stores, slots, starts, tok, pos, st, rej, smp); out = r.select(L)
    t("step() + select() in a CUDA graph", g.replay); ga = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ga): o2 = L.argmax(-1)
    t("argmax in a CUDA graph (baseline)", ga.replay); t("finish() (host + GPU)", lambda: r.finish(0, 1, 100), 50)
