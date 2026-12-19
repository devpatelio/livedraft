"""The changing fleet of the paper: build(seed) -> S (tenant, adapter, part, index, n-th request of the adapter), H known, N arrivals, HR history rows, AL."""
import json, random, collections
from common import W, LLAMA, GEMMA


def build(seed, NR=3600):
    P_ = ["remora", "medical", "esgpt", "homeomix", "magicoder", "worker", "thinksafe", "torch", "threads", "thinking", "reasongen", "inquirer", "tmf", "ifollow"]; S_ = ["pirate", "json", "terse", "chinese"]
    V2 = {"homeomix": "homeopure", "magicoder": "codegrpo", "pirate": "french"}; QUIET = {"remora", "chinese", "json"}
    if GEMMA: from gemma_ids import ADP; V2 = dict(coder="codemonkey", humanizer="roleplay"); QUIET = {"korean", "sql"}; P_ = [n for n in ADP if n not in V2.values()]; S_ = []
    if LLAMA: from llama_ids import ADP; V2 = dict(magicoder="lynx", metamath="limo", bitext="custsvc"); QUIET = {"svg", "gorani", "dialect"}; P_ = [n for n in ADP if n not in V2.values()]; S_ = []
    AL = P_ + S_ + list(V2.values())
    META = {n: json.load(open(W + f"feats5/{n}.json")) for n in AL}


    def split(n):
        by = collections.OrderedDict()
        for j, s in enumerate(META[n]["train"]): by.setdefault(tuple(s["ids"][:s["P"]]), []).append(j)
        g = list(by.values()); h = len(g) // 2; T = len(META[n]["test"]); te = [("test", j) for j in range(T // 2)]
        return dict(hist=[("train", j) for x in g[:h] for j in x], supply_old=[("train", x[0]) for x in g[h:]] + te, supply_new=[("train", x[0]) for x in g] + te)


    SP = {n: split(n) for n in AL}; rng = random.Random(500 + seed); H = sorted(rng.sample([n for n in P_ if n != "remora"], 6)); N = [n for n in P_ + S_ if n not in H]; rng.shuffle(N)
    arr = {n: 0 for n in H}; arr.update({n: 120 + 240 * i for i, n in enumerate(N)}); upd = {n: max(arr[n] + 500, t) for n, t in zip(sorted(V2, key=lambda n: arr[n]), (900, 1700, 2500))}
    sup = {n: list(SP[n]["supply_old" if n in H else "supply_new"]) for n in AL}
    for x in sup.values(): rng.shuffle(x)
    S = []; rank = {}; cnt = collections.Counter()
    for i in range(NR):
        if i % 600 == 0: rank = {n: rng.random() + (9 if n in QUIET else 0) for n in P_ + S_}
        cur = {n: (V2[n] if n in upd and i >= upd[n] else n) for n in arr if arr[n] <= i}; act = sorted((n for n in cur if sup[cur[n]]), key=rank.get)
        if not act: break                                                # every prompt used (only the smaller Gemma pool gets here)
        t = rng.choices(act, [1 / (r + 1) ** 1.2 for r in range(len(act))])[0]; a = cur[t]; p, j = sup[a].pop(); S.append((t, a, p, j, cnt[a])); cnt[a] += 1
    return S, H, N, [(n, p, j) for n in H for p, j in SP[n]["hist"]], AL, upd


def steady(seed, cond):
    """A fleet that keeps its incumbents: 1,392 requests, the schedule is drawn before any prompt, and nobody runs out of prompts.
    The 6 adapters of the history (the same as build(seed)) share the incumbent traffic equally from start to end. cond is the share of requests that
    goes to 6 adapters absent from the history, arriving one per sixth of the stream, e.g. "0.3"; "back0.6" has that share only in the middle third."""
    NR, META = 1392, {}; back = cond.startswith("back"); u = float(cond.removeprefix("back")); _, H, N, HR, AL, _ = build(seed); N = [n for n in N][:6]; rng = random.Random(7000 + seed)
    for n in H + N: META[n] = json.load(open(W + f"feats5/{n}.json"))
    def prompts(n):
        by = collections.OrderedDict()
        for j, s in enumerate(META[n]["train"]): by.setdefault(tuple(s["ids"][:s["P"]]), []).append(j)
        g = list(by.values()); g = g[len(g) // 2:] if n in H else g; x = [("train", v[0]) for v in g] + [("test", j) for j in range(len(META[n]["test"]))]; rng.shuffle(x); return x
    lo, hi = (NR // 3, 2 * NR // 3) if back else (0, NR); L = (hi - lo) // 6; who = []          # 1. who sends each request
    for i in range(0, NR, 8):                                                                  # blocks of 8 requests; the new adapters' count follows u without drift
        on = lo <= i < hi; done = sum(x is not None and x in N for x in who); want = round(u * (i + 8 - lo)) - done if on else 0
        b = [1] * max(0, min(8, want)); b += [0] * (8 - len(b)); rng.shuffle(b)
        for z in b:
            c = collections.Counter(who); arrived = N[:(i - lo) // L + 1] if on else []; pool = arrived if z else H
            if z: r = collections.Counter(who[-200:]); who.append(min(pool, key=lambda n: (r[n], rng.random())))      # equal rates among those that have arrived
            else: who.append(min(pool, key=lambda n: (c[n], rng.random())))
    cnt = collections.Counter(who); sup = {n: prompts(n) for n in H + N}; assert all(cnt[n] <= len(sup[n]) for n in cnt), {n: (cnt[n], len(sup[n])) for n in cnt}
    for t in range(6): b = collections.Counter(who[t * 232:(t + 1) * 232]); assert all(b[n] for n in H) and max(b[n] for n in H) - min(b[n] for n in H) <= 3, b          # incumbents stay, evenly
    k = collections.Counter(); S = []                                                          # 2. which prompt each request carries
    for n in who: p, j = sup[n].pop(); S.append((n, n, p, j, k[n])); k[n] += 1
    seen = {tuple(META[n][p][j]["ids"][:META[n][p][j]["P"]]) for n, p, j in HR if n in META}; assert len({x[1:4] for x in S}) == NR and not any(tuple(META[a][p][j]["ids"][:META[a][p][j]["P"]]) in seen for _, a, p, j, _ in S)
    return S, H, N, HR, AL, {}
