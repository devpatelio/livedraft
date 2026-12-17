"""The changing fleet of the paper: build(seed) -> S (tenant, adapter, part, index, n-th request of the adapter), H known, N arrivals, HR history rows, AL."""
import json, random, collections
from common import W, LLAMA


def build(seed, NR=3600):
    P_ = ["remora", "medical", "esgpt", "homeomix", "magicoder", "worker", "thinksafe", "torch", "threads", "thinking", "reasongen", "inquirer", "tmf", "ifollow"]; S_ = ["pirate", "json", "terse", "chinese"]
    V2 = {"homeomix": "homeopure", "magicoder": "codegrpo", "pirate": "french"}; QUIET = {"remora", "chinese", "json"}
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
        t = rng.choices(act, [1 / (r + 1) ** 1.2 for r in range(len(act))])[0]; a = cur[t]; p, j = sup[a].pop(); S.append((t, a, p, j, cnt[a])); cnt[a] += 1
    return S, H, N, [(n, p, j) for n in H for p, j in SP[n]["hist"]], AL, upd
