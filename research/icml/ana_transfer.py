"""Transfer tables from fleetx and donors runs. Numbers are tau ratios; intervals are paired bootstraps over requests within tenant."""
import json, glob, math, os, collections, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; L = lambda f: json.load(open(f)); rng = np.random.default_rng(0)


def ratio(a, b, ten, B=2000):
    """geometric mean over tenants of pooled tau(a)/tau(b); a, b: [n, 2] tokens and steps of the same requests"""
    ten = np.array(ten); pt, bs = [], np.zeros(B)
    for t in np.unique(ten):
        i = np.where(ten == t)[0]; x, y = a[i], b[i]; pt.append(math.log(x[:, 0].sum() / x[:, 1].sum() * y[:, 1].sum() / y[:, 0].sum()))
        w = rng.integers(0, len(i), (B, len(i))); s = lambda z, c: z[:, c][w].sum(1); bs += np.log(s(x, 0) / s(x, 1) * s(y, 1) / s(y, 0))
    k = len(pt); lo, hi = np.percentile(bs / k, [2.5, 97.5]); e = lambda v: 100 * (math.exp(v) - 1); return f"{e(sum(pt) / k):+5.2f}% [{e(lo):+.2f}, {e(hi):+.2f}]"


for s in (0, 1, 2):
    R = {os.path.basename(f)[:-len(f"_s{s}.json")]: L(f) for f in glob.glob(Q + f"fleetx/*_s{s}.json")}
    if not {"once", "live", "others0", "others1", "histonly"} <= set(R): continue
    get = lambda a, h: np.array([r[4:6] for r in R[a]["stream"] if r[0] in h], float); both = lambda a: np.concatenate([get(a if a in ("once", "live", "histonly") else a + str(h), set(R["others" + str(h)]["held"])) for h in (0, 1)])
    ten = [r[0] for h in (0, 1) for r in R["once"]["stream"] if r[0] in set(R["others" + str(h)]["held"])]; arms = ["histonly", "others", "live"] + (["donly"] if {"donly0", "donly1"} <= set(R) else [])
    print(f"seed {s}: arriving tenants ({len(set(ten))} tenants, {len(ten)} requests), tau vs trained once"); [print(f"   {a:9s}{ratio(both(a), both('once'), ten)}") for a in arms]
    print("   transfer = others vs histonly ", ratio(both("others"), both("histonly"), ten), "| own traffic = live vs others", ratio(both("live"), both("others"), ten))
D = {}
for f in glob.glob(Q + "donors/*_s*.json"): x = L(f); D[(x["donor"], x["seed"])] = x["res"]
sd = [s for s in (0, 1) if len([1 for k in D if k[1] == s]) == 22]
if sd:
    names = [n for n in D[("none", sd[0])]]; T = lambda d, r: np.mean([math.log(sum(a for a, _ in D[(d, s)][r]) / sum(b for _, b in D[(d, s)][r]) * sum(b for _, b in D[("none", s)][r]) / sum(a for a, _ in D[("none", s)][r])) for s in sd])
    M = np.array([[100 * (math.exp(T(d, r)) - 1) for r in names] for d in names]); np.save(Q + "donors/matrix.npy", M); print("donor (row) -> recipient (column), % tau vs no training; seeds", sd); print(" " * 10 + " ".join(f"{n[:6]:>6s}" for n in names)); [print(f"{d[:9]:10s}" + " ".join(f"{v:6.1f}" for v in M[i])) for i, d in enumerate(names)]
    off = M[~np.eye(len(M), dtype=bool)]; print(f"diagonal mean {np.diag(M).mean():.1f}%, off-diagonal mean {off.mean():.1f}%, median {np.median(off):.1f}%, share negative {100 * (off < 0).mean():.0f}%")
