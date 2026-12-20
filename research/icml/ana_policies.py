"""ana_policies.py: when to stop training a shared drafter LoRA. tau over the whole stream (and over its held-out rows, the only ones fair to the broad offline
drafter) for: trained once; adapt then freeze after 10 %, a third or half of the stream; per-arrival (train only for ARRIVE requests after each new adapter or
version); continuous; and the drafter trained offline on every adapter, future ones included (broad offline), alone and with live training on top.
Changing fleet on Qwen3-8B, Llama-3.1-8B and Gemma-4-12B (three seeds each), and the shifting stream on Qwen3-8B. Share of live gain = (tau - once) / (continuous - once).
Run once per target (TARGET unset, =llama, =gemma); each run updates its entries in live/policies.json."""
import json, os, statistics as st
import fleet_stream
from common import LLAMA, GEMMA
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"
tau = lambda z: sum(r[4] for r in z) / sum(r[5] for r in z)
J = Q + "live/policies.json"; old = json.load(open(J)) if os.path.exists(J) else {}; out = {}
TGT = "llama" if LLAMA else "gemma" if GEMMA else "qwen"
for tgt, P in ((TGT, "" if TGT == "qwen" else TGT + "_"),):
    D = Q + P + "lorafleet/"; INI = "inh_" + ("" if tgt == "qwen" else tgt + "_") + "all_pooled_k7_s0"
    for s in range(3):
        f = lambda x: D + f"shared_lr0.001_r32_s{s}{x}.json"
        live = f("")
        if not os.path.exists(live): continue
        n = len(json.load(open(live))["stream"]); stop = lambda frac: int(frac * n) // 8 * 8
        arms = {"once": f("_stop0"), "freeze 10%": f(f"_stop{stop(0.1)}"), "freeze 1/3": f(f"_stop{n // 3}"), "freeze 50%": f(f"_stop{stop(0.5)}"),
                "per arrival 100": f("_arrive100"), "per arrival 300": f("_arrive300"), "continuous": live,
                "broad offline": f(f"_stop0_init{INI}"), "broad offline + live": f(f"_init{INI}")}
        S, _, _, HR = fleet_stream.build(s, 3600)[:4]; S = S[:n]; part = [p for _, _, p, _, _ in S]
        def trained(arrive):  # share of the stream's 8-request steps that train under a per-arrival policy (as in lorafleet.py)
            seen, last, k = {x[0] for x in HR}, -10 ** 9, 0
            for i in range(0, n, 8):
                for _, a, _, _, _ in S[i:i + 8]:
                    if a not in seen: seen.add(a); last = i
                k += i - last < arrive
            return k / len(range(0, n, 8))
        frac = {"once": 0, "freeze 10%": stop(0.1) / n, "freeze 1/3": (n // 3) / n, "freeze 50%": stop(0.5) / n, "per arrival 100": trained(100), "per arrival 300": trained(300), "continuous": 1}
        for a, fn in arms.items():
            if not os.path.exists(fn): continue
            z = json.load(open(fn))["stream"]
            r = out.setdefault(f"fleet {tgt}", {}).setdefault(a, {}); r.setdefault("all", {})[s] = tau(z)
            if a in frac: r.setdefault("trained", {})[s] = frac[a]
            if len(part) == len(z):
                r.setdefault("held-out", {})[s] = tau([x for x, p in zip(z, part) if p == "test"])
# shifting stream (shiftlora rows: stage, ..., accepted, steps at [4], [5])
D = Q + "shiftlora/"  # trained once is the same drafter for every seed (no training), so s0 serves all
for s in (range(3) if TGT == "qwen" else ()):
    arms = {"once": "once_lr0.001_r32_s0.json", "freeze 10%": f"shared_lr0.001_r32_s{s}_stopf0.1.json", "freeze 50%": f"shared_lr0.001_r32_s{s}_stopf0.5.json",
            "per arrival 64": f"shared_lr0.001_r32_s{s}_arrive64.json", "per arrival 192": f"shared_lr0.001_r32_s{s}_arrive192.json", "continuous": f"shared_lr0.001_r32_s{s}.json"}
    for a, fn in arms.items():
        if os.path.exists(D + fn): out.setdefault("shift qwen", {}).setdefault(a, {}).setdefault("all", {})[s] = tau(json.load(open(D + fn))["res"])
for stream, arms in out.items():
    print(f"== {stream}")
    for sel in ("all", "held-out"):
        once, cont = arms.get("once", {}).get(sel, {}), arms.get("continuous", {}).get(sel, {})
        for a, v in arms.items():
            if sel not in v: continue
            seeds = sorted(v[sel]); share = [(v[sel][s] - once[s]) / (cont[s] - once[s]) for s in seeds if s in once and s in cont and cont[s] != once[s]]
            v.setdefault("share " + sel, dict(zip([s for s in seeds if s in once and s in cont], share)))
            print(f"  {sel:8s} {a:22s} " + " ".join(f"s{s} {v[sel][s]:.3f}" for s in seeds) + (f" | share of live gain {100 * st.mean(share):5.0f}% ({' / '.join(f'{100 * x:.0f}' for x in share)})" if share else "") + (f" | trains {100 * st.mean(v['trained'].values()):.0f}% of steps" if "trained" in v else ""))
old.update(out); json.dump(old, open(J, "w"), indent=1)
