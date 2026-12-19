"""ana_broad.py: the broad offline control on the changing fleet. The broad drafter (inherit.py all pooled) was trained offline on every adapter's training rows,
future adapters included, so it has seen the stream's training-row prompts; only the stream's held-out ("test") rows are fair to it. tau over those rows, per seed:
once / live from the history drafter (what FleetSpec starts from) and once / live from the broad drafter. TARGET as in common.py."""
import json, os
import fleet_stream
from common import out, LLAMA, GEMMA
D = out("lorafleet"); INI = "inh_" + ("llama_" if LLAMA else "gemma_" if GEMMA else "") + "all_pooled_k7_s0"
arms = {"once, history": "shared_lr0.001_r32_s{}_stop0.json", "live, history": "shared_lr0.001_r32_s{}.json",
        "once, broad offline": "shared_lr0.001_r32_s{}_stop0_init" + INI + ".json", "live, broad offline": "shared_lr0.001_r32_s{}_init" + INI + ".json"}
res = {}
for s in range(3):
    S = fleet_stream.build(s, 3600)[0]; part = [p for _, _, p, _, _ in S]
    for a, pat in arms.items():
        f = D + pat.format(s)
        if not os.path.exists(f): continue
        st = json.load(open(f))["stream"]; assert len(st) <= len(part)
        for sel in ("test", "all"):
            z = [r for r, p in zip(st, part) if sel == "all" or p == "test"]; res.setdefault(a, {}).setdefault(sel, {})[s] = sum(r[4] for r in z) / sum(r[5] for r in z)
for a, v in res.items(): print(f"{a:22s} held-out rows " + " ".join(f"s{s} {t:.3f}" for s, t in sorted(v["test"].items())) + "  | all rows " + " ".join(f"s{s} {t:.3f}" for s, t in sorted(v["all"].items())))
json.dump(res, open(D + "broad.json", "w"))
