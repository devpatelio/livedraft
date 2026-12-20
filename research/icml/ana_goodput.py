"""ana_goodput.py: SLO goodput on WildChat trace A from the paper's existing per-request logs. A request meets the SLO if its time to first token is at most
TTFT and its mean time per output token after the first at most TPOT (timed-out or failed requests miss). Goodput = requests meeting the SLO per second of trace,
summed over the servers a GPU budget buys. Two GPUs: (a) two servers with drafters trained once, each taking half the trace (the 0.5x runs replay a random half);
(b) two servers each training live on its own GPU (0.5x live runs); (c) one server and a dedicated trainer GPU (full trace). One GPU: trained once vs live on the serving GPU."""
import json, itertools
L = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/logs/rp_"; DUR = 2.4 * 3600
CFG = {"EAGLE-3": {"1 GPU, trained once": [("A_fix", 1)], "1 GPU, live on it": [("A_share_lora_lr3e4", 1)],
                   "2 GPUs, two trained-once servers": [("A05_fix", 2)], "2 GPUs, two live servers": [("A05_share_lora", 2)], "2 GPUs, server + trainer GPU": [("A_own_lora_lr3e4", 1)]},
       "DFlash": {"1 GPU, trained once": [("Lt_once", 1)], "1 GPU, live on it": [("Ad3_share_lora_e160", 1)],
                  "2 GPUs, two trained-once servers": [("Ad3_fix_k05", 2)], "2 GPUs, two live servers": [("Ad3_share_lora_k05_e160", 2)], "2 GPUs, server + trainer GPU": [("Ad3_lora_own", 1)]}}
SLOS = [(0.25, .008), (0.5, .010), (0.5, .012), (1, .015), (2, .030), (10, .050)]
out = {}
for dr, cfgs in CFG.items():
    print(f"== {dr}: goodput (requests/s meeting the SLO) | share of requests meeting it; SLO = (TTFT s, TPOT ms)")
    for name, runs in cfgs.items():
        row = []
        for ttft, tpot in SLOS:
            good = tot = 0
            for tag, mult in runs:
                rs = [json.loads(l) for l in open(L + tag + ".requests.jsonl")]
                ok = sum(1 for r in rs if not r["error"] and r["done"] and r["first_token"] is not None and r["first_token"] - r["sent"] <= ttft and (r["tokens"] < 2 or (r["done"] - r["first_token"]) / (r["tokens"] - 1) <= tpot))
                good += mult * ok; tot += mult * len(rs)
            row.append((good / DUR, good / tot))
        out.setdefault(dr, {})[name] = row
        print(f"  {name:34s} " + "  ".join(f"({t},{int(p*1000)}): {g:5.2f}/s {100*s:5.1f}%" for (t, p), (g, s) in zip(SLOS, row)))
json.dump(out, open("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/goodput.json", "w"), indent=1)
