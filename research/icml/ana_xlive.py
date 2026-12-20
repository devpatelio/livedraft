"""ana_xlive.py: live training served end to end on Llama-3.1-8B and Gemma-4-12B (xlive.py runs on the changing fleet, xlive_trace.py seed 0).
Per target, rate and arm (trained once / live / pooled offline on every adapter): tau from vLLM's counters over the whole stream and over its second half,
output tok/s, latency, and per-token decoding time (seconds per output token after the first, pooled over requests) for the history's adapters and for
the adapters that arrive later. tau in windows of 10 % of the stream for the figure. Writes icml/live/xlive.json."""
import glob, json, os, re, statistics as st
import numpy as np
X = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/xlive/"; Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/"; out = {}


def tau(ms, t0, t1):
    a = min(ms, key=lambda m: abs(m["t"] - t0)); b = min(ms, key=lambda m: abs(m["t"] - t1))
    d = b["spec_decode_num_drafts"] - a["spec_decode_num_drafts"]; return 1 + (b["spec_decode_num_accepted_tokens"] - a["spec_decode_num_accepted_tokens"]) / d if d > 0 else float("nan")


for f in sorted(glob.glob(X + "xl_*_r*_*_*.summary.json")):
    s = json.load(open(f)); m = re.match(r"xl_(llama|gemma)_r(\d+)_(once|live160|live|pooled)_(\d+)", s["tag"])
    if not m: continue
    T, rate, arm, run = m.groups(); r = json.load(open(X + s["tag"] + ".json")); ms = r["metrics"]; end = ms[-1]["t"]
    meta = json.load(open(f"/mnt/work/dev_patel/lora_research/data/fleet_trace/{T}_s0/stream.json")); H = set(meta["history"])
    q = [x for x in r["requests"] if not x["error"] and x["first_token"] and x["tokens"] > 1]
    spt = lambda g: sum(x["done"] - x["first_token"] for x in g) / sum(x["tokens"] - 1 for x in g)
    win = [tau(ms, end * k / 10, end * (k + 1) / 10) for k in range(10)]
    la = np.array([x["done"] - x["sent"] for x in q])
    row = dict(run=int(run), tau=s["tau"], tau_second_half=tau(ms, end / 2, end), tok_s=s["tok_s"], lat_p50=float(np.median(la)), lat_mean=float(la.mean()), lat_p99=float(np.percentile(la, 99)),
               ttft_p99=s["ttft_p99"], tpot_p50=s["tpot_p50"], spt_history=spt([x for x in q if x["adapter"] in H]), spt_arrivals=spt([x for x in q if x["adapter"] not in H]), windows=win, n=s["n"], errors=s["errors"], swaps=s["swaps"])
    tl = X + s["tag"] + ".trainer.log"
    if os.path.exists(tl):
        steps = [int(z) for z in re.findall(r"step (\d+),", open(tl).read())]; row["trainer_steps_logged"] = max(steps) if steps else 0
    out.setdefault(T, {}).setdefault(rate, {}).setdefault(arm, []).append(row)
for T in out:
    for rate in sorted(out[T], key=int):
        once = out[T][rate].get("once")
        for arm, rows in out[T][rate].items():
            g = lambda k: st.mean(x[k] for x in rows)
            rel = lambda k: f" ({100 * (g(k) / st.mean(x[k] for x in once) - 1):+.1f}%)" if once and arm != "once" else ""
            taus = " / ".join("%.3f" % x["tau"] for x in rows)
            print(f"{T:6s} {rate:>3s} req/s {arm:7s} n={len(rows)} tau {taus} mean {g('tau'):.3f}{rel('tau')}  second half {g('tau_second_half'):.3f}{rel('tau_second_half')}"
                  f"  tok/s {g('tok_s'):.0f}  latency p50 {g('lat_p50'):.2f}{rel('lat_p50')} mean {g('lat_mean'):.2f} p99 {g('lat_p99'):.1f}  TPOT p50 {g('tpot_p50'):.2f} ms"
                  f"  s/tok history {1e3 * g('spt_history'):.2f}{rel('spt_history')} arrivals {1e3 * g('spt_arrivals'):.2f}{rel('spt_arrivals')}  swaps {g('swaps'):.0f}" + (f" steps≥{g('trainer_steps_logged'):.0f}" if "trainer_steps_logged" in rows[0] else ""))
json.dump(out, open(Q + "xlive.json", "w"), indent=1)
