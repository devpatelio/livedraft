"""ana_trace_freeze.py: adapt-then-freeze on the real server, WildChat trace A (full 2.4 h, depth 3, trainer on the serving GPU). The trainer stops after
n steps (--stop-after: about 10 % or 50 % of the continuous run's steps), publishes and quits; the server keeps the last drafter. Against the drafter trained
once and the continuous live run. tau over the whole trace and after the freeze, latency, and per-token decoding time for adapters that arrive after the
freeze. Writes live/trace_freeze.json."""
import json, statistics as st
import numpy as np
L = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/logs/rp_"; Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/"
RUNS = {"EAGLE-3": {"trained once": "A_fix", "freeze ~10%": "A_fz_e160", "freeze ~50%": "A_fz_e1104", "continuous": "A_share_lora_lr3e4"},
        "DFlash": {"trained once": "Lt_once", "freeze ~10%": "Ad3_fz_e80", "freeze ~50%": "Ad3_fz_e512", "continuous": "Ad3_share_lora_e160"}}
def tau(ms, t0=0, t1=1e9):
    a = min(ms, key=lambda m: abs(m["t"] - t0)); b = min(ms, key=lambda m: abs(m["t"] - t1)) if t1 < 1e9 else ms[-1]
    d = b["spec_decode_num_drafts"] - a["spec_decode_num_drafts"]; return 1 + (b["spec_decode_num_accepted_tokens"] - a["spec_decode_num_accepted_tokens"]) / d if d else float("nan")
out = {}
for dr, runs in RUNS.items():
    for name, tag in runs.items():
        try: d = json.load(open(L + tag + ".json"))
        except FileNotFoundError: continue
        rs = [r for r in d["requests"] if not r["error"] and r["done"]]; lat = np.array([r["done"] - r["sent"] for r in rs])
        ttft = np.array([r["first_token"] - r["sent"] for r in rs if r["first_token"] is not None])
        out.setdefault(dr, {})[name] = r = dict(tag=tag, n=len(rs), tau=tau(d["metrics"]), lat_p50=float(np.median(lat)), lat_mean=float(lat.mean()), lat_p99=float(np.percentile(lat, 99)), ttft_p99=float(np.percentile(ttft, 99)),
                                                 tau_second_half=tau(d["metrics"], d["metrics"][-1]["t"] / 2))
        print(f"{dr:8s} {name:14s} tau {r['tau']:.3f} (second half {r['tau_second_half']:.3f})  latency p50 {r['lat_p50']:.1f} s mean {r['lat_mean']:.1f} p99 {r['lat_p99']:.0f}  TTFT p99 {r['ttft_p99']:.0f} s")
# per-adapter decoding speed (seconds per output token after the first, pooled over the adapter's requests) for adapters whose first request comes after
# the freeze; the freeze time is when the trainer logged "stopped", relative to the replay's start (its end minus the last metrics time)
import os, re, datetime
def secs(hms): h, m, x = map(int, hms.split(":")); return h * 3600 + m * 60 + x
for dr, runs in RUNS.items():
    base = runs["trained once"]; reqs = {}
    for name, tag in runs.items():
        if os.path.exists(L + tag + ".json") and os.path.exists(L + tag + ".requests.jsonl"): reqs[name] = [json.loads(l) for l in open(L + tag + ".requests.jsonl")]
    if "trained once" not in reqs: continue
    first = {}
    for r in sorted(reqs["trained once"], key=lambda r: r["sent"]): first.setdefault(r["adapter"], r["sent"])
    def spt(rs, a):
        z = [r for r in rs if r["adapter"] == a and not r["error"] and r["done"] and r["first_token"] is not None and r["tokens"] > 1]
        return sum(r["done"] - r["first_token"] for r in z) / sum(r["tokens"] - 1 for r in z)
    for name, tag in runs.items():
        if not tag.startswith(("A_fz", "Ad3_fz")) or name not in reqs: continue
        stop = re.findall(r"(\d\d:\d\d:\d\d) livedraft: stopped after", open(L.replace("rp_", "tr_") + tag + ".log").read())
        end = datetime.datetime.fromtimestamp(os.path.getmtime(L + tag + ".log")); start = secs(end.strftime("%H:%M:%S")) - json.load(open(L + tag + ".json"))["metrics"][-1]["t"]
        tf = secs(stop[-1]) - start; late = [a for a, t in first.items() if t > tf]
        if not late: continue
        sp = {k: [spt(reqs["trained once"], a) / spt(reqs[k], a) for a in late] for k in (name, "continuous") if k in reqs}
        out[dr][name].update(freeze_s=tf, freeze_frac=tf / json.load(open(L + tag + ".json"))["metrics"][-1]["t"], late_adapters=len(late), **{f"late_speedup_vs_once_{k}": float(st.median(v)) for k, v in sp.items()})
        print(f"{dr:8s} {name:14s} froze at {tf:.0f} s ({100 * out[dr][name]['freeze_frac']:.0f}% of the trace); {len(late)} adapters arrive later: median speed-up over trained once " + ", ".join(f"{k} {st.median(v):.3f}" for k, v in sp.items()) + f"; frozen faster than once on {sum(x > 1 for x in sp[name])} / {len(late)}")
json.dump(out, open(Q + "trace_freeze.json", "w"), indent=1)
