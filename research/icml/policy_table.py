"""policy_table.py: write the stopping-policy table (live/policies.json from ana_policies.py, live/trace_freeze.json from ana_trace_freeze.py) into the paper
between the %FREEZETABLE-BEGIN / %FREEZETABLE-END markers."""
import json, statistics as st
P = json.load(open("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/policies.json"))
ARMS = [("freeze 10%", "Freeze after 10\\%"), ("freeze 1/3", "Freeze after a third"), ("freeze 50%", "Freeze at half"), ("per arrival 100", "Train 100 requests after each new adapter"),
        ("per arrival 300", "Train 300 requests after each new adapter")]
COLS = [("fleet qwen", "Qwen"), ("fleet llama", "Llama"), ("fleet gemma", "Gemma")]
def cell(stream, arm):
    v = P.get(stream, {}).get(arm, {}); sh = list(v.get("share all", {}).values())
    if not sh: return "--"
    tr = list(v.get("trained", {}).values())
    return f"{100 * st.mean(sh):.0f}\\%" + (f" ({len(sh)})" if len(sh) < 3 else "")
def trained(arm):
    xs = [x for s, _ in COLS for x in P.get(s, {}).get(arm, {}).get("trained", {}).values()]
    return f"{100 * min(xs):.0f}--{100 * max(xs):.0f}\\%" if xs and round(100 * min(xs)) != round(100 * max(xs)) else (f"{100 * xs[0]:.0f}\\%" if xs else "--")
SH = {"per arrival 100": "per arrival 64", "per arrival 300": "per arrival 192"}
rows = [f"{lab} & " + " & ".join(cell(s, a) for s, _ in COLS) + f" & {trained(a)} & " + cell("shift qwen", SH.get(a, a)) + "\\\\" for a, lab in ARMS]
tab = r"""\begin{table}[h]
\centering\small
\caption{\textbf{When to stop training.} Share of the continuous live drafter's $\tau$ gain over the drafter trained once that each stopping policy keeps (simulated, mean over three seeds unless the number of seeds is given in brackets; DFlash, rank-32 LoRA). The changing fleets (3{,}600 requests; about 2{,}000 for Gemma-4-12B) and the share of update steps each policy trains; on the shifting stream (1{,}651 requests) the per-arrival windows are 64 and 192 requests, and an event is a new stage or adapter.}
\label{tab:freeze}
\begin{tabular}{lccccc}
\toprule
Policy & Qwen & Llama & Gemma & Steps trained & Shifting stream\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
p = "/mnt/work/dev_patel/lora_research/livedraft-icml/fleetspec/latex/fleetspec_main.tex"; s = open(p).read()
i, j = s.index("%FREEZETABLE-BEGIN\n") + len("%FREEZETABLE-BEGIN\n"), s.index("\n%FREEZETABLE-END")
open(p, "w").write(s[:i] + tab + s[j:]); print("\n".join(rows))
