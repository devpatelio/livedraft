"""tpb_table.py: write the fixed-batch table (live/tpb.json from ana_tpb.py) into the paper between the %TPBTABLE-BEGIN / %TPBTABLE-END markers."""
import json, statistics as st
d = json.load(open("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/live/tpb.json")); ms = ["1", "2", "5", "10", "20"]
def cell(T, m):
    v = d.get(T, {}).get(m)
    if not v: return "--"
    x = [100 * (g - 1) for g in v["vs_default"]]; return f"{st.mean(x):+.2f}\\%" + (f" ({len(x)})" if len(x) > 1 else "")
rows = [f"{name} & " + " & ".join(cell(T, m) for m in ms) + "\\\\" for T, name in (("qwen", "Qwen3-8B"), ("llama", "Llama-3.1-8B"), ("gemma", "Gemma-4-12B"))]
tab = r"""\begin{table}[h]
\centering\small
\caption{\textbf{Fixed batch size, varying number of adapters per batch.} Change in the pooled DFlash drafter's geometric-mean $\tau$ over adapters (held-out prompts) against default random batches, when every batch of 40 sequences holds exactly $m$ adapters; same rows, same number of steps. Gemma-4-12B has 13 adapters, so no $m{=}20$. In brackets: runs averaged, when more than one.}
\label{tab:tpb}
\begin{tabular}{lccccc}
\toprule
Target & $m{=}1$ & 2 & 5 & 10 & 20\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
p = "/mnt/work/dev_patel/lora_research/livedraft-icml/fleetspec/latex/fleetspec_main.tex"; s = open(p).read()
i, j = s.index("%TPBTABLE-BEGIN\n") + len("%TPBTABLE-BEGIN\n"), s.index("\n%TPBTABLE-END")
open(p, "w").write(s[:i] + tab + s[j:]); print("\n".join(rows))
