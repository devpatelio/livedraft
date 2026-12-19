"""paper_tables.py: writes the appendix tables of the ICML follow-ups (other targets, broad offline, Q/O LoRA, per-adapter speed-ups) from the result files into
fleetspec/latex/fleetspec_main.tex, between the markers "% BEGIN generated tables" and "% END generated tables". Rerun after new results land."""
import glob, json, math, os, statistics as st
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../fleetspec/latex/fleetspec_main.tex")
f3 = lambda x: "--" if x is None else f"{x:.3f}"; pct = lambda x: "--" if x is None else f"{100 * x:+.1f}\\%"


def serve(T, arm, c):
    v = [json.load(open(f)) for f in glob.glob(Q + f"{T}_serve/{arm}_c{c}_r*.json")]
    return (st.mean(x["tok_s"] for x in v), st.mean(x["tau"] for x in v), len(v)) if v else (None, None, 0)


def fleet(T, pat):
    d = Q + ("" if T == "qwen" else T + "_") + "lorafleet/"; out = []
    for s in range(3):
        f = d + pat.format(s)
        if os.path.exists(f): r = json.load(open(f))["stream"]; out.append(sum(x[4] for x in r) / sum(x[5] for x in r))
        else: out.append(None)
    return out


rows = []
# other targets: serving
rows.append(r"""\begin{table}[h]
\centering\small
\caption{\textbf{Serving on two more targets.} Stock vLLM 0.33, one H100, every adapter's held-out prompts in mixed batches (Llama: 21 adapters, 2{,}543 timed requests; Gemma: 13 adapters, 702), greedy, at most 384 tokens, DFlash with 7 drafts. Output tokens per second (speed-up over plain decoding) and $\tau$; mean over runs.}
\label{tab:targets}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrr}
\toprule
 & & \multicolumn{2}{c}{Llama-3.1-8B} & \multicolumn{2}{c}{Gemma-4-12B}\\
In flight & Drafter & tok/s & $\tau$ & tok/s & $\tau$\\
\midrule""")
for c in (64, 16):
    pl = {T: serve(T, "plain", c)[0] for T in ("llama", "gemma")}
    for i, (arm, lab) in enumerate((("plain", "None"), ("public", "Public, frozen"), ("history", "Trained once (history)"), ("pooled", "Pooled, all adapters"))):
        cells = []
        for T in ("llama", "gemma"):
            t, ta, n = serve(T, arm, c)
            cells += ["--", "--"] if t is None else [f"{t:,.0f} ({t / pl[T]:.2f}$\\times$)".replace(",", "{,}") if arm != "plain" else f"{t:,.0f}".replace(",", "{,}"), "--" if arm == "plain" else f"{ta:.3f}"]
        rows.append(f"{c if i == 0 else ''} & {lab} & " + " & ".join(cells) + r"\\")
    if c == 64: rows.append(r"\midrule")
rows.append(r"""\bottomrule
\end{tabular}
\end{table}
""")
# other targets: fleet
rows.append(r"""\begin{table}[h]
\centering\small
\caption{\textbf{The changing fleet on three targets.} Live rank-32 LoRA on the drafter, LR $10^{-3}$, seeds 0/1/2; change in $\tau$ over the drafter trained once on the history, for one shared LoRA and one LoRA per adapter.}
\label{tab:fleet3}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lll}
\toprule
Target & Shared & Per adapter\\
\midrule""")
for T, lab in (("qwen", "Qwen3-8B"), ("llama", "Llama-3.1-8B"), ("gemma", "Gemma-4-12B")):
    o, sh, ow = fleet(T, "shared_lr0.001_r32_s{}_stop0.json"), fleet(T, "shared_lr0.001_r32_s{}.json"), fleet(T, "own_lr0.001_r32_s{}.json")
    g = lambda a: " / ".join("--" if x is None or y is None else f"{100 * (x / y - 1):+.1f}" for x, y in zip(a, o))
    rows.append(f"{lab} & {g(sh)} & {g(ow)}" + r"\\")
rows.append(r"""\bottomrule
\end{tabular}
\end{table}
""")
# broad offline
B = {T: json.load(open(Q + ("" if T == "qwen" else T + "_") + "lorafleet/broad.json")) for T in ("qwen", "llama", "gemma") if os.path.exists(Q + ("" if T == "qwen" else T + "_") + "lorafleet/broad.json")}
rows.append(r"""\begin{table}[h]
\centering\small
\caption{\textbf{Broad offline training against live training} on the changing fleet. \emph{Broad} is trained offline on every adapter's training rows, including adapters that arrive later; since it has seen the prompts the stream replays, $\tau$ is over the stream's held-out requests only. Seeds 0/1/2.}
\label{tab:broad}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lllll}
\toprule
Target & Once & Live & Broad, once & Broad, live\\
\midrule""")
for T, lab in (("qwen", "Qwen3-8B"), ("llama", "Llama-3.1-8B"), ("gemma", "Gemma-4-12B")):
    if T not in B: continue
    cell = lambda a: "/".join(f3(B[T].get(a, {}).get("test", {}).get(str(s))) for s in range(3))
    rows.append(f"{lab} & " + " & ".join(cell(a) for a in ("once, history", "live, history", "once, broad offline", "live, broad offline")) + r"\\")
rows.append(r"""\bottomrule
\end{tabular}
\end{table}
""")
# Q/O LoRA
rows.append(r"""\begin{table}[h]
\centering\small
\caption{\textbf{LoRA maps that keep the cached context valid.} Share of the all-linear LoRA's live gain over training once that a LoRA on the query and output maps (q,o) or on those and the MLP keeps; changing fleet: mean over seeds with both runs; shifting stream: mean of three seeds.}
\label{tab:qo}
\begin{tabular}{lrrr}
\toprule
Stream & q,o & q,o (LR $3{\times}10^{-3}$) & q,o + MLP\\
\midrule""")
def kept(T, pat):
    o, a, x = fleet(T, "shared_lr0.001_r32_s{}_stop0.json"), fleet(T, "shared_lr0.001_r32_s{}.json"), fleet(T, pat)
    v = [(xx - oo) / (aa - oo) for oo, aa, xx in zip(o, a, x) if None not in (oo, aa, xx)]
    return f"{100 * st.mean(v):.0f}\\%" if v else "--"
for T, lab in (("qwen", "Qwen fleet"), ("llama", "Llama fleet")):
    rows.append(f"{lab} & {kept(T, 'shared_lr0.001_r32_s{}_mapsqo.json')} & {kept(T, 'shared_lr0.003_r32_s{}_mapsqo.json')} & {kept(T, 'shared_lr0.001_r32_s{}_mapsqomlp.json')}" + r"\\")
import re
SH = {}
for f in glob.glob(Q + "logs/*.log"):
    for l in open(f, errors="ignore"):
        m = re.match(r"\[shiftlora\] (\w+) (?:maps (\w+) )?lr([\d.e-]+) r32 s(\d) (?:order 01234 )?steps.* all ([\d.]+)", l)
        if m: SH[(m[1], m[2] or "all", float(m[3]), int(m[4]))] = float(m[5])
once = SH.get(("once", "all", 0.001, 0)); base = st.mean(SH[("shared", "all", 0.001, s)] for s in range(3))
def sk(maps, lr):
    v = [SH.get(("shared", maps, lr, s)) for s in range(3)]
    return f"{100 * (st.mean(v) - once) / (base - once):.0f}\\%" if None not in v and once else "--"
rows.append(f"Qwen shifting stream & {sk('qo', 0.001)} & {sk('qo', 0.003)} & {sk('qomlp', 0.001)}" + r"\\")
rows.append(r"""\bottomrule
\end{tabular}
\end{table}
""")
# per-adapter speed-ups
S = json.load(open(Q + "live/speedup.json")); nn = S["n"]; S = S["S"]
rows.append(r"""\begin{table}[h]
\centering\small
\caption{\textbf{Speed-up over plain decoding per adapter} (seconds of decoding per token, pooled over each adapter's requests; trace A, first 600\,s, DFlash with 7 drafts; two runs per drafter, three of plain decoding).}
\label{tab:speedup}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrr}
\toprule
Adapter & Requests & Public & Once & Live\\
\midrule""")
for n in sorted(nn, key=lambda k: -nn[k]):
    rows.append(f"{n.split('/')[-1][:26].replace('_', chr(92) + '_')} & {nn[n] // 3} & " + " & ".join(f"{S[a][n]:.2f}$\\times$" for a in ("pub", "once", "live")) + r"\\")
rows.append(r"\midrule" + "\nMedian & & " + " & ".join(f"{st.median(S[a].values()):.2f}$\\times$" for a in ("pub", "once", "live")) + r"\\")
rows.append(r"""\bottomrule
\end{tabular}
\end{table}
""")
body = "% BEGIN generated tables (research/icml/paper_tables.py)\n" + "\n".join(rows) + "% END generated tables\n"
s = open(TEX).read(); a, b = "% BEGIN generated tables", "% END generated tables\n"
if a in s: s = s[:s.index(a)] + body + s[s.index(b) + len(b):]
else: s = s.replace("\\input{serving_appendix}", body + "\n\\input{serving_appendix}", 1)
open(TEX, "w").write(s); print("tables written")
