"""Read archived WildChat logs. No model code, network, or GPU access."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
FULL = {"A": "", "A_s1": "_s1", "A_k05": "", "A_k08": ""}
CHECKPOINT = {"eagle3": ("prewarm_eagle_vocab", "Wpre_vocab"),
              "dflash": ("prewarm_dflash", "Wpre_dflash_lora")}


def load_trace(base, name):
    path = base / name
    stats = json.loads((path / "trace_stats.json").read_text())
    prompts, assignments = set(), []
    with (path / "trace.jsonl").open() as f:
        for line in f:
            req = json.loads(line)
            prompt = " ".join(req["prompt"].casefold().split())
            prompts.add(hashlib.sha256(prompt.encode()).digest())
            assignments.append((req["tenant"], req["adapter"]))
    assert stats["requests"] == len(assignments)
    return stats["window"], prompts, assignments


def summarize(logs, tag, trace, assignments):
    raw = (logs / f"rp_{tag}.json").read_bytes()
    data = json.loads(raw)
    assert Path(data["trace"]).parent.name == trace and data["speed"] == 1
    requests = data["requests"]
    assert len(requests) == len(assignments)
    assert all(r["i"] == i and (r["tenant"], r["adapter"]) == assignments[i]
               for i, r in enumerate(requests))
    ok = [r for r in requests if r["error"] is None and r["done"] is not None
          and r["first_token"] is not None]
    m = data["metrics"][-1]
    tau = 1 + m["spec_decode_num_accepted_tokens"] / m["spec_decode_num_drafts"]
    def latency(rows):
        return median(r["done"] - r["sent"] for r in rows)
    # Use the paper's trace_inputs eligibility and percentile conventions.
    row = dict(run=tag, trace=trace, requests=len(requests), ok=len(ok),
               errors=sum(r["error"] is not None for r in requests),
               tokens=sum(r["tokens"] for r in ok), tau=tau, e2e_p50=latency(ok),
               ttft_p99=quantiles([r["first_token"] - r["sent"] for r in ok],
                                  n=100, method="inclusive")[98],
               itl_p50=median(1000 * (r["done"] - r["first_token"]) / (r["tokens"] - 1)
                              for r in ok if r["tokens"] > 1),
               sha256=hashlib.sha256(raw).hexdigest())
    return row, {r["i"]: r["done"] - r["sent"] for r in ok}


def verify_setup(logs, tag, model, every):
    ckpt, history = CHECKPOINT[model]
    assert f"/{ckpt}" in (logs / f"ex_{history}.log").read_text()
    server = (logs / f"sv_{tag}.log").read_text(errors="replace")
    for value in ("v0.33.0", "Qwen3-8B", f"/{ckpt}'", "'max_num_seqs': 64",
                  "'gpu_memory_utilization': 0.8", "'num_speculative_tokens': 3"):
        assert value in server, (tag, value)
    log = (logs / f"{tag}.out").read_text()
    header = log.splitlines()[0]
    assert "livedraft eb067a7057," in header and f"{model} k=3" in header
    if not every:
        assert "trainer -," in header
        return 0
    assert f"trainer share, args: --every {every} " in header and "--lora-rank 32" in header
    assert "trainer alive at the end" in log
    assert f"/{ckpt}" in (logs / f"tr_{tag}.log").read_text()
    n = int(re.search(r"weight swaps: (\d+)", log)[1])
    assert n > 0
    return n


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main(root, out):
    logs = root / "specdecode/probe/ld/logs"
    traces = root / "data/wildchat/trace"
    window, history, past = load_trace(traces, "W_pre")
    known = {a for _, a in past}
    for _, tag in CHECKPOINT.values():
        row, _ = summarize(logs, tag, "W_pre", past)
        print(tag, window, row["requests"], "requests,", len(known), "adapters")
    with (HERE.parents[1] / "fleetspec/data/trace_runs.csv").open() as src:
        paper = {r["run"]: r for r in csv.DictReader(src)}
    results, overlaps = [], []
    for trace, suffix in FULL.items():
        current, prompts, assignments = load_trace(traces, trace)
        if trace == "A":
            reference = prompts
        assert window[1] <= current[0]
        adapters = {a for _, a in assignments}
        overlaps.append(dict(trace=trace, start=current[0], end=current[1], requests=len(assignments),
                             unique=len(prompts), in_history=len(prompts & history),
                             in_A=len(prompts & reference), adapters=len(adapters),
                             unseen=len(adapters - known),
                             unseen_requests=sum(a not in known for _, a in assignments)))
        if trace in ("A", "A_s1"):
            for name in ("A_fix", "A_share_lora_lr3e4", "Lt_once"):
                check, _ = summarize(logs, name + suffix, trace, assignments)
                for key in ["requests", "ok", "tau", "e2e_p50", "ttft_p99", "itl_p50"]:
                    assert round(check[key], 4) == float(paper[check["run"]][key]), (name, key)
            groups = [("eagle3", "Apre_vocab"), ("dflash", "Adpre")]
        else:
            groups = [("eagle3", "Apre" + trace[-2:])]
        for model, prefix in groups:
            for every, name in [(0, "fix"), (40, "share_lora"), (160, "share_lora_e160")]:
                tag = f"{prefix}_{name}{suffix}"
                swaps = verify_setup(logs, tag, model, every)
                row, times = summarize(logs, tag, trace, assignments)
                if not every:
                    baseline, fixed = row, times
                paired = fixed.keys() & times.keys()
                row.update(model=model, every=every, swaps=swaps,
                           tau_gain_pct=100 * (row["tau"] / baseline["tau"] - 1),
                           latency_cut_pct=100 * (1 - row["e2e_p50"] / baseline["e2e_p50"]),
                           paired_n=len(paired),
                           paired_cut_pct=100 * (1 - median(times[i] for i in paired)
                                                 / median(fixed[i] for i in paired)))
                results.append(row)
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "trace-results.tsv", results)
    write_table(out / "overlap.tsv", overlaps)
    print("Six paper runs reproduced. Prior-traffic comparisons:", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Node archive with data/ and specdecode/")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.root, args.out)
