"""Reconcile the changing fleet and prior-traffic runs. Read only, aggregate outputs."""
import csv
import json
from math import exp, log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as src:
        return json.load(src)


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def pct(ratio):
    return 100 * (ratio - 1)


def compare(live, reference, start=0):
    assert len(live) == len(reference) == 3600
    assert all(a[:5] == b[:5] for a, b in zip(live, reference))
    return pct(sum(r[5] for r in reference[start:]) / sum(r[5] for r in live[start:]))


def changing(root):
    rows = []
    for model in ("qwen", "llama"):
        prefix = "" if model == "qwen" else "llama_"
        for seed in range(3):
            def run(suffix):
                path = root / f"{prefix}lorafleet/shared_lr0.001_r32_s{seed}{suffix}.json"
                return read(path)["stream"]
            once = read(root / f"{prefix}fleetx/once_s{seed}.json")
            history = set(once["H"])
            static, live = once["stream"], run("")
            compare(live, static)
            tokens = sum(r[4] for r in live)
            for n in (0, 1200, 2400):
                ref = run(f"_stop{n}") if n else static
                full_gain = compare(live, ref)
                steps = sum(r[5] for r in ref)
                # Preserve any pre-cutoff rounding difference in the whole-policy contrast.
                saved = sum(b[5] - a[5] for a, b in zip(live[n:], ref[n:]))
                absent = [i for i in range(n, len(live)) if live[i][1] not in history]
                missing_saved = sum(ref[i][5] - live[i][5] for i in absent)
                rows.append(dict(model=model, seed=seed, stop=n, suffix_n=3600-n,
                                 suffix_absent_n=len(absent),
                                 suffix_absent_token_pct=100*sum(live[i][4] for i in absent)/sum(r[4] for r in live[n:]),
                                 suffix_saved=saved, suffix_saved_absent=missing_saved,
                                 suffix_saved_absent_pct=100*missing_saved/saved,
                                 suffix_gain_pct=compare(live, ref, n), full_gain_pct=full_gain,
                                 full_step_cut_pct=100*(steps-sum(r[5] for r in live))/steps,
                                 full_saved_per_1k=1000*(steps-sum(r[5] for r in live))/tokens,
                                 burst240_vs_ref_pct=compare(run("_burst240"), ref),
                                 every2_vs_ref_pct=compare(run("_every2"), ref)))
    save("freeze-review.tsv", rows)


def transfer(root):
    results = []
    for seed in range(3):
        def load(arm):
            return read(root / f"fleetx/{arm}_s{seed}.json")
        once, hist, live = [load(x)["stream"] for x in ("once", "histonly", "live")]
        folds = [load(f"others{i}") for i in range(2)]
        held = [set(f["held"]) for f in folds]
        assert not held[0] & held[1] and held[0] | held[1] == set(load("once")["N"])
        mapping = {tenant: f["stream"] for f in folds for tenant in f["held"]}
        for arm in [hist, live] + [f["stream"] for f in folds]:
            compare(arm, once)
        # Equal weighting of tenants, with each tenant scored in its held-out fold.
        def ratio(x, y):
            gains = []
            for t, others in sorted(mapping.items()):
                streams = dict(others=others, once=once, history=hist, all=live)
                def steps(key):
                    return sum(r[5] for r in streams[key] if r[0] == t)
                gains.append(log(steps(y) / steps(x)))
            return pct(exp(sum(gains) / len(gains)))
        results.append(dict(seed=seed, held_per_fold=len(held[0]),
                            history_vs_once=ratio("history", "once"),
                            others_vs_once=ratio("others", "once"),
                            others_vs_history=ratio("others", "history"),
                            all_vs_others=ratio("all", "others")))
    save("transfer-review.tsv", results)


def traffic(logs):
    rows = []
    for model, history, tag in (("dflash", "Wpre_dflash_lora", "Adpre_fix"),
                                ("eagle3", "Wpre_vocab", "Apre_vocab_fix")):
        def requests(run):
            return read(logs / f"rp_{run}.json")["requests"]
        known = {r["adapter"] for r in requests(history)}
        for suffix in ("", "_s1"):
            rs = requests(tag + suffix)
            absent = [r for r in rs if r["adapter"] not in known]
            rows.append(dict(run=tag+suffix, model=model, requests=len(rs), absent=len(absent),
                             request_pct=100*len(absent)/len(rs),
                             token_pct=100*sum(r["tokens"] for r in absent)/sum(r["tokens"] for r in rs)))
    save("coverage-review.tsv", rows)


if __name__ == "__main__":
    probe = Path(sys.argv[1])
    changing(probe / "icml")
    transfer(probe / "icml")
    traffic(probe / "ld/logs")
