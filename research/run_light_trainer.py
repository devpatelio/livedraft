"""Light-trainer experiment 1: does a plain LoRA on a frozen drafter match dense live training and ProtoSpec's routed LoRAs?

Shifting stream, DFlash K=7, FleetSpec's recipe in every arm (reach-weighted loss, fresh pieces plus equal replay). Seed 0 picks each
arm's learning rate (by merged tau for the LoRA arms, since vLLM serves merged weights); seeds 1 and 2 then run at that rate.
Finished runs are skipped, so it can be restarted. Usage: python3 run_light_trainer.py 0 5 7
"""
import json, os, queue, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = Path("/mnt/work/dev_patel/lora_research/specdecode/probe/novel")
LOG = P / "logs" / "light"
LOG.mkdir(parents=True, exist_ok=True)
GRID = {
    "baseline_full": [3e-5, 1e-4, 2e-4],
    "light_lora_r208": [1e-4, 3e-4, 1e-3],
    "light_lora_r32": [3e-4, 1e-3, 3e-3],
    "light_lora_r16": [3e-4, 1e-3, 3e-3],
    "light_routed": [6e-4, 1.2e-3, 2.4e-3],
}


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def out(arm, lr, seed):
    return P / "out" / f"dflash_shift_{arm}_reach_lr{lr:g}_s{seed}.json"


def tau(arm, lr, seed=0):
    f = out(arm, lr, seed)
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d.get("merged_tau", d["overall_tau"])


def used(g):
    return int(subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)


def run_all(jobs):
    q = queue.Queue()
    for j in jobs:
        if not out(*j).exists():
            q.put(j)

    def worker(g):
        while True:
            try:
                arm, lr, seed = q.get_nowait()
            except queue.Empty:
                return
            while used(g) > 500:  # someone else has this GPU
                time.sleep(20)
            say("start", arm, lr, seed, "GPU", g)
            with open(LOG / f"{arm}_lr{lr:g}_s{seed}.log", "w") as f:
                rc = subprocess.run([sys.executable, "bench_dflash_novel.py", "shift", arm, str(seed), "--lr", str(lr), "--reach"], cwd=HERE,
                                    stdout=f, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": str(g)}).returncode
            say("done", arm, lr, seed, "rc", rc, "tau", tau(arm, lr, seed))
            time.sleep(5)

    ts = [threading.Thread(target=worker, args=(g,)) for g in map(int, sys.argv[1:])]
    [t.start() for t in ts]
    [t.join() for t in ts]


run_all([(a, lr, 0) for i in range(3) for a, g in GRID.items() for lr in g[i : i + 1]])
best = {}
for _ in range(3):
    more = []
    for a, g in GRID.items():
        done = sorted((lr, tau(a, lr)) for lr in g if tau(a, lr) is not None)
        if not done:
            continue
        best[a] = max(done, key=lambda z: z[1])[0]
        if best[a] == done[-1][0]:
            g.append(float(f"{best[a] * 2:.2g}"))
        elif best[a] == done[0][0]:
            g.append(float(f"{best[a] / 2:.2g}"))
        else:
            continue
        more.append((a, g[-1], 0))
    if not more:
        break
    run_all(more)
for a, g in GRID.items():
    done = [(tau(a, lr), lr) for lr in g if tau(a, lr) is not None]
    if done:
        best[a] = max(done)[1]
say("best learning rates", best)
plain = max((a for a in best if a.startswith("light_lora")), key=lambda a: tau(a, best[a]))  # {plain, routed} x {no anchor, anchor}
for a in (plain, "light_routed"):
    GRID[a + "_anchor"] = [best[a]]
    best[a + "_anchor"] = best[a]
run_all([(a, lr, s) for s in (0, 1, 2) for a, lr in best.items()])
for a, g in GRID.items():
    for lr in sorted(g):
        say(a, lr, {s: round(tau(a, lr, s), 4) for s in (0, 1, 2) if tau(a, lr, s) is not None}, "<- best" if best.get(a) == lr else "")
