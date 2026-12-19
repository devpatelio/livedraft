"""gpuq.py: persistent GPU queue. Jobs are lines of jobs.txt, "<name> [n=<gpus>] [KEY=VAL ...] <script> args..."; append a line to add one.
A job starts, in file order, on GPUs that have been idle for three checks; a name that already started is never started again. Log: queue.log."""
import os, subprocess, threading, time
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; R = os.path.dirname(os.path.abspath(__file__)); lock = threading.Lock()


def say(*a):
    with lock, open(Q + "queue.log", "a") as f: f.write(time.strftime("%m-%d %T ") + " ".join(map(str, a)) + "\n")


def mem(): return [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]


started = {l.split()[3] for l in open(Q + "queue.log") if l.split()[2] == "start"} if os.path.exists(Q + "queue.log") else set()
taken, seen = set(), [0] * 8


def run(name, env, cmd, gs):
    t = time.time(); rc = subprocess.run(["docker", "exec", *sum((["-e", e] for e in env), []), "skyrl-lora", "bash", R + "/py.sh", ",".join(map(str, gs)), name, *cmd]).returncode
    say("done" if rc == 0 else "FAILED", name, "gpu", *gs, "rc", rc, f"{time.time() - t:.0f}s"); time.sleep(5)
    with lock: taken.difference_update(gs)


while not os.path.exists(Q + "stop"):
    todo = [l.split() for l in open(Q + "jobs.txt") if l.strip() and l[0] != "#" and l.split()[0] not in started]
    M = mem()
    with lock:
        for g in range(8): seen[g] = seen[g] + 1 if g not in taken and M[g] < 500 else 0
        free = [g for g in range(8) if seen[g] >= 3 and str(g) not in os.environ.get("EXCLUDE", "").split(",")]   # EXCLUDE: GPUs other queues own
    if todo:
        name, *rest = todo[0]; env = []
        while "=" in rest[0]: env.append(rest.pop(0))
        n = next((int(e[2:]) for e in env if e.startswith("n=")), 1); env = [e for e in env if not e.startswith("n=")]
        if len(free) >= n:
            gs = free[:n]; started.add(name)
            with lock: taken.update(gs)
            say("start", name, "gpu", *gs); threading.Thread(target=run, args=(name, env, rest, gs)).start(); continue
    time.sleep(3)
