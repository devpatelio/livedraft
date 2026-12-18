"""slotq.py <jobs file> <slots e.g. 1,1,1,1,3,3>: run job lines "<name> [KEY=VAL ...] <script> args..." on fixed GPU slots, in file order; the file is re-read, so
lines can be appended. A name that started is never started again (log next to the jobs file). Stops when <jobs file>.stop exists."""
import os, subprocess, sys, threading, time
J, slots = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]; L = J + ".log"; R = os.path.dirname(os.path.abspath(__file__)); lock = threading.Lock()
started = {l.split()[2] for l in open(L) if l.split()[1] == "start"} if os.path.exists(L) else set()
def say(*a):
    with lock, open(L, "a") as f: f.write(time.strftime("%T ") + " ".join(map(str, a)) + "\n")
def worker(g):
    while not os.path.exists(J + ".stop"):
        with lock:
            todo = [l.split() for l in open(J) if l.strip() and l[0] != "#" and l.split()[0] not in started]
            if todo: name, *rest = todo[0]; started.add(name)
        if not todo: time.sleep(5); continue
        env = []
        while "=" in rest[0]: env.append(rest.pop(0))
        say("start", name, "gpu", g); t = time.time()
        rc = subprocess.run(["docker", "exec", *sum((["-e", e] for e in env), []), "skyrl-lora", "bash", R + "/py.sh", str(g), name, *rest]).returncode
        say("done" if rc == 0 else "FAILED", name, "gpu", g, "rc", rc, f"{time.time() - t:.0f}s")
ts = [threading.Thread(target=worker, args=(g,)) for g in slots]; [t.start() for t in ts]; [t.join() for t in ts]
