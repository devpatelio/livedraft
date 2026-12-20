"""xlive.py <tag> <requests per second> [train args...]   (TARGET=llama or gemma, COMMIT=<plugin site>): live training served end to end on another target.
One vLLM 0.33 server with every adapter of the target, DFlash with K (7) drafts starting from DRAFTER (the drafter trained once on the changing fleet's history,
what lorafleet.py starts from), replaying the changing fleet (xlive_trace.py, seed SEED) open-loop. With train args, the livedraft plugin captures the traffic
and a trainer on the same GPU trains the drafter's LoRA and publishes it to the server, as serve_live.py does for Qwen3-8B; without, the drafter stays as it is.
Writes icml/xlive/<tag>.json (requests and counters), .summary.json, and the server's and trainer's logs."""
import json, os, shutil, signal, subprocess, sys, time, urllib.request
E = os.environ.get; tag, rate, args = sys.argv[1], sys.argv[2], sys.argv[3:]; T = E("TARGET")
if T == "llama": from llama_ids import ADP, D; BASE = D + "base"; MLEN = 4096
else: from gemma_ids import ADP, D, BASE; MLEN = 2048
P = "/mnt/work/dev_patel/lora_research/specdecode/probe/"; O = P + "icml/xlive/"; os.makedirs(O, exist_ok=True); g = os.environ["CUDA_VISIBLE_DEVICES"]; port = 28800 + int(g); url = f"http://127.0.0.1:{port}"
TR = f"/mnt/work/dev_patel/lora_research/data/fleet_trace/{T}_s{E('SEED', '0')}/trace.jsonl"; DR = E("DRAFTER", f"/dev/shm/dev_patel_pool/{T}_drafter_history"); K = E("K", "7"); L = f"/dev/shm/dev_patel_xl_{tag}"
if os.path.exists(O + tag + ".json"): sys.exit("this tag already has results")
assert os.path.exists(TR) and os.path.exists(DR + "/model.safetensors"), (TR, DR)
shutil.rmtree(L, ignore_errors=True); site = P + "ld/site_git/" + os.environ["COMMIT"]; assert os.path.isdir(site)
env = dict(os.environ, PYTHONPATH=site, PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"]); [env.pop(x, None) for x in ("PYTORCH_CUDA_ALLOC_CONF", "LIVEDRAFT_DIR")]
if args: env["LIVEDRAFT_DIR"] = L
pop = lambda cmd, log, e: subprocess.Popen(cmd, env=e, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
def kill(p):
    if p is None: return
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        time.sleep(8)
spec = json.dumps(dict(model=DR, method="dflash", num_speculative_tokens=int(K)))
cmd = ["vllm", "serve", BASE, "--port", str(port), "--dtype", "bfloat16", "--enable-lora", "--max-lora-rank", "64", "--max-loras", "32", "--max-cpu-loras", "32",
       "--lora-modules", *[f"{n}={D}adapters/{n}" for n in ADP], "--max-model-len", str(MLEN), "--gpu-memory-utilization", E("GMU", "0.80"), "--max-num-seqs", "64",
       "--no-enable-prefix-caching", "--seed", "0", "--disable-uvicorn-access-log", "--speculative-config", spec]
if T == "gemma": cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0, "audio": 0, "video": 0})]
lock = None
if args:  # the capture ring lives in /dev/shm (about 7-8 GB per server); start one live server at a time, and only when there is room for its ring
    import fcntl; lock = open("/dev/shm/dev_patel_xl.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX); t0 = time.time()
    while shutil.disk_usage("/dev/shm").free < 12e9:
        if time.time() - t0 > 4 * 3600: sys.exit("no room in /dev/shm for the capture ring")
        time.sleep(20)
sv = pop(cmd, O + tag + ".server.log", env); tr = None; note = ""
try:
    for _ in range(1500):
        if sv.poll() is not None: sys.exit("server died")
        try: urllib.request.urlopen(url + "/health", timeout=2); break
        except OSError: time.sleep(1)
    else: sys.exit("server not up in 25 minutes")
    if lock is not None: lock.close(); lock = None   # its ring now exists
    if args:
        if not os.path.isdir(L): sys.exit("the server did not load the plugin")
        tr = pop([sys.executable, "-m", "livedraft", "train", "--dir", L, "--memory-gb", "32", "--share", url, *args], O + tag + ".trainer.log", dict(env, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
        for _ in range(600):
            if "reading from" in open(O + tag + ".trainer.log").read(): break
            if tr.poll() is not None: sys.exit("trainer died at the start")
            time.sleep(1)
        else: sys.exit("trainer not ready")
    subprocess.run([sys.executable, "-m", "specdecode.trace.replay", "--trace", TR, "--url", url, "--out", O + tag + ".json", "--speed", rate] + (["--limit-s", E("LIMIT")] if E("LIMIT") else []),
                   cwd="/home/dev_patel/lora_research", env=dict(env, PYTHONPATH=""), check=True, stdout=open(O + tag + ".replay.log", "w"), stderr=subprocess.STDOUT)
    if tr is not None: note = "running" if tr.poll() is None else f"exit {tr.poll()}"
finally: kill(tr); kill(sv); shutil.rmtree(L, ignore_errors=True)
log = open(O + tag + ".trainer.log").read() if args else ""; slog = open(O + tag + ".server.log").read()
if args and (note != "running" or "Traceback" in log): sys.exit(f"trainer ended badly: {note}")
r = json.load(open(O + tag + ".json")); q = [x for x in r["requests"] if not x["error"] and x["first_token"] and x["tokens"] > 1]; a, b = r["metrics"][0], r["metrics"][-1]; d = lambda n: b[n] - a[n]; pct = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
la = [x["done"] - x["sent"] for x in q]; tp = [1e3 * (x["done"] - x["first_token"]) / (x["tokens"] - 1) for x in q]; tt = [x["first_token"] - x["sent"] for x in q]
s = dict(tag=tag, target=T, rate=float(rate), args=args, n=len(r["requests"]), ok=len(q), errors=sum(bool(x["error"]) for x in r["requests"]), tau=1 + d("spec_decode_num_accepted_tokens") / d("spec_decode_num_drafts"), tokens=sum(x["tokens"] for x in q),
         tok_s=sum(x["tokens"] for x in q) / max(x["done"] for x in q), lat_p50=pct(la, .5), lat_mean=sum(la) / len(la), lat_p95=pct(la, .95), lat_p99=pct(la, .99), ttft_p50=pct(tt, .5), ttft_p99=pct(tt, .99),
         tpot_p50=pct(tp, .5), tpot_mean=sum(tp) / len(tp), swaps=slog.count("drafter weights"), trainer=note, gpu=g); json.dump(s, open(O + tag + ".summary.json", "w"))
print("[xlive]", " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)
if log: print(*[l for l in log.splitlines() if "step " in l][-2:], sep="\n")
