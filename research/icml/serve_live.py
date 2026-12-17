"""serve_live.py <tag> <trace> <eagle3|dflash> <limit_s> [train args...]: one vLLM server with the plugin of commit $COMMIT, a trainer on the same GPU, and the replay of a trace.
Both drafters start from seven weeks of earlier traffic (prewarm_eagle_vocab, prewarm_dflash) unless DRAFTER is set. No train args: the frozen drafter, no plugin.
Writes icml/live/<tag>.json (requests and counters), .summary.json, and the server's and trainer's logs."""
import json, os, shutil, signal, subprocess, sys, time, urllib.request
E = os.environ.get; tag, trace, method, lim, args = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
P = "/mnt/work/dev_patel/lora_research/specdecode/probe/"; O = P + "icml/live/"; os.makedirs(O, exist_ok=True); g = os.environ["CUDA_VISIBLE_DEVICES"]; port = 28700 + int(g); url = f"http://127.0.0.1:{port}"
T = "/mnt/work/dev_patel/lora_research/data/wildchat/trace/" + trace; D = E("DRAFTER", P + "ld/" + dict(eagle3="prewarm_eagle_vocab", dflash="prewarm_dflash")[method]); K = E("K", "3"); L = f"/dev/shm/dev_patel_ld_{tag}"
if os.path.exists(O + tag + ".json"): sys.exit("this tag already has results")
shutil.rmtree(L, ignore_errors=True); site = P + "ld/site_git/" + os.environ["COMMIT"]; assert os.path.isdir(site)
env = dict(os.environ, PYTHONPATH=site, PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"], VLLM_TUNED_CONFIG_FOLDER=P + "cfg/c7"); [env.pop(x, None) for x in ("PYTORCH_CUDA_ALLOC_CONF", "LIVEDRAFT_DIR")]
if args: env["LIVEDRAFT_DIR"] = L
pop = lambda cmd, log, e, cwd=None: subprocess.Popen(cmd, env=e, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=cwd)
def kill(p):
    if p is None: return
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        time.sleep(8)
sv = pop(["bash", "/home/dev_patel/lora_research/specdecode/trace/serve.sh", str(port), T, D, method, K, "0.80"], O + tag + ".server.log", env); tr = None; note = ""
try:
    for _ in range(1200):
        if sv.poll() is not None: sys.exit("server died")
        try: urllib.request.urlopen(url + "/health", timeout=2); break
        except OSError: time.sleep(1)
    else: sys.exit("server not up in 20 minutes")
    if args:
        if not os.path.isdir(L): sys.exit("the server did not load the plugin")
        tr = pop([sys.executable, "-m", "livedraft", "train", "--dir", L, "--memory-gb", "32" if method == "dflash" else "20", "--share", url, *args], O + tag + ".trainer.log", dict(env, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
        for _ in range(600):
            if "reading from" in open(O + tag + ".trainer.log").read(): break
            if tr.poll() is not None: sys.exit("trainer died at the start")
            time.sleep(1)
        else: sys.exit("trainer not ready")
    subprocess.run([sys.executable, "-m", "specdecode.trace.replay", "--trace", T + "/trace.jsonl", "--url", url, "--out", O + tag + ".json", "--limit-s", lim], cwd="/home/dev_patel/lora_research", env=dict(env, PYTHONPATH=""), check=True, stdout=open(O + tag + ".replay.log", "w"), stderr=subprocess.STDOUT)
    if tr is not None: note = "running" if tr.poll() is None else f"exit {tr.poll()}"
finally: kill(tr); kill(sv); shutil.rmtree(L, ignore_errors=True)
log = open(O + tag + ".trainer.log").read() if args else ""; slog = open(O + tag + ".server.log").read()
if args and (("--stop-after" in args) != (note == "exit 0") or "Traceback" in log): sys.exit(f"trainer ended badly: {note}")
r = json.load(open(O + tag + ".json")); q = [x for x in r["requests"] if not x["error"] and x["first_token"] and x["tokens"] > 1]; a, b = r["metrics"][0], r["metrics"][-1]; d = lambda n: b[n] - a[n]; pct = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
la = [x["done"] - x["sent"] for x in q]; tp = [1e3 * (x["done"] - x["first_token"]) / (x["tokens"] - 1) for x in q]; tt = [x["first_token"] - x["sent"] for x in q]
s = dict(tag=tag, trace=trace, method=method, args=args, n=len(r["requests"]), ok=len(q), errors=sum(bool(x["error"]) for x in r["requests"]), tau=1 + d("spec_decode_num_accepted_tokens") / d("spec_decode_num_drafts"), tokens=sum(x["tokens"] for x in q), tok_s=sum(x["tokens"] for x in q) / max(x["done"] for x in q),
         lat_p50=pct(la, .5), lat_mean=sum(la) / len(la), lat_p95=pct(la, .95), lat_p99=pct(la, .99), ttft_p50=pct(tt, .5), ttft_p99=pct(tt, .99), tpot_p50=pct(tp, .5), tpot_mean=sum(tp) / len(tp), swaps=slog.count("drafter weights"), trainer=note, gpu=g); json.dump(s, open(O + tag + ".summary.json", "w"))
print("[live]", " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)
if log: print(*[l for l in log.splitlines() if "step " in l or "stopped" in l][-2:], sep="\n")
