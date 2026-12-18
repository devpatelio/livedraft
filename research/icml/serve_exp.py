"""serve_exp.py <tag> <plain|recall|bank<rank>> <k> [limit_s] [speed]: serve a trace with vLLM and the plugin of commit $COMMIT, replay it, write a summary. A queue
job: server and replay run on the job's GPU. TRACE (default A), DRAFTER (once_dflash_k7; none = plain decoding), PTR (pointer file), ROWS (positions per adapter).
bank<rank>: a LoRA of that rank per adapter on the drafter; NOISE: random B, the control."""
import json, os, signal, subprocess, sys, time, urllib.request
E = os.environ.get; tag, mode, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); lim, speed = (sys.argv[4] if len(sys.argv) > 4 else "1200"), (sys.argv[5] if len(sys.argv) > 5 else "1")
P = "/mnt/work/dev_patel/lora_research/specdecode/probe/"; O = P + "icml/serve/"; os.makedirs(O, exist_ok=True); g = os.environ["CUDA_VISIBLE_DEVICES"]; port = 28600 + int(g); T = "/mnt/work/dev_patel/lora_research/data/wildchat/trace/" + E("TRACE", "A")
env = dict(os.environ, PYTHONPATH=P + "ld/site_git/" + os.environ["COMMIT"], PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"], VLLM_TUNED_CONFIG_FOLDER=P + "cfg/c7"); [env.pop(x, None) for x in ("PYTORCH_CUDA_ALLOC_CONF", "LIVEDRAFT_DIR", "LIVEDRAFT_RECALL")]
if mode == "recall": env.update(LIVEDRAFT_RECALL=os.environ["PTR"], LIVEDRAFT_RECALL_ROWS=E("ROWS", "65536"))
if mode.startswith("bank"): env.update(LIVEDRAFT_DRAFT_LORA=mode[4:], LIVEDRAFT_DRAFT_LORA_NOISE=E("NOISE", "0"), VLLM_CACHE_ROOT=f"{O}cache/draftlora-{mode}-k{k}-{os.environ['COMMIT']}")
if E("PROFILE"):     # torch profiler traces of PDUR seconds, PSTART seconds into the replay
    env["SERVE_EXTRA"] = (env.get("SERVE_EXTRA", "") + " --profiler-config=" + json.dumps(dict(profiler="torch", torch_profiler_dir=O + "prof/" + tag, torch_profiler_with_stack=False), separators=(",", ":"))).strip()
sv = subprocess.Popen(["bash", "/home/dev_patel/lora_research/specdecode/trace/serve.sh", str(port), T, E("DRAFTER", P + "ld/once_dflash_k7"), "dflash", str(k), E("FRAC", "0.80")], env=env, stdout=open(O + tag + ".server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
try:
    for _ in range(900):
        if sv.poll() is not None: sys.exit("server died")
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except OSError: time.sleep(1)
    else: sys.exit("server not up in 15 minutes")
    log = open(O + tag + ".server.log").read()
    if mode == "recall" and "recall on" not in log: sys.exit("the server runs without recall")
    if mode.startswith("bank") and "drafter LoRAs on" not in log: sys.exit("the server runs without drafter LoRAs")
    if os.path.exists(O + tag + ".json"): sys.exit("this tag already has results")
    if E("PROFILE"):
        import threading
        def prof():
            time.sleep(float(E("PSTART", "90"))); urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/start_profile", method="POST"), timeout=60)
            time.sleep(float(E("PDUR", "3"))); urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/stop_profile", method="POST"), timeout=600)
            print("[serve] profile written", flush=True)
        threading.Thread(target=prof, daemon=True).start()
    subprocess.run([sys.executable, "-m", "specdecode.trace.replay", "--trace", T + "/trace.jsonl", "--url", f"http://127.0.0.1:{port}", "--out", O + tag + ".json", "--limit-s", lim, "--speed", speed], cwd="/home/dev_patel/lora_research", env=dict(env, PYTHONPATH=""), check=True)
finally:
    os.killpg(sv.pid, signal.SIGTERM); time.sleep(10)
    try: os.killpg(sv.pid, signal.SIGKILL)
    except ProcessLookupError: pass
if "recall failed" in open(O + tag + ".server.log").read(): sys.exit("recall failed during the run")
r = json.load(open(O + tag + ".json")); q = [x for x in r["requests"] if not x["error"]]; a, b = r["metrics"][0], r["metrics"][-1]; d = lambda n: b[n] - a[n]
pct = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]; tp = [1e3 * (x["done"] - x["first_token"]) / (x["tokens"] - 1) for x in q if x["tokens"] > 1]; la = [x["done"] - x["sent"] for x in q]
s = dict(tag=tag, ok=len(q), n=len(r["requests"]), tau=1 + d("spec_decode_num_accepted_tokens") / d("spec_decode_num_drafts") if E("DRAFTER") != "none" else 1., tok_s=sum(x["tokens"] for x in q) / max(x["done"] for x in q), tpot_mean=sum(tp) / len(tp), tpot_p50=pct(tp, .5), tpot_p95=pct(tp, .95), lat_p50=pct(la, .5), lat_p95=pct(la, .95)); json.dump(s, open(O + tag + ".summary.json", "w"))
print("[serve]", " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)
