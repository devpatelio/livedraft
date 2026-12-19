"""xserve.py <arm> <concurrency> <rep>   (TARGET=llama or gemma): end-to-end serving on another target, stock vLLM 0.33, every adapter's held-out prompts in mixed batches.
arm  plain    no speculation
     public   the public DFlash drafter, frozen
     history  the drafter trained once on the history of the changing fleet (seed 0; what live training starts from)
     pooled   the drafter trained offline on every adapter's training rows (inherit.py all pooled)
Greedy, at most 384 tokens, 7 drafts; the first 128 requests warm up and are not timed. Output tokens per second, and tau from vLLM's counters."""
import json, os, random, shutil, sys, time
arm, conc, rep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); T = os.environ["TARGET"]
if T == "llama": from llama_ids import ADP, D; BASE = D + "base"; MLEN = 4096
else: from gemma_ids import ADP, D, BASE; MLEN = 2048
O = f"/mnt/work/dev_patel/lora_research/specdecode/probe/icml/{T}_serve/"; os.makedirs(O, exist_ok=True); name = f"{arm}_c{conc}_r{rep}"; assert not os.path.exists(O + name + ".json")
CK = dict(history=D + "fleetx_hist_s0.pt", pooled=f"/dev/shm/dev_patel_pool/inh_{T}_all_pooled_k7_s0.pt").get(arm)


t0 = time.time()
while CK and not os.path.exists(CK):          # a trained drafter may still be training in another queue
    if time.time() - t0 > 7200: sys.exit(f"no drafter at {CK}")
    time.sleep(30)


def drafter_dir():
    """the public drafter's directory, with the trained weights in place of its own"""
    if arm == "public": return D + "drafter"
    import torch; from safetensors.torch import save_file
    d = f"/dev/shm/dev_patel_pool/{T}_drafter_{arm}/"
    if not os.path.exists(d + "model.safetensors"):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(D + "drafter"):
            if f != "model.safetensors" and not f.startswith("."): shutil.copy(D + "drafter/" + f, d)
        sd = {k: v.to(torch.bfloat16).contiguous() for k, v in torch.load(CK, map_location="cpu").items()}; save_file(sd, d + "model.safetensors.tmp"); os.rename(d + "model.safetensors.tmp", d + "model.safetensors")
    return d


os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
AL = list(ADP); reqs = []
for i, n in enumerate(AL): reqs += [(i, s["ids"][:s["P"]]) for s in json.load(open(D + f"feats5/{n}.json"))["test"]]
random.Random(5).shuffle(reqs)
spec = None if arm == "plain" else dict(model=drafter_dir(), method="dflash", num_speculative_tokens=7)
extra = dict(limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0}) if T == "gemma" else {}
llm = LLM(BASE, dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=min(len(AL), 32), max_cpu_loras=len(AL), max_model_len=MLEN, gpu_memory_utilization=float(os.environ.get("GMU", 0.8)), max_num_seqs=conc,
          enable_prefix_caching=False, seed=0, disable_log_stats=False, speculative_config=spec, **extra)
L = [LoRARequest(x, i + 1, D + "adapters/" + x) for i, x in enumerate(AL)]; sp = SamplingParams(temperature=0., max_tokens=384)
cnt = lambda: {k: sum(m.value for m in llm.get_metrics() if m.name == "vllm:spec_decode_num_" + k) for k in ("drafts", "accepted_tokens")}
llm.generate([dict(prompt_token_ids=p) for _, p in reqs[:128]], sp, lora_request=[L[i] for i, _ in reqs[:128]], use_tqdm=False); a = cnt(); t = time.time()
o = llm.generate([dict(prompt_token_ids=p) for _, p in reqs[128:]], sp, lora_request=[L[i] for i, _ in reqs[128:]], use_tqdm=False); t = time.time() - t; b = cnt(); tok = sum(len(x.outputs[0].token_ids) for x in o)
dr = b["drafts"] - a["drafts"]; r = dict(target=T, arm=arm, conc=conc, rep=rep, n=len(o), tokens=tok, seconds=t, tok_s=tok / t, tau=1 + (b["accepted_tokens"] - a["accepted_tokens"]) / dr if dr else 1.)
json.dump(r, open(O + name + ".json", "w")); print("[xserve]", r, flush=True)
llm.llm_engine.engine_core.shutdown(); os._exit(0)
