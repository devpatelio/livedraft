"""tree_check.py <plain|chain|tree> <out.json> [k]: greedy answers to 48 trace prompts from vLLM offline (Qwen3-8B, no adapters), for checking that tree
verification changes no output token, and its tau. chain/tree use the once_dflash_k7 drafter; tree needs LIVEDRAFT_TREE=1 and the Triton backend."""
import json, sys, time
mode, out = sys.argv[1], sys.argv[2]; k = int(sys.argv[3]) if len(sys.argv) > 3 else 15
import os
site = "/mnt/work/dev_patel/lora_research/specdecode/probe/ld/site_git/" + os.environ["COMMIT"]; os.environ["PYTHONPATH"] = site + ":" + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, site)
from vllm import LLM, SamplingParams
P = "/mnt/work/dev_patel/lora_research/specdecode/probe/"
rows = [json.loads(l) for l in open("/mnt/work/dev_patel/lora_research/data/wildchat/trace/A/trace.jsonl")][:int(os.environ.get("NP", 400)):8]
prompts = [r["prompt"] for r in rows]
kw = dict(model="Qwen/Qwen3-8B", dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=float(__import__("os").environ.get("FRAC", "0.45")), seed=0, enable_prefix_caching=False, max_num_seqs=int(os.environ.get("MAXSEQS", "16")), disable_log_stats=False)
if mode != "plain": kw["speculative_config"] = dict(model=P + "ld/once_dflash_k7", method="dflash", num_speculative_tokens=k)
if os.environ.get("AV") and mode != "plain": kw["speculative_config"]["enable_adaptive_verification"] = True
if os.environ.get("TRITON"): kw["attention_backend"] = "TRITON_ATTN"
llm = LLM(**kw); sp = SamplingParams(temperature=0, max_tokens=256)
t = time.time(); res = llm.generate(prompts, sp); dt = time.time() - t
toks = [list(r.outputs[0].token_ids) for r in res]
m = {x.name: x.value for x in llm.get_metrics() if hasattr(x, "value")} if hasattr(llm, "get_metrics") else {}
acc = sum(v for n, v in m.items() if "num_accepted_tokens" in n and "per_pos" not in n); dr = sum(v for n, v in m.items() if "num_drafts" in n)
json.dump(dict(mode=mode, k=k, toks=toks, s=dt, tau=1 + acc / dr if dr else 1.0), open(out, "w"))
print(f"[check] {mode} k{k}: {sum(map(len, toks))} tokens in {dt:.1f}s, tau {1 + acc / dr if dr else 1:.3f}", flush=True)
