"""debug_bank.py <eager 0|1>: one process, drafter LoRAs with random B of size $NOISE. Prints what the kernels see and whether the drafts suffer."""
import os, sys
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/"; SITE = Q + "ld/site_git/66134d9ea4"; sys.path.insert(0, SITE); os.environ.update(PYTHONPATH=SITE, VLLM_ENABLE_V1_MULTIPROCESSING="0", LIVEDRAFT_DRAFT_LORA="8", LIVEDRAFT_DRAFT_LORA_NOISE=os.environ.get("NOISE", "1"), VLLM_CACHE_ROOT=Q + f"icml/serve/cache/draftlora-debug{sys.argv[1]}", VLLM_TUNED_CONFIG_FOLDER=Q + "cfg/c7")
sys.path.insert(1, "/home/dev_patel/lora_research"); os.chdir("/home/dev_patel/lora_research")


def main():
    from specdecode import manifest; from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; import torch
    ad = [(e.id, e.path) for e in manifest.load() if "threads" in e.id or "remora" in e.id.lower()][:2]; print("[dbg] adapters", [a for a, _ in ad])
    llm = LLM("Qwen/Qwen3-8B", dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=4, max_model_len=4096, gpu_memory_utilization=.6, max_num_seqs=8, enable_prefix_caching=False, enforce_eager=bool(int(sys.argv[1])), disable_log_stats=False, speculative_config=dict(model=Q + "ld/once_dflash_k7", method="dflash", num_speculative_tokens=7))
    run = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner; spec = run.speculator; mod = spec.model.model; o = mod.layers[0].self_attn.o_proj; print("[dbg] o_proj", type(o).__name__, "propose", spec.propose.__qualname__, "b max", [float(x.abs().max()) for x in o.b]); calls = []
    rows = o._rows; st = rows.set
    def spy(who): calls.append(who.copy()); st(who)
    rows.set = spy
    for nm, lr in [("base", None)] + [(a, LoRARequest(a, i + 1, p)) for i, (a, p) in enumerate(ad)]:
        calls.clear(); m0 = {m.name: m.value for m in llm.get_metrics() if hasattr(m, "value")}; llm.generate(["Explain how a heat pump works, step by step."] * 4, SamplingParams(temperature=0, max_tokens=200), lora_request=lr, use_tqdm=False); m1 = {m.name: m.value for m in llm.get_metrics() if hasattr(m, "value")}; d = lambda k: m1[k] - m0.get(k, 0); m = rows.meta
        print(f"[dbg] {nm[:30]}: tau {1 + d('vllm:spec_decode_num_accepted_tokens') / d('vllm:spec_decode_num_drafts'):.3f}; set() calls {len(calls)}, middle {calls[len(calls) // 2][:10] if calls else None}; active {m.active_lora_ids[:4].tolist()} per {m.num_tokens_per_lora[:4].tolist()} flag {m.no_lora_flag_cpu.tolist()} default {m.default_num_active_loras_cpu.tolist()}")


if __name__ == "__main__": main()
