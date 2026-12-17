"""llama_vllm_check.py <names>: tokens per step of the untrained Llama DFlash drafter in vLLM on each adapter's 128 held-out prompts (greedy, 7 drafts), to compare with the simulator (donors.py, donor `none`, NT=128)."""
import json, os, sys
from llama_ids import D
DATA = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/llama/"


def main():
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    llm = LLM(D + "base", dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=1, max_model_len=4096, gpu_memory_utilization=0.8, seed=0, disable_log_stats=False, speculative_config=dict(method="dflash", model=D + "drafter", num_speculative_tokens=7))
    def counts():
        c = dict(d=0, a=0)
        for x in llm.get_metrics():
            if x.name == "vllm:spec_decode_num_drafts": c["d"] += x.value
            if x.name == "vllm:spec_decode_num_accepted_tokens": c["a"] += x.value
        return c
    for i, n in enumerate(sys.argv[1:]):
        R = json.load(open(DATA + f"{n}.rows.json")); P = R["prompts"][256:]; b = counts()
        o = llm.generate([dict(prompt_token_ids=p) for p in P], SamplingParams(temperature=0, max_tokens=384, seed=0), lora_request=LoRARequest(n, i + 1, D + "adapters/" + n)); e = counts(); dr, ac = e["d"] - b["d"], e["a"] - b["a"]
        same = sum(list(x.outputs[0].token_ids)[:64] == y[:64] for x, y in zip(o, R["greedy"][256:])) / len(P); print(f"[vllm] {n} tau {1 + ac / dr:.3f} steps {dr} first 64 tokens as cached {same:.2f}", flush=True)
    llm.llm_engine.engine_core.shutdown(); os._exit(0)


if __name__ == "__main__": main()
