"""How fast vLLM decodes a batch spread over many LoRA adapters, under different settings of its LoRA kernels.

    python bench.py Qwen/Qwen3-8B --settings default h100
    python bench.py Qwen/Qwen3-8B --settings default h100 --drafter '{"model": "...", "method": "eagle3", "num_speculative_tokens": 3}'

Without --adapters it makes an adapter that changes nothing, which costs the same to run. Each setting gets its own process.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ASK = ["Explain how a suspension bridge carries its load.", "Write a Python function that merges overlapping intervals.",
       "A train travels 180 km in 2.5 hours. What is its average speed? Show your steps.", "Summarize the causes of the French Revolution.",
       "Write a short story about a lighthouse keeper.", "Compare merge sort and quicksort.", "How do vaccines train the immune system?",
       "Draft an email that asks a landlord to repair a heater."]
REPEATS = 3


def write_adapter(path: Path, config, rank: int) -> None:
    """Save a LoRA adapter for every linear layer of a Llama-like model. Its B matrices are zero, so it changes no output."""
    import torch
    from safetensors.torch import save_file
    h, m = config.hidden_size, config.intermediate_size
    head = getattr(config, "head_dim", None) or h // config.num_attention_heads
    q, kv = head * config.num_attention_heads, head * config.num_key_value_heads
    shapes = {"self_attn.q_proj": (h, q), "self_attn.k_proj": (h, kv), "self_attn.v_proj": (h, kv), "self_attn.o_proj": (q, h),
              "mlp.gate_proj": (h, m), "mlp.up_proj": (h, m), "mlp.down_proj": (m, h)}
    tensors = {}
    for layer in range(config.num_hidden_layers):
        for module, (inputs, outputs) in shapes.items():
            name = f"base_model.model.model.layers.{layer}.{module}"
            tensors[f"{name}.lora_A.weight"] = torch.randn(rank, inputs, dtype=torch.bfloat16)
            tensors[f"{name}.lora_B.weight"] = torch.zeros(outputs, rank, dtype=torch.bfloat16)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps(dict(
        peft_type="LORA", task_type="CAUSAL_LM", r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
        target_modules=[s.split(".")[1] for s in shapes])))


def full_batch_rate(steps, start: int, stop: int) -> float:
    """Tokens per second while every request is running: from all of them having `start` tokens until one has `stop`.

    `steps` holds, for each step, the time and how many tokens each request has so far.
    """
    begin = next((s for s in steps if min(s[1]) >= start), None)
    end = begin and next((s for s in steps if s[0] > begin[0] and max(s[1]) >= stop), None)
    if not end:
        raise ValueError("the requests were never all running at once")
    return (sum(end[1]) - sum(begin[1])) / (end[0] - begin[0])


def measure(args) -> None:
    """One process: one kernel setting, with or without the drafter."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    asks = [json.loads(line) for line in open(args.prompts)] if args.prompts else ASK
    prompts = [tokenizer.apply_chat_template([dict(role="user", content=a)], tokenize=False, add_generation_prompt=True) for a in asks]
    llm = LLM(args.model, dtype="bfloat16", enable_lora=True, max_lora_rank=args.rank, max_loras=max(args.counts), max_model_len=4096,
              max_num_seqs=args.requests, gpu_memory_utilization=.85, speculative_config=args.drafter and json.loads(args.drafter))
    engine, serial = llm.llm_engine, 0

    def batch(adapters: int, tokens: int):
        nonlocal serial
        order = []
        for i in range(args.requests):
            j = i % adapters if adapters else 0
            lora = LoRARequest(f"adapter-{j}", j + 1, args.adapters[j % len(args.adapters)]) if adapters else None
            order.append(f"r{serial}")
            engine.add_request(f"r{serial}", prompts[i % len(prompts)], SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False), lora_request=lora)
            serial += 1
        lengths, steps = dict.fromkeys(order, 0), []
        while engine.has_unfinished_requests():
            for out in engine.step():
                # vLLM may add a suffix to the id
                lengths[out.request_id.split("-")[0]] = len(out.outputs[0].token_ids)
            steps.append((time.perf_counter(), list(lengths.values())))
        return steps

    rates = {}
    for n in args.counts:
        batch(n, 8)     # loads the adapters and warms up
        rates[n] = [full_batch_rate(batch(n, 400), 8, 360) for _ in range(REPEATS)]
    Path(args.result).write_text(json.dumps(rates))
    try:
        engine.engine_core.shutdown()
    finally:
        os._exit(0)     # vLLM may hang on exit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--settings", nargs="+", default=["default", "h100"], help="'default', or a folder for VLLM_TUNED_CONFIG_FOLDER")
    p.add_argument("--drafter", help="a vLLM speculative config, to also measure with speculative decoding")
    p.add_argument("--counts", nargs="+", type=int, default=[0, 1, 4, 8, 16, 24], help="how many adapters a batch is spread over")
    p.add_argument("--requests", type=int, default=64, help="requests in the batch")
    p.add_argument("--adapters", nargs="+", help="LoRA adapter folders, reused in turn if there are fewer than --counts asks for")
    p.add_argument("--rank", type=int, default=64, help="highest rank of the adapters; also that of the adapter made here")
    p.add_argument("--prompts", help="a file with one question per line, each a JSON string")
    p.add_argument("--out", help="save all measurements to this JSON file")
    p.add_argument("--result", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.result:
        return measure(args)

    found = []
    with tempfile.TemporaryDirectory() as tmp:
        if not args.adapters:
            from transformers import AutoConfig
            args.adapters = [f"{tmp}/adapter"]
            write_adapter(Path(args.adapters[0]), AutoConfig.from_pretrained(args.model), args.rank)
        for setting in args.settings:
            folder = Path(setting) if Path(setting).is_dir() else Path(__file__).parent / setting
            if setting != "default" and not folder.is_dir():
                p.error(f"no such settings folder: {setting}")
            env = {k: v for k, v in os.environ.items() if k != "VLLM_TUNED_CONFIG_FOLDER"}
            if setting != "default":
                env["VLLM_TUNED_CONFIG_FOLDER"] = str(folder.resolve())
            for drafter in (None, args.drafter) if args.drafter else (None,):
                cmd = [sys.executable, __file__, args.model, "--result", f"{tmp}/result.json", "--requests", str(args.requests), "--rank", str(args.rank),
                       "--counts", *map(str, args.counts), "--adapters", *args.adapters]
                cmd += (["--drafter", drafter] if drafter else []) + (["--prompts", args.prompts] if args.prompts else [])
                print(f"measuring {setting}{' with the drafter' if drafter else ''} ...", file=sys.stderr, flush=True)
                log = Path(tmp) / "log.txt"
                with open(log, "w") as f:
                    code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
                if code or not Path(f"{tmp}/result.json").exists():
                    sys.exit(f"vLLM failed:\n{log.read_text()[-3000:]}")
                rates = json.loads(Path(f"{tmp}/result.json").read_text())
                Path(f"{tmp}/result.json").unlink()
                found.append(dict(settings=setting, drafter=bool(drafter), tokens_per_s=rates))
    if args.out:
        Path(args.out).write_text(json.dumps(found, indent=1))
    print("tokens/s, by number of adapters in the batch")
    print("| settings | " + " | ".join(map(str, args.counts)) + " |\n|---|" + "---|" * len(args.counts))
    for r in found:
        print(f"| {r['settings']}{', drafter' if r['drafter'] else ''} | " + " | ".join(f"{statistics.mean(r['tokens_per_s'][str(n)]):,.0f}" for n in args.counts) + " |")


if __name__ == "__main__":
    main()
