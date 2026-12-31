# LoRA kernel settings for the H100

When a batch is spread over many LoRA adapters, vLLM spends much of each decoding step in its two LoRA kernels. These settings make
those kernels faster on an H100, and you do not need to change any of vLLM's code:

```bash
VLLM_TUNED_CONFIG_FOLDER=$PWD/h100 vllm serve Qwen/Qwen3-8B --enable-lora ...
```

Here is what you can expect, in tokens per second, for Qwen3-8B with 64 requests and 24 public adapters of rank up to 64 on vLLM 0.33:

| Adapters in the batch | 0 | 1 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|
| Plain, vLLM 0.33 | 7,776 | 4,387 | 4,008 | 3,419 | 2,606 | 2,101 |
| Plain, vLLM's fix | 7,745 | 5,534 | 5,187 | 4,587 | 3,681 | 3,064 |
| **Plain, `h100`** | 7,716 | 5,408 | 5,171 | 4,921 | 4,138 | **3,599** |
| EAGLE-3, vLLM 0.33 | 14,533 | 9,457 | 9,275 | 8,321 | 7,108 | 6,184 |
| EAGLE-3, vLLM's fix | 14,491 | 9,405 | 9,227 | 8,316 | 7,105 | 6,177 |
| **EAGLE-3, `h100`** | 14,345 | 9,469 | 9,568 | 9,146 | 8,067 | **7,168** |

Use them when your batches mix about 8 adapters or more, where they are 6–18% faster than vLLM's fix alone. With fewer adapters, plain
decoding can be up to 5% slower.

**What is vLLM's fix?** It is [vLLM #61087](https://github.com/vllm-project/vllm/pull/61087), and most of the gain for plain decoding
comes from it. vLLM 0.33 splits small batches into more pieces than there is work for, so many of them are empty. The fix stops that. It
is included from vLLM 0.35 on. For vLLM 0.33, the folder `vllm-61087` gives you the same settings for models the size of Qwen3-8B.

**Why it matters for speculative decoding.** Only batches of fewer than 128 tokens are affected. That includes 64 plain requests, but not
the same 64 with three drafted tokens each. So on vLLM 0.33, the speedup from speculative decoding appears to grow with the number of
adapters, from 1.9× to 2.9×. With the fix, or with `h100`, it stays between 1.7× and 2.0×.

## Measure it yourself

```bash
python bench.py Qwen/Qwen3-8B --settings default vllm-61087 h100 \
    --drafter '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'
```

You do not need any adapters of your own. The script makes one that leaves the output unchanged but costs just as much to run. To test
yours, pass them with `--adapters`.

vLLM looks settings up by the name of your GPU, which here is `NVIDIA H100 80GB HBM3`. Have a different H100? Rename the files to match what
`torch.cuda.get_device_name()` prints, with underscores for spaces, and measure before you rely on them.
