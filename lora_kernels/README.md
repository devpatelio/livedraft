# LoRA kernel settings for the H100

When a batch is spread over many LoRA adapters, much of each decoding step goes to vLLM's two LoRA kernels. These settings
make them faster on an H100, with no change to vLLM's code:

```bash
VLLM_TUNED_CONFIG_FOLDER=$PWD/h100 vllm serve Qwen/Qwen3-8B --enable-lora ...
```

Tokens per second, Qwen3-8B, 64 requests, 24 public adapters of rank up to 64, vLLM 0.33:

| Adapters in the batch | 0 | 1 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|
| Plain, vLLM 0.33 | 7,776 | 4,387 | 4,008 | 3,419 | 2,606 | 2,101 |
| Plain, vLLM's fix | 7,745 | 5,534 | 5,187 | 4,587 | 3,681 | 3,064 |
| **Plain, `h100`** | 7,716 | 5,408 | 5,171 | 4,921 | 4,138 | **3,599** |
| EAGLE-3, vLLM 0.33 | 14,533 | 9,457 | 9,275 | 8,321 | 7,108 | 6,184 |
| EAGLE-3, vLLM's fix | 14,491 | 9,405 | 9,227 | 8,316 | 7,105 | 6,177 |
| **EAGLE-3, `h100`** | 14,345 | 9,469 | 9,568 | 9,146 | 8,067 | **7,168** |

Use them from about 8 adapters up, where they add 6–18% to vLLM's fix. With fewer, plain decoding can be up to 5% slower.

**vLLM's fix** is [vLLM #61087](https://github.com/vllm-project/vllm/pull/61087), and the larger part of the plain gain is
theirs. vLLM 0.33 splits small batches into more pieces than there is work, so many of them are empty. The fix stops that;
until it is in a release, the folder `vllm-61087` gives the same settings for models the size of Qwen3-8B.

It matters when you measure speculative decoding. Only batches of fewer than 128 tokens are affected: 64 plain requests
are, but the same 64 with three drafted tokens each are not. So on vLLM 0.33 the speedup from speculative decoding appears to
grow with the number of adapters, from 1.9× to 2.9×. With the fix, or with `h100`, it stays between 1.7× and 2.0×.

## Measure it yourself

```bash
python bench.py Qwen/Qwen3-8B --settings default vllm-61087 h100 \
    --drafter '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'
```

You need no adapters: the script makes one that changes nothing but costs as much to run. Pass your own with `--adapters`.

vLLM finds settings by the name of the GPU, here `NVIDIA H100 80GB HBM3`. For another kind of H100, rename the files to what
`torch.cuda.get_device_name()` says, with underscores, and measure first.
