# LoRA kernel settings for the H100

If a batch contains many LoRA adapters, vLLM uses much of each decode step in its two LoRA kernels. These settings make the two kernels
faster on an H100. You do not need to change the vLLM code.

```bash
VLLM_TUNED_CONFIG_FOLDER=$PWD/h100 vllm serve Qwen/Qwen3-8B --enable-lora ...
```

The table shows the throughput in tokens per second. The test uses Qwen3-8B, vLLM 0.33, 64 requests and 24 public adapters with a maximum
rank of 64.

| Adapters in the batch | 0 | 1 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|
| Plain, vLLM 0.33 | 7,776 | 4,387 | 4,008 | 3,419 | 2,606 | 2,101 |
| Plain, vLLM's fix | 7,745 | 5,534 | 5,187 | 4,587 | 3,681 | 3,064 |
| **Plain, `h100`** | 7,716 | 5,408 | 5,171 | 4,921 | 4,138 | **3,599** |
| EAGLE-3, vLLM 0.33 | 14,533 | 9,457 | 9,275 | 8,321 | 7,108 | 6,184 |
| EAGLE-3, vLLM's fix | 14,491 | 9,405 | 9,227 | 8,316 | 7,105 | 6,177 |
| **EAGLE-3, `h100`** | 14,345 | 9,469 | 9,568 | 9,146 | 8,067 | **7,168** |

Use these settings if your batches contain approximately 8 or more adapters. They are then 6–18% faster than the vLLM fix alone. With
fewer adapters, plain decoding can be up to 5% slower.

**The vLLM fix.** The fix is [vLLM #61087](https://github.com/vllm-project/vllm/pull/61087). It causes most of the gain for plain decoding.
vLLM 0.33 divides small batches into too many pieces, and many of these pieces are empty. The fix prevents this. vLLM 0.35 and later
versions include the fix. For vLLM 0.33, use the folder `vllm-61087`. It gives the same settings for models of the size of Qwen3-8B.

**The effect on speculative decoding.** The problem occurs only in batches of fewer than 128 tokens. A batch of 64 plain requests has this
problem. A batch of 64 requests with three draft tokens each does not. Thus, on vLLM 0.33, the gain from speculative decoding seems to
increase with the number of adapters, from 1.9× to 2.9×. With the fix or with `h100`, the gain stays between 1.7× and 2.0×.

## Measure the difference

```bash
python bench.py Qwen/Qwen3-8B --settings default vllm-61087 h100 \
    --drafter '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'
```

You do not need your own adapters. The script makes an adapter that does not change the output. This adapter uses the same time as a real
adapter. To test your own adapters, use `--adapters`.

vLLM finds the settings by the name of your GPU. The name for these files is `NVIDIA H100 80GB HBM3`. If you have a different H100, do these
steps:

1. Get the name of your GPU from `torch.cuda.get_device_name()`.
2. Change the names of the files to this name. Use underscores for spaces.
3. Measure the throughput before you use the settings.
