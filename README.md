<p align="center">
  <img src="docs/logo.png" alt="LiveDraft logo: a smiling quokka at a laptop" width="320">
</p>

# LiveDraft

LiveDraft is a [vLLM](https://github.com/vllm-project/vllm) plugin that makes speculative decoding faster by training the drafter while
your server runs.

The drafter learns from the requests your server is already handling. The new weights are swapped in without a restart. All your LoRA
adapters share one drafter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="A vLLM server copies its target model's hidden states and tokens into shared memory. A trainer reads them, takes training steps on 16 new and 16 old pieces of traffic, and publishes new drafter weights every 8 steps. The server swaps them in between two decode steps." src="docs/how-it-works-light.svg">
</picture>

## Use

You need vLLM 0.33 and an EAGLE-3 or DFlash drafter.

```bash
pip install "livedraft[server] @ git+https://github.com/devpatelio/livedraft"

# Start your server
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'

# Start the trainer on another GPU
CUDA_VISIBLE_DEVICES=1 livedraft train --dir /dev/shm/livedraft --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000

# Save the trained drafter
livedraft export --dir /dev/shm/livedraft my-drafter
```

For DFlash, use `--lora-lr 1e-3`. Run `livedraft train --help` to see all the options.

## Learn more

Read the [FleetSpec blog post](https://devpatelio.github.io/livedraft/fleetspec/) for how it works and the results.

## License

[Apache 2.0](LICENSE)
