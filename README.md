<p align="center">
  <img src="docs/logo.png" alt="LiveDraft logo: a smiling quokka at a laptop" width="320">
</p>

# LiveDraft

LiveDraft is a [vLLM](https://github.com/vllm-project/vllm) plugin that makes speculative decoding faster. It trains the drafter while
your server runs.

In speculative decoding, a small model (the *drafter*) predicts the next tokens. The large model (the *target model*) checks these
tokens in one step. Better predictions make the server faster.

Usually, a drafter is trained one time and does not change. Its predictions become worse when the traffic changes. New LoRA adapters,
longer answers and new tasks can cause this. LiveDraft trains the drafter on the requests that your server receives. The server loads
the new weights without a restart. The target model checks all tokens, so an incorrect prediction does not make the output incorrect.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="A vLLM server copies its target model's hidden states and tokens into shared memory. A trainer reads them, takes training steps on 16 new and 16 old pieces of traffic, and publishes new drafter weights every 8 steps. The server swaps them in between two decode steps." src="docs/how-it-works-light.svg">
</picture>

1. **Capture.** The target model calculates hidden states for each request. The server copies these hidden states and the tokens to
   shared memory. The trainer does not run the target model.
2. **Train.** The trainer divides the traffic into pieces of 128 tokens. Each training step uses 16 new pieces and 16 old pieces. The old
   pieces come equally from all adapters, so the drafter does not forget an adapter. An EAGLE-3 drafter has a limited vocabulary. The
   trainer replaces unused tokens in this vocabulary with tokens from your traffic.
3. **Publish.** The trainer writes new weights to shared memory after every 8 steps.
4. **Swap.** Each server copies the new weights to its GPU in the background. It starts to use them between two decode steps.

All LoRA adapters share one drafter. One trainer can train the drafter for many servers on the same machine.

## Use

Install LiveDraft:

```bash
pip install "livedraft[server] @ git+https://github.com/devpatelio/livedraft"
```

Start your server. Set `LIVEDRAFT_DIR` to a directory in shared memory:

```bash
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'
```

Start the trainer on a second GPU. For a DFlash drafter, use `--lora-lr 1e-3`:

```bash
CUDA_VISIBLE_DEVICES=1 livedraft train --dir /dev/shm/livedraft --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000
```

Save the trained drafter as a standard checkpoint. You can do this at any time:

```bash
livedraft export --dir /dev/shm/livedraft my-drafter
```

### One GPU

The trainer can use the same GPU as the server. Keep 20% of the GPU memory free for the trainer. The trainer runs only when the server
has capacity.

```bash
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.8 --speculative-config ...
livedraft train --dir /dev/shm/livedraft --share http://localhost:8000 \
    --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000
```

### More than one server

Use the same `LIVEDRAFT_DIR` for all servers. All servers then send traffic to the same trainer and use the same drafter. You can start
and stop the servers and the trainer in any sequence. The newest weights stay in shared memory.

### Number of draft tokens

On a busy server, use three draft tokens. We tested five draft lengths with EAGLE-3, and three gave the best results. With five draft
tokens, the median request time was almost five times as long. On a server with low load, five draft tokens are faster.

### New adapters

On a server with low load, run `livedraft practice --only-new` together with the server. Each new adapter then answers a set of
generated questions. The drafter learns from these answers before the adapter receives its first real request. Do not use this command
on a busy server, because it makes other requests slower.

### Settings

| Setting | Function | Default |
|---|---|---|
| `LIVEDRAFT_DIR` | The directory in shared memory. If you do not set it, live training is off. | |
| `LIVEDRAFT_SAMPLE` | The server captures one request in every N. We recommend the number of servers for N. | 1 |
| `LIVEDRAFT_RING_GB` | The shared memory (GiB) on each server for traffic that the trainer did not read. | 4 |
| `LIVEDRAFT_LORA_PAGES` | The number of memory pages for LoRA adapters. Refer to [Many adapters](#many-adapters). | off |
| `--every` | The number of new pieces of traffic before each training step. We use 40. We use 160 for a DFlash trainer that shares the GPU. | 16 |
| `--lora-rank` | The rank of the LoRA that the trainer trains. We use 32. This uses less GPU memory and time. With 0, the trainer trains the full drafter. | 0 |
| `--share` | The address of the server that shares its GPU. The trainer pauses while requests wait, or while more than 32 requests run. | off |
| `--memory-gb` | The CPU memory (GiB) for old traffic. | 32 |

To see all options, run `livedraft train --help`.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Average time per request with a drafter trained once and with LiveDraft. At 2,000 tokens per second: 3.9 and 3.5 seconds. At 3,500: 6.4 and 4.9 seconds. At 5,000: 21.6 and 14.3 seconds." src="docs/results-light.svg" width="640">
</picture>

This figure shows the average time for each request with an EAGLE-3 drafter. The requests arrive at random times.

The next table shows the throughput in output tokens per second. In this test, 64 requests run at all times.

| Drafter | Temperature | Trained once | LiveDraft | Gain |
|---|---|---|---|---|
| EAGLE-3 | 0 | 5,362 | 5,757 | **+7.4%** |
| EAGLE-3 | 0.7 | 4,998 | 5,394 | **+7.9%** |
| EAGLE-3 | 1.0 | 4,904 | 5,208 | **+6.2%** |
| DFlash | 0 | 5,723 | 5,864 | **+2.5%** |
| DFlash | 0.7 | 5,368 | 5,527 | **+3.0%** |
| DFlash | 1.0 | 5,174 | 5,320 | **+2.8%** |

These are the test conditions:

- The target model is Qwen3-8B on one H100, with vLLM 0.33.
- The server has 12 LoRA adapters and uses three draft tokens.
- The server uses the settings in [`lora_kernels`](lora_kernels).
- The traffic changes during the test. It starts with chat, then long math, long code, and new styles and languages. It ends with chat.
- Both drafters are trained on the chat traffic before the test.
- The trainer runs on a second GPU. The throughput does not include this GPU.
- Each number is the average of two runs.

In these runs, the trainer trains the full drafter. A LoRA gives better results. With `--lora-rank 32`, 64 requests and temperature 0, the
gain is **+8.7%** for EAGLE-3 and **+6.4%** for DFlash. These numbers are the average of three runs.

### Real traffic

We also sent 52,878 WildChat prompts to a server at their recorded times. The prompts use 24 adapters, and the server is 95% busy. The
table shows the median time for each request. Each number is the average of two samples of the traffic.

| Drafter | GPUs | EAGLE-3 | DFlash |
|---|---|---|---|
| Trained once | 1 | 24.2 s | 6.9 s |
| LiveDraft, trainer on the same GPU (`--share`) | 1 | **7.3 s** | **4.6 s** |
| LiveDraft, trainer on a second GPU | 2 | **4.8 s** | **4.1 s** |

With a shared GPU, LiveDraft gives more tokens for each decode step at all loads that we tested. The increase is 16–18% for EAGLE-3 and 4–5%
for DFlash.

The decrease in request time depends on the load. At 80% of this traffic, the median time for EAGLE-3 decreases by 27%. At 50% of this
traffic, it decreases by 3%. The median time for DFlash does not change at these two loads.

A trainer that shares the GPU pauses while more than 32 requests run. If your server always runs more than 32 requests, the trainer does
not train. Use a second GPU for that server.

## Blog post

LiveDraft is part of FleetSpec, our research on one drafter for many LoRA adapters. The blog post explains the method and the results:
[FleetSpec: One Continually Trained Drafter for Fast Multi-LoRA Speculative Decoding](https://devpatelio.github.io/livedraft/fleetspec/).

We also want to add a part of this work to vLLM. [vLLM PR #73024](https://github.com/vllm-project/vllm/pull/73024) is open. It lets
adaptive verification operate with LoRA adapters.

## Supported configurations

- vLLM 0.33. The plugin changes internal parts of vLLM, so it checks the version at startup.
- EAGLE-3 drafters in the speculators format, and DFlash drafters.
- One GPU for each server.
- Servers with or without LoRA adapters, prefix caching and sampling.

## Important information

- **GPU memory.** With `--lora-rank 32`, a DFlash trainer uses 11.7 GiB. Without it, the trainer uses 27.5 GiB. With 11.7 GiB, the trainer can
  share the GPU of the server. For DFlash with `--share`, use `--every 160`. A value of 40 made requests slower at low load.
- **Privacy.** LiveDraft keeps token IDs and hidden states in shared memory and in the memory of the trainer. It does not write them to
  disk. All users who can read `LIVEDRAFT_DIR` can read this data.
- **Shared drafter.** All adapters share one drafter. The traffic of one tenant changes the draft tokens for other tenants. This does not
  change the output of the model, but it can change the response time.
- **Errors.** If the capture of traffic fails, the server writes the error to the log and continues to operate.

## Many adapters

By default, vLLM gives each adapter slot sufficient memory for `--max-lora-rank`. One large adapter thus increases the memory for all
slots. With `LIVEDRAFT_LORA_PAGES`, each adapter uses only the memory that its rank needs. This setting also lets adaptive verification
operate with LoRA.

We tested a server with a live drafter and 256 adapters, where some adapters are large. The throughput increased from 3,335 to 8,423
tokens per second.

```bash
LIVEDRAFT_LORA_PAGES=192 vllm serve Qwen/Qwen3-8B --enable-lora --max-loras 64 --max-lora-rank 256 --max-cpu-loras 256 \
    --speculative-config '{"model": "z-lab/Qwen3-8B-DFlash-b16", "method": "dflash", "num_speculative_tokens": 7, "enable_adaptive_verification": true}'
```

- One page holds 16 ranks. For example, an adapter of rank 64 uses 4 pages.
- If the adapters in a batch do not fit in the pages, some requests wait.
- You can use this setting with or without `LIVEDRAFT_DIR`.
- This setting supports one GPU for each server.
- This setting does not support adapters that change the embeddings or the output layer.

If a batch contains 8 or more adapters on an H100, use the settings in [`lora_kernels`](lora_kernels). They also make vLLM faster without
LiveDraft. That directory includes a script to measure the difference on your server.

## Tests

The tests do not need a GPU or vLLM.

```bash
git clone https://github.com/devpatelio/livedraft && cd livedraft
pip install -e ".[test]" && pytest
```

## License

[Apache 2.0](LICENSE)
