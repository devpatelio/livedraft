<p align="center">
  <img src="docs/logo.png" alt="LiveDraft logo: a smiling quokka at a laptop" width="320">
</p>

# LiveDraft

**Speculative decoding that keeps learning while it serves.** LiveDraft is a plugin for
[vLLM](https://github.com/vllm-project/vllm) that trains your drafter on the traffic your server is already handling, then swaps in
the improved version without a restart.

New to speculative decoding? A small model, the *drafter*, guesses the next few tokens, and your large *target* model checks them all at
once. The better the guesses, the faster your server.

The catch is that a drafter is usually trained once and then frozen. When users bring new LoRA adapters, longer answers or different
tasks, its guesses get worse and your server slows down. LiveDraft lets it adapt on its own. And because the target model still
checks every drafted token, a bad guess only costs time, never correctness.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="A vLLM server copies its target model's hidden states and tokens into shared memory. A trainer reads them, takes training steps on 16 new and 16 old pieces of traffic, and publishes new drafter weights every 8 steps. The server swaps them in between two decode steps." src="docs/how-it-works-light.svg">
</picture>

1. **Capture.** Your target model already computes the hidden states a drafter learns from. The server copies them into shared memory
   along with the tokens, so the trainer never has to run the target model itself.
2. **Train.** The trainer splits the traffic into 128-token pieces. Each step learns from 16 new pieces and 16 older ones, with the
   older ones drawn equally from all adapters so that none is forgotten. EAGLE-3 can only draft from a limited vocabulary, so the trainer
   also swaps tokens nobody uses for the ones your traffic needs.
3. **Publish.** Every 8 steps, the trainer writes the new weights to shared memory.
4. **Swap.** Each server loads them onto its GPU in the background and puts them in place between decode steps.

All your LoRA adapters share one drafter, and one trainer can look after many servers on the same machine.

## Use

```bash
pip install "livedraft[server] @ git+https://github.com/devpatelio/livedraft"

# 1. Start your usual server, with one extra environment variable
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'

# 2. Start a trainer on another GPU (or on the same one, see below)
CUDA_VISIBLE_DEVICES=1 livedraft train --dir /dev/shm/livedraft --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000

# 3. Whenever you like, save what it has learned as an ordinary drafter checkpoint
livedraft export --dir /dev/shm/livedraft my-drafter
```

Using DFlash? Set `--lora-lr 1e-3` instead.

Only have one GPU? No problem, the trainer can share it. Leave it a fifth of the memory, and it will train only when the server has room:

```bash
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.8 --speculative-config ...
livedraft train --dir /dev/shm/livedraft --share http://localhost:8000 \
    --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000
```

How many tokens should you draft? On a busy server, three worked best of the five draft lengths we tried with EAGLE-3. With five, the
median request took almost five times as long. On a quiet server, five is faster.

Adding adapters to a quiet server? Run `livedraft practice --only-new` alongside it. Every adapter you load will answer some made-up
questions, so the drafter gets to know it before its first real request. Skip this on a busy server, where it slows other requests down.

Running more than one server? Start them all with the same `LIVEDRAFT_DIR`, and they will all teach and use the same drafter. You can start, stop
and restart servers and the trainer in any order, since the newest weights stay in shared memory.

| Setting | Meaning | Default |
|---|---|---|
| `LIVEDRAFT_DIR` | shared-memory directory; leave it unset to turn live learning off | |
| `LIVEDRAFT_SAMPLE` | learn from one request in every N; your number of servers is a good choice for N | 1 |
| `LIVEDRAFT_RING_GB` | shared memory (GiB) per server for traffic the trainer has not read yet | 4 |
| `LIVEDRAFT_LORA_PAGES` | store LoRA adapters in this many pages of 16 ranks; see [Many adapters?](#many-adapters) | off |
| `--every` | pieces of new traffic to wait for before each training step; we use 40, or 160 when a DFlash trainer shares the server's GPU | 16 |
| `--lora-rank` | train a LoRA of this rank instead of the whole drafter, which saves GPU memory and time; we use 32 | 0 (off) |
| `--share` | address of the server whose GPU the trainer shares; it pauses while requests wait or more than 32 run | off |
| `--memory-gb` | CPU memory (GiB) for past traffic to replay | 32 |

Run `livedraft train --help` to see the rest.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Average time per request with a drafter trained once and with LiveDraft. At 2,000 tokens per second: 3.9 and 3.5 seconds. At 3,500: 6.4 and 4.9 seconds. At 5,000: 21.6 and 14.3 seconds." src="docs/results-light.svg" width="640">
</picture>

Here, requests arrive at random and the drafter is EAGLE-3. When 64 requests are running at all times, throughput in output tokens per
second looks like this:

| Drafter | Temperature | Trained once | LiveDraft | Gain |
|---|---|---|---|---|
| EAGLE-3 | 0 | 5,362 | 5,757 | **+7.4%** |
| EAGLE-3 | 0.7 | 4,998 | 5,394 | **+7.9%** |
| EAGLE-3 | 1.0 | 4,904 | 5,208 | **+6.2%** |
| DFlash | 0 | 5,723 | 5,864 | **+2.5%** |
| DFlash | 0.7 | 5,368 | 5,527 | **+3.0%** |
| DFlash | 1.0 | 5,174 | 5,320 | **+2.8%** |

We measured this with Qwen3-8B on one H100, using vLLM 0.33, 12 LoRA adapters, three drafted tokens and the settings in
[`lora_kernels`](lora_kernels). Each number is the average of two runs. The work changes as the server runs: chat, long math, long code,
new styles and languages, then chat again. Both drafters start out trained on the chat. The trainer runs on a second GPU, which these
numbers do not count.

Those runs train the whole drafter. Training a LoRA instead does even better: with `--lora-rank 32`, 64 requests running and
temperature 0, the gains are **+8.7%** for EAGLE-3 and **+6.4%** for DFlash (average of three runs).

On real traffic, one GPU is all you need. We replayed 52,878 WildChat prompts at their recorded times, spread over 24 adapters, on a server
that is 95% busy. This is the median time per request, averaged over two samples of the traffic:

| Drafter | GPUs | EAGLE-3 | DFlash |
|---|---|---|---|
| Trained once | 1 | 24.2 s | 6.9 s |
| LiveDraft, trainer on the same GPU (`--share`) | 1 | **7.3 s** | **4.6 s** |
| LiveDraft, trainer on a second GPU | 2 | **4.8 s** | **4.1 s** |

Even on a shared GPU, LiveDraft drafts better at every load we tried, with 16–18% more tokens per step for EAGLE-3 and 4–5% for DFlash.
How much time that saves depends on how busy your server is. At 80% and 50% of that traffic, EAGLE-3's median time is 27% and 3% lower, while
DFlash's stays the same. One thing to watch for: a trainer that shares the GPU pauses whenever more than 32 requests are running, so on a
server that never drops below that, it never gets to train.

## Blog post

LiveDraft comes from FleetSpec, our work on a single drafter that keeps learning for a whole fleet of LoRA adapters. Want the full story?
The blog post walks through how it works and what we measured:
[FleetSpec: One Continually Trained Drafter for Fast Multi-LoRA Speculative Decoding](https://devpatelio.github.io/livedraft/fleetspec/).

We are also working to bring part of this to vLLM itself. [vLLM PR #73024](https://github.com/vllm-project/vllm/pull/73024) (open) lets
adaptive verification run with LoRA adapters.

## What works

- vLLM 0.33. The plugin hooks into vLLM's internals, so it checks the version at startup.
- EAGLE-3 drafters in the speculators format, and DFlash drafters.
- One GPU per server, with or without LoRA adapters, prefix caching and sampling.

## Good to know

- **The trainer needs its share of a GPU.** With `--lora-rank 32`, a DFlash trainer takes 11.7 GiB instead of 27.5 GiB, which is small enough to
  share the server's GPU with `--share`. Use `--every 160` for DFlash in that case, since 40 made requests slower at light load.
- **Captured traffic stays in memory.** Token ids and hidden states live in shared memory and in the trainer's memory, and are never
  written to disk. Anyone who can read `LIVEDRAFT_DIR` can read them.
- **All adapters share one drafter.** One tenant's traffic shapes the drafts another tenant gets. That never changes what the model
  would say, but it can change timing.
- **Your server comes first.** If capturing traffic ever fails, the server logs the error and carries on without it.

## Many adapters?

By default, vLLM gives every adapter slot enough room for `--max-lora-rank`, so a single large adapter makes all of them take up more
memory. Set `LIVEDRAFT_LORA_PAGES`, and each adapter takes only the memory its own rank needs. It also lets adaptive verification work
with LoRA. With 256 adapters, a few of them large, a server with a live drafter goes from 3,335 to 8,423 tokens per second:

```bash
LIVEDRAFT_LORA_PAGES=192 vllm serve Qwen/Qwen3-8B --enable-lora --max-loras 64 --max-lora-rank 256 --max-cpu-loras 256 \
    --speculative-config '{"model": "z-lab/Qwen3-8B-DFlash-b16", "method": "dflash", "num_speculative_tokens": 7, "enable_adaptive_verification": true}'
```

A page holds 16 ranks, so an adapter of rank 64 takes 4 pages. If the adapters in a batch do not all fit, some requests wait their turn. This
works with or without `LIVEDRAFT_DIR`, on one GPU per server. Adapters that change the embeddings or the output layer are not supported.

Serving a batch spread over 8 or more adapters on an H100? [`lora_kernels`](lora_kernels) has settings that make plain vLLM faster too,
and a script to measure the difference on your own setup.

## Tests

```bash
git clone https://github.com/devpatelio/livedraft && cd livedraft
pip install -e ".[test]" && pytest
```

You do not need a GPU or vLLM to run them.

## License

[Apache 2.0](LICENSE)
