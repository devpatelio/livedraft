<p align="center">
  <img src="docs/logo.png" alt="LiveDraft logo: a smiling quokka at a laptop" width="320">
</p>

# livedraft

**Speculative decoding that keeps learning while it serves.** `livedraft` is a plugin for
[vLLM](https://github.com/vllm-project/vllm) that trains the drafter on the traffic your server is already handling, and
swaps in the improved drafter without a restart.

A drafter is usually trained once and then frozen. It guesses worse when users bring new LoRA adapters, longer answers or
other tasks, and the server slows down. With `livedraft` it adapts by itself. The target model still checks every drafted
token, so a bad draft costs time, never correctness.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img alt="A vLLM server copies its target model's hidden states and tokens into shared memory. A trainer reads them, takes training steps on 16 new and 16 old pieces of traffic, and publishes new drafter weights every 8 steps. The server swaps them in between two decode steps." src="docs/how-it-works-light.svg">
</picture>

1. **Capture.** The target model has already computed the hidden states a drafter learns from. The server copies them, with
   the tokens, into shared memory, so the trainer never has to run the target model.
2. **Train.** The trainer cuts the traffic into 128-token pieces. Each step learns from 16 new pieces and 16 older ones,
   drawn equally from all adapters so that none is forgotten. An EAGLE-3 drafter only knows some of the model's words; it
   learns the ones your traffic needs in place of ones nobody uses.
3. **Publish.** Every 8 steps the trainer writes the new weights to shared memory.
4. **Swap.** Each server brings them to its GPU in the background and puts them in place between two decode steps.

All LoRA adapters share one drafter, and one trainer can serve many servers on the same machine.

## Use

```bash
pip install "livedraft[server] @ git+https://github.com/devpatelio/livedraft"

# 1. Your usual server, plus one environment variable
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "method": "eagle3", "num_speculative_tokens": 3}'

# 2. A trainer, on another GPU (or on the same one, see below)
CUDA_VISIBLE_DEVICES=1 livedraft train --dir /dev/shm/livedraft --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000

# 3. Whenever you like: save what it has learned as an ordinary drafter checkpoint
livedraft export --dir /dev/shm/livedraft my-drafter
```

For DFlash, use `--lora-lr 1e-3`.

Only one GPU? The trainer can share it. Leave it a fifth of the memory, and it trains only while the server has room:

```bash
LIVEDRAFT_DIR=/dev/shm/livedraft vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.8 --speculative-config ...
livedraft train --dir /dev/shm/livedraft --share http://localhost:8000 \
    --lora-rank 32 --lora-lr 3e-4 --every 40 --max-rows 10000
```

On a busy server, three drafted tokens was the best of the five depths we tried with EAGLE-3; with five, the median request took
almost five times as long. On a quiet server five is faster.

Adding adapters to a quiet server? While `livedraft practice --only-new` runs, every adapter you load answers made-up
questions, so the drafter knows it before its first request. On a busy server this slows other requests down.

Start more servers with the same `LIVEDRAFT_DIR` and they all teach, and all use, the same drafter. Servers and trainer can
be started, stopped and restarted in any order; the newest weights stay in shared memory.

| Setting | Meaning | Default |
|---|---|---|
| `LIVEDRAFT_DIR` | shared-memory directory; unset means no live learning | |
| `LIVEDRAFT_SAMPLE` | learn from one in this many requests; with N servers, N is a good choice | 1 |
| `LIVEDRAFT_RING_GB` | shared memory per server for traffic the trainer has not read yet | 4 |
| `LIVEDRAFT_LORA_PAGES` | keep LoRA adapters in this many pages of 16 ranks; see [Many adapters?](#many-adapters) | off |
| `--every` | pieces of new traffic per training step; we use 40, or 160 when a DFlash trainer shares the server's GPU | 16 |
| `--lora-rank` | train small changes of this rank instead of the whole drafter, which takes less GPU memory and time; we use 32 | 0 (off) |
| `--share` | address of the server whose GPU the trainer shares; it pauses while requests wait or more than 32 run | off |
| `--memory-gb` | CPU memory for past traffic to replay | 32 |

See `livedraft train --help` for the rest.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Average time per request with a drafter trained once and with livedraft. At 2,000 tokens per second: 3.9 and 3.5 seconds. At 3,500: 6.4 and 4.9 seconds. At 5,000: 21.6 and 14.3 seconds." src="docs/results-light.svg" width="640">
</picture>

Requests arrive at random, and the drafter is EAGLE-3. With 64 requests always running, output tokens per second are:

| Drafter | Temperature | Trained once | livedraft | Gain |
|---|---|---|---|---|
| EAGLE-3 | 0 | 5,362 | 5,757 | **+7.4%** |
| EAGLE-3 | 0.7 | 4,998 | 5,394 | **+7.9%** |
| EAGLE-3 | 1.0 | 4,904 | 5,208 | **+6.2%** |
| DFlash | 0 | 5,723 | 5,864 | **+2.5%** |
| DFlash | 0.7 | 5,368 | 5,527 | **+3.0%** |
| DFlash | 1.0 | 5,174 | 5,320 | **+2.8%** |

Qwen3-8B on one H100 with vLLM 0.33, 12 LoRA adapters, three drafted tokens and the settings in
[`lora_kernels`](lora_kernels); averages of two runs. The work changes as
the server runs: chat, long math, long code, new styles and languages, then chat again. Both drafters start out trained on
the chat. The trainer has a second GPU, which the numbers do not count.

The numbers above train the whole drafter. With `--lora-rank 32`, 64 requests always running and temperature 0, the gains are
**+8.7%** for EAGLE-3 and **+6.4%** for DFlash (averages of three runs).

On real traffic, one GPU is enough. We replayed 52,878 WildChat prompts at their recorded times, to 24 adapters on a server
that is 95% busy. Median time per request, averaged over two samples of the traffic:

| Drafter | GPUs | EAGLE-3 | DFlash |
|---|---|---|---|
| Trained once | 1 | 24.2 s | 6.9 s |
| livedraft, trainer on the same GPU (`--share`) | 1 | **7.3 s** | **4.6 s** |
| livedraft, trainer on a second GPU | 2 | **4.8 s** | **4.1 s** |

On the same GPU, livedraft drafts better at every load we tried: 16–18% more tokens per step for EAGLE-3 and 4–5% for DFlash. The
time saved depends on how busy the server is. With 80% and 50% of that traffic, EAGLE-3's median is 27% and 3% lower, and DFlash's
is the same. On a server that always has more than 32 requests running, a trainer that shares its GPU never runs.

## Paper, blog and data

`livedraft` comes from FleetSpec, our research on one drafter that keeps learning for a whole fleet of LoRA adapters.
[`fleetspec`](fleetspec) has the paper and the results behind it:

- **Paper:** [FleetSpec](fleetspec/fleetspec_main.pdf), with the
  [LaTeX source](fleetspec/latex)
- **Blog post:** [FleetSpec: One Continually Trained Drafter for Fast Multi-LoRA Speculative Decoding](https://devpatelio.github.io/livedraft/fleetspec/), with
  interactive charts
- **Data:** [CSV tables](fleetspec/data) of the results, and the [measurements](fleetspec/code/figure-inputs.json.gz) the
  figures are drawn from
- **Upstream:** [vLLM PR #73024](https://github.com/vllm-project/vllm/pull/73024) (open) lets vLLM's adaptive verification run with LoRA adapters, one of the
  serving changes in the paper
- **Figures:** `python fleetspec/code/figures.py` redraws every figure and table of the paper; it needs numpy and matplotlib.

## What works

- vLLM 0.33, checked at startup: the plugin hooks vLLM's internals.
- EAGLE-3 drafters in the speculators format and DFlash drafters.
- One GPU per server, with or without LoRA adapters, prefix caching and sampling.

## Good to know

- **The trainer needs GPU time.** With `--lora-rank 32` a DFlash trainer takes 11.7 GiB instead of 27.5, small
  enough to share the server's GPU with `--share`. Use `--every 160` there for DFlash; with 40, requests were slower at light load.
- **Captured traffic** (token ids and hidden states) stays in shared memory and in the trainer's memory. Whoever can read
  `LIVEDRAFT_DIR` can read it. It is not written to disk.
- **All adapters share one drafter**, so one tenant's traffic shapes the drafts of another. Drafts never change what the
  model would say, but they do change timing.
- If capturing ever fails, the server logs it and goes on without it.

## Many adapters?

vLLM gives every adapter slot room for `--max-lora-rank`, so accepting one large adapter makes all of them large. With
`LIVEDRAFT_LORA_PAGES`, each adapter takes only the memory its own rank needs, and adaptive verification works with LoRA.
With 256 adapters, a few of them large, a server with a live drafter goes from 3,335 to 8,423 tokens per second:

```bash
LIVEDRAFT_LORA_PAGES=192 vllm serve Qwen/Qwen3-8B --enable-lora --max-loras 64 --max-lora-rank 256 --max-cpu-loras 256 \
    --speculative-config '{"model": "z-lab/Qwen3-8B-DFlash-b16", "method": "dflash", "num_speculative_tokens": 7, "enable_adaptive_verification": true}'
```

A page holds 16 ranks, so an adapter of rank 64 takes 4. Requests wait while the adapters of a batch do not fit. It works
with or without `LIVEDRAFT_DIR`, on one GPU per server, and does not support adapters that change the embeddings or the
output layer.

[`lora_kernels`](lora_kernels) has settings that make plain vLLM faster on an H100 when a batch is spread over 8 or more
LoRA adapters, and a script to measure it.

## Tests

```bash
git clone https://github.com/devpatelio/livedraft && cd livedraft
pip install -e ".[test]" && pytest
```

The tests need neither a GPU nor vLLM.

## License

[Apache 2.0](LICENSE)
