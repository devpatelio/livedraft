# ICML program: what a multi-LoRA server knows that other online drafters do not

Branch `autoresearch/icml`, started 2026-12-17 08:00 UTC, about 24 h on eight H100s. Nothing here touches `main` or the paper.

## Why
The outside review asks for: (1) a per-adapter draft-LoRA baseline, (2) a second target model, (3) a mechanism test with identical prefixes,
(4) an explanation of when specialisation pays, and the user asks for a new method. Prior work (OSD, Aurora, EvoSpec, vLLM RFC 52038) learns
draft weights from traffic. None found so far uses the adapter's own weights, which a multi-LoRA server holds from registration.

## Method under test: adapter inheritance
DFlash layers have the target's shapes. The shared drafter runs the request's own LoRA in its layers through a map shared by all adapters:
dW(d, m) = sum over target layers l of alpha[d, m, l] * B[l, m] A[l, m], plus optional low-rank maps of the residual stream.
No per-tenant training and no tenant data; it applies from the first request, also to adapters never seen in training.

Reason to expect a gain: features carry the adapter only at verified positions, so inside a draft block the drafter must guess the adapter's
effect. Predictions: the gain grows with depth in the block; another adapter's weights hurt; gains are largest on adapters unlike the pool.

Rejected if, on unseen adapters, own weights do not beat both the pooled drafter and wrong weights in both folds and a second seed.

## Experiments, in order
| # | Question | Comparison |
|---|---|---|
| E1 | Does inheritance help unseen adapters? | pooled, scalar, bridge, frozen-drafter bridge; own / none / wrong weights; folds h0, h1, public to style |
| E2 | Reviewer 1: per-adapter draft LoRAs | shared, per-adapter LoRA, inheritance, both; tau against per-tenant data budget |
| E3 | Live stream | E2 winners in the shifting stream and changing fleet |
| E4 | When does specialisation pay? | prompts (same / mixed) x target (fixed / many adapters): frozen, shared, per-domain LoRA, per-target LoRA, adapt-then-freeze |
| E5 | Mechanism | identical token prefixes under all adapters: identity probe, and tau with own / swapped features |
| E6 | Second target | Llama-3.1-8B-Instruct with public adapters: E1, pooled vs specialists, feature swap |
| E7 | Which draft weights to train | full, all-linear LoRA, q+o, q+v (EvoSpec), q+o+MLP: tau, memory, step time |
| E8 | Real server | whatever survives, in vLLM: tokens/s and latency, including the cost of the method itself |

## Rules
Same data, steps, loss, micro-batching and test prompts in every arm of a comparison. One-seed results are signals; claims need at least two
seeds and both folds. Failed ideas are written down in `research/icml/RESULTS.md` with their numbers. bf16 only, no FP8.
