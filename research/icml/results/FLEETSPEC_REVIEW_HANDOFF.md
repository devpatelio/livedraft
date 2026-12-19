# FleetSpec follow-up for the ICML experiment owner

Review of `autoresearch/icml` at `bbe17dc`. Planning only. No request to launch jobs.

## What I would change in the claims

The result worth defending is **when fresh data pays for a shared drafter**. I would keep the Llama replication and stop the final-projection and inheritance paths. The most important missing comparison is continuous updates versus occasional refresh and freezing **after representative history**, at the same serving budget.

I recomputed the following from the per-request logs. [Reproduction script](/home/dev_patel/lora_research/fleetspec-transfer/autoresearch/plan-261217-0808/review.py) checks that tenant, adapter version, batch index, request count within adapter and output token count agree across paired arms.

| DFlash workload | Requests to adapter versions absent from initial history | Share of output tokens there | Share of net verification steps saved there, live vs trained once |
|---|---:|---:|---:|
| Qwen changing fleet | 68.1–71.9% | 60.0–68.0% | 90.8–97.1% |
| Llama changing fleet | 72.0–72.6% | 73.5–82.6% | 81.2–97.4% |
| Qwen WildChat A after W_pre | 2.58–2.59% | 7.33–7.43% | Per-adapter verification counts unavailable |

The final column counts where the steps were saved, not whose examples caused the improvement. A previously absent adapter can receive its own feedback after arrival. WildChat measures absence from W_pre only. Its token shares use all logged tokens from the frozen runs. The studies differ in depth, length, training objective, and serving conditions. This is evidence of a workload mismatch, not a causal estimate of a coverage effect.

### E12 needs a control for disappearing incumbents

In `fleet_stream.py` lines 18–29, old adapters have fewer available prompts because some went to history. A tenant exits the active sampling pool when its prompt supply runs out. Of the final 1,200 requests, only **0 / 39 / 0** use one of the original six Qwen adapter versions. Llama has **44 / 107 / 59**. Version replacements also contribute. The original fleet largely disappears. This is a legitimate stress test. It cannot tell us how often to refresh a stable service.

All 12 reported post-stop differences reproduce. The two cutoffs reuse the same trajectories. When comparing continuing vs stopping after 2,400 requests, the **whole-stream reduction in steps** is 0.18 / 0.60 / 0.35% on Qwen and 0.85 / 0.39 / 0.20% on Llama. Three hundred updates precede the stop and another 150 are scheduled in the continuing arm, including a final batch with no future requests. Measure any real speedup. Saved steps do not map linearly to latency under queueing. Report both whole-stream and post-stop results. Bursts every 240 retain 84–93% of the simulated gain at roughly equal total updates, making periodic refresh an important competitor.

### E2 needs narrower attribution

`fleetx.py` lines 31–38 holds out six arriving tenants per fold. With the two folds combined, other-tenant feedback raises the tenant geometric mean of τ by **0.61 / 1.06 / 0.66% versus freezing**. Further training on old history hurts by 0.80 / 0.58 / 1.19%. This explains part of the larger 1.42 / 1.65 / 1.87% comparison. Admitting the entire held-out group improves τ by 7.61 / 10.24 / 6.74%. Call it the effect of including the held-out group. For a true self-feedback comparison, hold out one recipient at a time and replace its training slots with matched donor examples while keeping all other rows and update times paired. This is optional if the claim is narrowed.

### Other boundaries

* E13 shows that domain grouping beats adapter grouping slightly in the crossed condition. The fixed, coupled and crossed streams all mix domains. They cannot establish the separate effects of prompt versus target diversity in a full two-by-two. No need to extend this unless the stronger causal claim stays.
* E9 isolates the overhead of applying zero-output LoRAs. The 4–5% is a kernel cost. To claim superiority over trained specialists in deployment, use trained nonzero batched adapters with capture and updates, or retain the narrower wording.
* The main one-GPU WildChat table and the W_pre comparison answer different questions. Show both. [Archived settings and results](/home/dev_patel/lora_research/fleetspec-transfer/autoresearch/plan-261217-0808/README.md) include two cadences for both drafters. At full load frozen DFlash at 4.56 s also beats live EAGLE-3 at 5.39 s. Keep the 22.4% EAGLE-3 improvement tied to its own warm baseline. The DFlash 2.3% p50 difference coexists with about 1.5% **longer** median inter-token time.

## Next experiments, in priority order

1. **Fix the workload first in cached replay.** Draw the arrival and tenant schedule before sampling prompts. Preserve incumbents throughout. Shorten the replay to fit the most constrained pool or expand the disjoint prompt supply. Assert zero unplanned removals. Hold the evaluation requests fixed across policies. Rotate which adapters are represented in a fixed-size history, replacing held-out history with matched examples from the same domains. Keep distinct controls for same target with new tasks and a replacement target with matched tasks. Include a stationary return to the original mixture. Report actual absent-version traffic by tokens and requests in each time block. Use attainable coverage levels and record any history-budget imbalance.
2. **Use a strong live-server control.** The existing exports are `probe/ld/prewarm_eagle_vocab` and `probe/ld/prewarm_dflash` under the node's specdecode archive. Verify hashes before reuse. Reuse A as development only. Evaluate a new later time window with independent arrivals. Pair policies on the same timestamped prompts and preset depth, target, KV allocation and decoding settings. Compare frozen after history, adapt then permanently freeze, a periodic update, and live. For the matched-budget timing comparison use the same number of batches spread early or uniformly and charge real GPU time. Separately run the best policy with its natural budget. At minimum test one lighter load and one near saturation. Keep the best plain serving option, including frozen DFlash, in the deployment table.
3. **Separate the EAGLE-3 vocabulary effect.** At the same warm checkpoint compare fixed, row replacement only with frozen predictor, weights only with fixed vocabulary, and both. If short on compute, prioritize fixed vs weights-only vs both on one held-out window. The existing full-drafter vocabulary ablation starts elsewhere. For DFlash use the 160-piece cadence alongside frozen before trying more frequent updates.
4. **Check whether any claim survives hardware cost.** Predeclare latency at matched offered load, tail and error guardrails, and saturated output tokens per allocated GPU-second. Report input/output lengths, TTFT, inter-token latency, completed requests, per-adapter accepted/proposed counts, update GPU time and install times. Include drain, and charge historical training symmetrically. Rotate run order and hardware. Use independent windows/runs for inference. Paired request intervals conditional on one learned trajectory understate deployment uncertainty. The two A samples share 52,501 prompts.

If refresh matches live on a warm stable fleet, report the cheaper policy. If live wins only with churn, show the observed range of traffic coverage, task changes and loads where it pays. Avoid selecting a threshold on the confirmation windows.

## Reproduce from the memo directory

```bash
python review.py /mnt/work/dev_patel/lora_research/specdecode/probe
```

See [freeze comparisons](/home/dev_patel/lora_research/fleetspec-transfer/autoresearch/plan-261217-0808/freeze-review.tsv), [transfer](/home/dev_patel/lora_research/fleetspec-transfer/autoresearch/plan-261217-0808/transfer-review.tsv) and [WildChat coverage](/home/dev_patel/lora_research/fleetspec-transfer/autoresearch/plan-261217-0808/coverage-review.tsv). In the freeze table, stop zero denotes training once on history. Suffix categories always refer to **initial** history. A group can account for over 100% of net savings when another group regresses.
