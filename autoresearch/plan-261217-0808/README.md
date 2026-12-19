# FleetSpec after a strong warm start

Research memo · 17 December 2026 · FleetSpec at `27b0fb1` · Archived data and CPU checks only

**Lead with the value of fresh supervision across tenants.** Can serving one adapter today prevent a rejection on a different adapter tomorrow, before that second adapter supplies any training data? This is a reason to pool live traffic that a static shared model, an adapter ID, and a bank of isolated specialists each leave untested. The decisive control is to withhold the recipient's traffic from training and randomize which donors teach the drafter.

My first experiment would measure how long the benefit of an update lasts by freezing the same model at several points in time. My first architecture bet is a shared correction to DFlash's last projection that learns from the first rejected token without rerunning the drafter. The two studies are separable. A result that most tenants need only a warm start would make the second study more demanding and the paper more useful.

## A stronger baseline already exists on this node

I reaggregated archived vLLM 0.33.0 runs at depth 3 using the [paper's request filter and counters](../../fleetspec/code/figures.py). The pretraining stream W_pre contains 29,777 requests from 21 December 2023 through the start of 8 February 2024. Each architecture starts both evaluation arms from the same exported checkpoint. The frozen arm stops there. The live arm keeps learning with rank-32 LoRA on the serving GPU, including vocabulary updates for EAGLE-3. Both arms use one serving GPU during evaluation. Historical training used a separate trainer GPU and is a common sunk cost for this comparison.

![Effects of continued training on acceptance and latency](prior-traffic.png)

| WildChat A load | Drafter | Frozen after history, p50 | Continue, p50 | Change in p50 | Change in τ |
|---|---|---:|---:|---:|---:|
| 0.5× | EAGLE-3 | 2.63 s | 2.97 s | +13.2% | +3.4% |
| 0.8× | EAGLE-3 | 3.26 s | 3.53 s | +8.3% | +3.2% |
| 1.0× | EAGLE-3 | 6.94 s | 5.39 s | −22.4% | +2.3% |
| 1.0× | DFlash | 4.56 s | 4.46 s | −2.3% | +0.4% |

Here τ is output tokens per verification step. We use at most one update per 40 new pieces for EAGLE-3 and 160 for DFlash, following the paper. Percentage changes use ratios of mean run summaries. Full load has two samples. The lower loads each have one. [Run summaries and hashes](trace-results.tsv) include both cadences.

Three observations change what I would run.

1. **The best frozen option is a serious competitor.** Even at full load, frozen DFlash after history has lower median latency than continuing EAGLE-3. Report both the within-architecture comparison and the best deployable option. The paper's 70% and 33% reductions use a different starting checkpoint. Keep their baseline explicit. Neither those results nor this table isolates the value of updating throughout the run.
2. **Training less is already competitive.** At full load, EAGLE-3 every 160 pieces gives 5.66 s, versus 5.39 s every 40. It installs 84/83 versions versus 224/227. DFlash every 40 raises latency to 4.79 s. At 0.5× and 0.8× even the slower EAGLE-3 cadence loses to freezing. Report updates, actual GPU time and installs separately. Quiet periods let the trainer perform *more* updates just when queues have less room to improve.
3. **History largely covers this fleet.** Only 1,371 of 52,878 A requests (2.6%) use either of the two adapters absent from W_pre. Arrival during A is different from being unseen in history. The two samples share 52,501 normalized prompts. Treat them as repeats on one window. W_pre shares 203 and 204 normalized prompts with the two samples. See [overlap counts](overlap.tsv). Preserve natural recurrence in the deployment test and separately remove repeated templates before constructing a novelty test.

**Limits.** This is a retrospective comparison with no randomization of run order. Output lengths differ. The EAGLE-3 live arm changes both weights and vocabulary. Aggregate τ does not identify the beneficiary. Full-load logged request errors rise from 9/7 to 34/36 for EAGLE-3 and 4/5 to 31/32 for DFlash. They include connection errors and are separate from successful empty responses missing first-token times. Restricting latency to the same eligible request IDs in both arms changes each reported cut by under 0.1 percentage point. Count failed requests against goodput in confirmation. The 2.3% DFlash latency difference is descriptive. There is no basis here for a statistical claim about independent weeks.

### Existing evidence for prioritization

* [Shifting stream](../../fleetspec/data/shifting_work.csv), comparing live plus registration practice to practice alone. EAGLE-3 moves from 2.010 to 2.017 τ on new style adapters, but 2.657 to 3.149 on long math and 2.595 to 3.177 on code. DFlash moves from 2.153 to 2.160, 3.640 to 4.023 and 3.283 to 3.754 respectively. These stages also change length, thinking mode and data volume. They motivate isolating task changes on existing adapters.
* [Full-batch serving](../../fleetspec/data/plugin_throughput_final.csv) at 16 in flight. Sharing a GPU moves DFlash from 3,089 to 2,950 tokens/s despite higher τ. It needs about **4.7% more throughput than that live arm just to break even**. With a dedicated trainer and one server, 3,307 tokens/s costs two GPUs. At fleet scale [seven plus one](../../fleetspec/data/fleet_scaling.csv) already loses 4.92% and 8.84% to eight static servers for EAGLE-3 and DFlash. The faster, less frequent co-located trainer warrants inclusion too.
* [Trainer profile](../../fleetspec/data/lora_trainer.csv). Going from the whole DFlash drafter to rank 32 cuts 27.5 to 11.7 GiB but only 1.55 to 1.39 s/step. Rank 16 saves a further 0.03 s. These are profiled trainer steps, separate from the serving runs. Eliminating the repeated forward and backward passes is a larger opportunity than halving rank again.
* The local ProtoSpec log at `specdecode/probe/novel/results.tsv` under the node archive already tests feature routing. In DFlash shifting replay with reach weighting, routed rank-budget variants barely separate from shared LoRA once merged. Exclude all runs marked `INVALID_S0_LEAK`. The [paper](../../fleetspec/latex/fleetspec_main.tex) also tests FiLM, extra layer taps, loss weights, equal compute and learning rates. I would give new experts low priority.

## 1. Does learning have to continue?

**Separate exposure, timing and cost.** Begin every pair from an identical historical checkpoint and optimizer state. Evaluate all requests in chronological order. A completed label becomes available only after the corresponding verification. Keep a request entirely out of its own updates in the main replay, then measure within-request learning separately on long generations. Never shuffle time within a causal arm.

| Arm | Question answered |
|---|---|
| Public frozen, short-chat trained once, prior-window frozen | How much is solved before deployment? |
| Continue on historical examples only, matched steps and tokens | Would more optimization suffice? |
| Adapt on the first 10%, 25% or 50% of traffic, then freeze permanently | Can one initialization burst suffice? |
| Spend the same update budget early or uniformly, versus periodic refresh and a burst after a detected change | Does update timing matter? |
| Learn on the same delayed stream, with one or several windows of lag | How fresh must feedback be? |
| Live shared, per-domain, per-target and frozen banks of previously learned LoRAs | Does cross-tenant sharing beat reusable specialists? |
| Advance-trained on later task families | Noncausal reference only |

**Highest information per run.** Save snapshots along one learning trajectory. At each cutoff evaluate the frozen snapshot and its continuing descendant on exactly the same future block. Plot their difference in verification steps per 1,000 committed tokens against time since freeze, with stage boundaries marked for analysis only. A positive difference of `1000 × (1/τ_frozen − 1/τ_live)` counts steps saved when τ pools the same tokens. For an aggregate policy score include the common prefix as well. A frozen snapshot needs no further training. Evaluate with its vocabulary and mapping frozen too. A snapshot test alone gives the continuing arm more compute, hence the early versus distributed equal-budget comparison. Tune the burst length and learning rate on development traffic and lock them before testing.

Run three orders with the same marginal requests, output caps and adapter frequencies. Use a stationary shuffle, a single permanent shift, and recurring A→B→A→C with disjoint prompts in the returning A. Vary dwell time in units of the observed adaptation time. Include a no-oracle change detector and label a true-boundary burst as privileged. Fix the *offered* schedule ex ante. If an early arm exhausts unique data, charge resampling and report unique tokens. A fresh-versus-stale comparison inevitably changes available examples. Compare delayed publication of the very same update stream in a separate fixed-answer replay to isolate the cost of waiting.

**Vocabulary control.** DFlash is the clean first test. For EAGLE-3 cross frozen/updated learned parameters with fixed/changing vocabulary. Swaps must remap rows, so call that arm row replacement with a fixed predictor and no gradient steps. Freeze the predictor and head except for those rows, reset changed optimizer rows, log coverage, and use the same causal swap schedule across relevant arms. Include the predictor's cost. Do not infer a standalone vocabulary contribution by subtracting two nonlinear latency percentages.

## 2. Test whether an update helps someone else

The proposed 2 × 2 needs both factors independently crossed. A math adapter that only receives math prompts makes domain and target indistinguishable.

| Target weights | One prompt domain | Several prompt domains |
|---|---|---|
| Fixed | Negative control for specialization | Prompt shift alone |
| Several adapters | Target shift alone, identical prompt assignment across adapters | Independent routing, then a separate realistic correlated mixture |

Use one fixed *adapted* target at a time and rotate which one, with the base as a separate control. Keep the tenant count constant using aliases, and collapse redundant per-domain or per-target arms when their partitions are identical. Randomly permute domain-to-target assignments in balanced blocks. Give every active target every domain. Partition by prompt/template **before** copying prompts across adapters. Fix thinking mode, draft depth and output cap. Report both uncensored service results and a length-matched diagnostic. Equalize unique prompt counts, label tokens and optimizer budgets wherever possible. Report separate equal-compute and equal-data comparisons when those cannot coincide.

**Cheap first control.** The cached five style adapters share 255 unique train and 127 test prompt prefixes, disjoint across those splits. All 127 are also present in base test. The two responses per training prompt are correlated. This supports the target-only diagnostic. It does not supply a full factorial. For the mixed cells collect missing target/domain pairs on independent chat, math and code prompts. Identical input text still allows generated prefixes to diverge. Replay common prefixes under each teacher for a mechanism check, then use free generation for utility.

**Decisive intervention.** Pick an unseen recipient B. Keep all B feedback out of training, vocabulary selection and checkpoint selection. Copy a single trained state into arms learning from A on B's domain, A on another domain, history only, or no updates. Rotate A and B. Use different prompt families for donors and recipients. Score the first 1, 8, 32 and 128 recipient requests before admitting B labels. Repeat with B-only and pooled data for the few-shot curve. In evaluation, freeze all arms while measuring the same recipient block. A separate shadow-copy replay can probe simultaneous transfers without consuming labels.

Measure the donor-by-recipient matrix of steps saved vs no update, then subtract the matched history-only gain. Test the interaction between prompt and target diversity on the shared-minus-specialist gap. Compare same-domain cross-target transfer against same-target cross-domain transfer. If only the diagonal improves, prefer specialists. If rare recipients benefit before training on themselves, that is evidence for pooling beyond cheaper batching. Restrict cross-tenant use to consented or public data.

**Disentangle mechanisms.** Hold the budget fixed and vary shared rank to test capacity. Compare mixed and tenant-pure microbatches with the same examples per optimizer step, then separately vary the optimizer batch size. Gradients accumulated over identical examples before a single update should agree up to numerical noise. Vary examples per specialist and include total-bank parameter and per-active-request parameter matches. Give specialists their own learning-rate search and a separate equal-updates-per-specialist diagnostic charged at its actual cost. Distinguish oracle domain labels from a deployed classifier and time its routing. Use a persistent batched LoRA bank with a common frozen trunk. Swapping full checkpoints is a different systems comparison.

## 3. Architecture bet — learn directly from the first rejection

**Hypothesis.** In a fleet with a shared vocabulary head, some errors recur across targets in similar hidden contexts. The first rejected draft position is a real decision boundary and the verifier has already supplied the correct alternative. For greedy DFlash, use that pair to edit a small set of columns in the last MLP. This is a proposed experiment. Its acceptance, runtime and novelty relative to all literature remain unverified.

At a reached mistake let d be the draft choice, y the greedy verifier choice, a the input to the final MLP down projection, and h the residual just before the final RMSNorm. Let E be the frozen output matrix and g the RMSNorm scale. Select r input coordinates with a fixed matrix P chosen on history, initially random or balanced by historical activation energy. Let z = Pa and u = g ⊙ (E_y − E_d). Use a shared trainable B, initially zero.

```
W_down = W_history + B P
h      = h_history + B z
m      = uᵀ h
η      = min(C, max(0, δ − m) / (||u||² ||z||² + ε))
B      ← B + η u zᵀ
```

The positive RMS denominator preserves the sign of the pairwise logit difference. δ is a margin in pre-normalization units. In a first version scale it with the recorded RMS to target a fixed **old-scale** logit margin. A capped passive-aggressive step is the simplest test. Use feedback only through the first rejection, skip truncated blocks, and log the active version. Wrong-prefix suffix labels are invalid. The formula assumes an unbiased shared linear head, unconstrained greedy choice and no logit transformation that changes rankings. It does not apply directly to random sampling, customized heads or token masking.

**Why sharing could work.** For a different fixed example j with its own token contrast v and selected activations w, a single edit changes its pre-normalization pairwise margin by exactly

```
Δm_j = η (vᵀ u) (wᵀ z).
```

The update can help when both the context and the desired token change agree. Tenant identity alone predicts neither. This identity relies on freezing everything upstream of the edited columns. It says nothing by itself about the winning token among all competitors, the new normalized margin, a changed draft path, or speed. Test its predictive value on *future* recipient mistakes, comparing against adapter ID, domain, feature similarity alone and token frequency. Score the complete vocabulary and recompute the accepted prefix. Include matched accepted examples to detect harm. Only past labels may control updates.

**Serving design.** At r = 256 and hidden size 4,096, B has 1,048,576 elements, 2 MiB in BF16. A tentative key has 512 bytes before metadata. Buffer keys for all proposed positions on device until verification. Record the actual token pair and old gap, or gather just two head rows and compute the gap while the residual is available. Count that overhead and the temporary storage. A single rejection can update the columns using only the retained key, margin and two frozen rows. Batch rejections from one version and install between verification steps. For long queues reject or recompute stale updates. Use FP32 accumulation, cast shadow columns from a fixed baseline, and measure rounding loss. Coordinate selection supports sparse writes into the existing dense projection with no extra routing on forward passes. Test contiguous columns and a no-op capture path. A dense random P is a separate control requiring a full merge.

The modified last-layer MLP follows DFlash's cached attention projections, so earlier target-context K/V should be unchanged. Verify this on mixed-version in-flight requests. [Current capture](../../src/livedraft/capture.py) collects target features. It lacks these internal draft activations and rejection alignment. [Weight publication](../../src/livedraft/weights.py) and [installation](../../src/livedraft/install.py) currently move checkpoint tensors. A fast path needs a draft-side hook, step/request/version alignment and sparse installation. Count the cost of all three. Do not assume an existing LoRA merge provides this behavior. EAGLE-3 feeds predictions back through later steps, so repeat the reasoning there before porting.

**Ways to kill the idea cheaply**

1. Fit only the final projection on history with full CE and compare against matched all-linear training. This is a capacity diagnostic, never an upper bound. If even full-rank training shows little useful recovery, deprioritize the fast edit.
2. Compare the edit against no learning, a token-pair count bias, last-projection CE, ordinary low-rank updates, shuffled keys and per-tenant edits. Keep data, delay and tuning budgets matched. Test r = 64, 256, 1,024. A global token-frequency shift should not require a feature-dependent method.
3. Look for new mistakes as well as repaired ones, on the same fixed prefixes and in a fresh greedy rollout. If edits hurt rare tenants, test a limited buffer of accepted decisions to veto harmful batches. If benefit disappears after removing exact repeats or shuffling keys makes no difference, drop the contextual-transfer claim.
4. If the cached replay succeeds but collection or installation consumes the gain, retain the mechanism result and abandon the throughput claim. A cheaper fallback is infrequent pooled Q/O updates on a recent-history checkpoint.

## 4. A bounded first day, if execution is later authorized

Time boxes are wall-clock estimates. They assume the existing Qwen3 cache remains available and spare GPUs can be allocated independently. No allocation is assumed now. A separate `autoresearch/icml` worktree already covers adapter inheritance. Leave its jobs, checkpoints and shared cache alone. Reuse any compatible evidence after auditing manifests. With constrained capacity, preserve the freeze test and the held-out comparison first.

| Hours | Priority | Decision at the end |
|---|---|---|
| 0–2 | Freeze inputs, hash manifests, confirm disjoint windows and test replay alignment. Time one short smoke run per contender. | Estimate actual GPU-hours. Reject future-token leakage, drifting labels or mismatched starts before ranking. |
| 2–6 | Snapshot freeze curves, history-only control, early vs distributed updates on cached stationary and shifting streams. In parallel if capacity allows, measure cross-target transfer on identical prompts. | Identify the first shift where a cheap policy fails. If none, quantify how few updates retain performance. |
| 6–10 | Final projection capacity test and sparse edits in replay. Compare against matched low-rank baselines. Begin vocabulary controls. | Stop the architecture path if it fails the gates below. Keep the scientific experiment. |
| 10–15 | Replicate the strongest simple policy and one challenger with two more seeds, reversed donors and a held-out shift. Profile capture and publication in isolation if feasible. | Lock hyperparameters, scoring windows and implementation before confirmation. |
| 15–23 | Reserve for real serving. Compare history-frozen, best simple policy and live or surviving challenger. Block by load and GPU. Prefer repeated short runs plus a full independent window. | A 2.4 h replay costs at least 2.4 GPU-hours per one-GPU arm. Three serial arms need at least 7.2 h plus setup and drain. If only one GPU is free, prioritize a paired full replay and short controls. |
| 23–24 | Check counter reconciliation, exclusions, tails and paired uncertainty. Preserve all failures and raw measurements locally. | Separate supported claims from unresolved questions. No automatic paper edits. |

The entire factorial, an engine integration and a new model family may require additional days. A cached approximation never earns a real-serving label.

### Decision rules for the loop

These are proposed thresholds for planning, chosen before any new experiments. Calibrate against repeated unchanged runs on development traffic and lock before confirmation.

* **Search** over up to 12 candidate configurations with a strict time cap. Start with four schedules including the strongest freeze and periodic controls, then the last-projection diagnostic, three edit widths, two update caps and two negative controls. Count replicates and mandatory reference baselines separately in the timing ledger. Keep a candidate only if it improves a Pareto frontier of steps saved and measured training cost without reducing the worst sufficiently sampled tenant's τ by more than 2% versus the same historical baseline. Predefine eligibility on development data, report all tenants, and pool sparse ones separately.
* **Decision on necessity.** If an early or periodic policy is within a proposed 1% relative equivalence margin on steps per token and delivers equivalent or better serving utility at lower cost, prefer it. Require a paired interval inside the margin for equivalence. Distinguish inconclusive from equivalent. If freshness matters only after new tasks, narrow the claim to those shifts.
* **Architecture screen.** Where live all-linear LoRA has a clear positive effect over history, aim to recover ≥80% of those saved verification steps at ≤25% of the measured incremental training GPU time. For tiny denominators use absolute steps and direct serving performance. Advance a cheaper method only if measured overhead leaves plausible net benefit. A 2 MiB patch does not demonstrate this.
* **Confirmation.** Compare to the best eligible simpler policy selected on development data. Aim for ≥3% higher useful tokens per allocated GPU-second in closed loop, or ≥5% lower p50 latency at fixed arrivals in open loop, with the primary endpoint chosen in advance per workload. Require a paired 95% interval favoring improvement, no material regression in p99 TTFT, worst-tenant service or failure rate, and exact greedy correctness on deterministic canaries. Specify tolerances and desired precision from controls before unblinding. If power is insufficient, report the estimate without a win.
* **Uncertainty.** Rotate run order and device assignment. Block by independent time window, workload and training seed. Use paired resampling of prompt families for frozen offline evaluations and whole independent runs/windows for serving. A moving-block analysis within a window is sensitivity only. Two samples of A cannot stand in for two weeks. Include a second unseen temporal window and a disjoint adapter fold. Keep locked data out of tuning.

### Hardware and correctness ledger

For fixed work time from the first request through the last response. Count total committed output tokens divided by the sum of allocated GPU-seconds across all devices, charging a dedicated trainer even when idle. A co-located trainer consumes no extra device and its contention is already in elapsed time. Record GPU kernel time separately. For historical setup cost H and N reuses, show both steady-state and lifecycle cost `(H/N + evaluation GPU-seconds) / useful tokens`. Include work to generate practice answers, install weights, manage cache and run any router. A trainer serving n identical replicas needs a per-server throughput gain above 1/n to beat another server at saturation. Test fleet scaling directly.

For open-loop runs keep the identical timestamp schedule. Report completion and error rates, median and p99 end-to-end latency, p99 time to first token, inter-token time, queue length, accepted prefix by position, recovery time, worst tenant, peak memory, KV capacity, CPU time, and bytes and stalls per install. If the deployment has a latency objective, count tokens only from requests meeting it and charge failed requests. Otherwise plot goodput versus a prespecified threshold grid. Vary load independently from drift. Use no-update capture and same-weight publication controls. Avoid choosing a single favorable load point after the fact.

Check prompt and answer hashes, version IDs, timestamps, optimizer states and feedback eligibility. Verify that perturbing an unobserved suffix cannot change any earlier proposal or update. Include a deliberately shifted-label fixture that must fail. Compare greedy output with target-only under deterministic shapes and log any live divergence separately from numerical nondeterminism in unchanged runs. Disallow future features even at the first anchor. Test temperature sampling separately with the proposal probabilities from the exact version used. Roll back by disabling updates and restoring the initial drafter. Never mutate target weights or the installed engine.

### LoRA ablation requested by the reviewer

Keep DFlash depth, vocabulary, batch construction, update schedule, activation checkpointing, optimizer family and loss fixed. The [plugin loss](../../src/livedraft/drafters/dflash.py) uses prefix reach probabilities. The paper also documents exponential weights for simulation. Log which implementation is used. The [current low-rank wrapper](../../src/livedraft/drafters/low_rank.py) includes the feature projection and halves rank inside the MLP. The EAGLE-3 head remains fully trainable. Match rank first and then approximate total trainable count separately. Tune each arm on the same disjoint grid.

| DFlash arm | What it tests |
|---|---|
| Whole drafter | Reference capacity and cost |
| All linear, rank 32 with MLP rank 16 | Current plugin |
| Q and O only | Read from frozen cache; keeps cached context keys and values valid |
| Q and O plus gate, up and down | Added nonlinear capacity with fixed context K/V |
| Final down projection only, CE | Does this location have enough capacity? |
| Final down projection, sparse online edit | Does a different update rule remove enough work? |

For every row collect τ, prefix acceptance, steps to 90% recovery, peak GiB, GPU-ms and wall-ms per update, total GPU-seconds, installed bytes, tokens/s/GPU and tail latency. Also match effective GPU time, allowing cheaper arms more updates. Describe any approximation to another system as such.

## 5. Novelty and model choices

[Online Speculative Decoding](https://arxiv.org/abs/2310.07177) and [Aurora](https://aurora-spec-ai.github.io/) establish online training and live deployment. [EvoSpec](https://arxiv.org/abs/2605.27390) studies changing draft vocabulary and parameters. [When to Speculate, When to Learn](https://arxiv.org/abs/2612.00081) explicitly tackles workload-dependent training cost and stopping. A generic training gate is weak novelty here.

The [passive-aggressive update](https://www.jmlr.org/papers/v7/crammer06a.html) is established. The research question is whether the shared head and the geometry of the *actual rejected pair* enable predictable, cheap transfer across adapted targets. The most convincing figure would predict which donor updates help an unseen recipient, validate those predictions experimentally, then show the cost on a real server. Do a deeper priority check before claiming novelty. Adapter inheritance from target weights, being explored separately, would be a useful zero-traffic control. Compare it alone and after exactly the same feedback budget, with correct and permuted adapters.

For a second family, [GPT-OSS-20B has a DFlash checkpoint](https://huggingface.co/z-lab/gpt-oss-20b-DFlash). Its [configuration](https://huggingface.co/z-lab/gpt-oss-20b-DFlash/blob/main/config.json) sets attention bias, while FleetSpec's DFlash attention constructs bias-free projections. Verify weight names, masking, normalization, adapter availability and model parity before budgeting a run. [Qwen3-4B](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) is a smaller within-family replication. Prioritize an independent family if feasible. I did not verify a compatible drafter and target-adapter set for [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/).

## Reproducing this memo

From this directory, run the following CPU checks on the node. They read archived logs and cache metadata only. No training or queue commands are included.

```bash
python audit.py /mnt/work/dev_patel/lora_research
python check_design.py /dev/shm/dev_patel_pool/feats5
python plot.py
```

The audit checks six runs against [the public CSV](../../fleetspec/data/trace_runs.csv), verifies the reported launch settings for 18 prior-history runs at commit `eb067a7057`, and exports only aggregate data. It checks checkpoint paths and export logs, not original checkpoint content hashes. The design check uses synthetic FP64 arrays for algebra and reads prompt token IDs only for the split audit. No model is loaded. The raw archive is node-local. The included TSV files and plotting script suffice to redraw the figure without it.
