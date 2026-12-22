# Results log (branch autoresearch/icml)

DFlash on Qwen3-8B, cached greedy answers, depth 7, simulated tau, unless stated. Percentages are changes in tau. All from 2026-12-17.
Folds: h0 trains on 8 public adapters and tests on the other 8 (unseen) plus 5 style adapters; h1 swaps the halves.

## E1. Adapter inheritance: rejected
Running the request's own target LoRA inside the shared drafter through a shared learned map. One seed, both folds.
Own weights vs pooled drafter on unseen public adapters: -0.05 / -0.04 % (scalar), -0.04 / -0.06 % (bridge). Wrong and no weights give the same.
With the drafter frozen it raises only adapters it trained on (2.67 to 2.85), so it memorises and does not transfer.
Headroom it left untouched: a drafter trained on those adapters is +13.9 / +20.2 % better.

## E2. Cross-tenant transfer: real, small (2 of 3 seeds in)
Changing fleet; 12 arriving tenants never enter training. Change vs trained once, 95% paired bootstrap over requests:
| | seed 0 | seed 1 |
|---|---|---|
| extra steps on history only | -0.80 | -0.58 |
| live on other tenants | +0.61 | +1.06 |
| transfer = others vs history only | +1.42 [1.23, 1.64] | +1.65 [1.31, 2.25] |
| own traffic = live on all vs others | +7.61 [6.89, 8.40] | +10.24 [9.21, 11.46] |
(The geometric mean over tenants weights small tenants equally, so it exceeds the pooled live gain of about 5 %.)

## E3. Earlier requests as extra context (tenant memory): works, weaker than recall
Four earlier answers (nearest by prompt state) in front of the request, drafter trained to use them: unseen public +2.7 (h0) / +3.2 % (h1) vs pooled;
another tenant's answers give none of it. Untrained it hurts.

## E4. Recall
Per-tenant store of served tokens keyed by the target's layer-33 state; same next token required.
- Blank-mask initialisation from the recalled draft, drafter retrained: about +0.2 / +0.4 %. Failed. Concurrent: CoPyro (2611.27217) makes this work at 1-5 %
  with within-request n-grams and 100K-710K samples.
- Learned pointer on the output of a frozen drafter, fitted only on other tenants, one seed (h0 / h1, vs the same drafter):
| key, store | unseen public | style | adapters it trained on |
|---|---|---|---|
| hidden, 4 prompts | +2.4 / +3.1 | +0.6 / +1.1 | 0.0 / +0.3 |
| hidden, 64 prompts | +4.8 / +7.2 | +1.8 / +2.8 | +0.7 / +1.5 |
| hidden, all | +6.4 / +9.1 | +2.6 / +3.7 | +1.1 / +2.6 |
| suffix, all | +3.7 / +6.3 | +1.5 / +2.4 | +0.8 / +1.7 |
| another tenant's store | 0.0 / -0.1 | 0.0 | 0.0 |
The gain is uneven: Remora +56 %, TMF +22 %, Threads +19 % lead; several adapters gain 1-2 %.
"Adapters it trained on" is the pointer's own fitting set, so read that column as an upper estimate.

## Prior work to cite for recall
REST, DReSD (2502.15572: last hidden state key, static store, no drafter), RASD (2503.03434: retrieval tree fused with a draft tree, not learned),
CoPyro (2611.27217), Graft (2605.20104: shared token adjacency matrix updated online). Not found: a per-tenant memory that grows while serving, on a
frozen neural drafter, compared with online drafter training. This is a search result, not proof of priority.

## E5. Recall in the changing fleet (3 seeds; 3,600 requests; stores and pointer learned from the stream)
Request-weighted tau, all requests (drafter alone | + hidden-key recall | + suffix recall), unguarded refits:
| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| trained once | 2.729 / 2.822 / 2.798 | 2.915 / 3.058 / 3.036 | 2.926 / 3.026 / 2.818 (bug, below) |
| live training | 2.798 / 2.861 / 2.844 | 3.041 / 3.121 / 3.102 | 2.999 / 3.062 / 3.047 |
Trained once + hidden recall is level with or just above live training on each seed (+0.9 / +0.6 / +0.9 %); live + recall is the best (+2.1 to +2.6 % over live).
64-dimensional PCA keys (map from history only) keep about 91 % of the gain; 256 dimensions keep it all.

**Bug found and fixed.** The suffix arm lost 3.7 % on seed 2 because one refit (request 3,200) diverged to loss -416,887 and served 200 requests at tau 1.66.
Pointer.logp capped the bonus in the normaliser but not in the numerator, so bonuses above 30 were rewarded without bound. Reproduced exactly twice; the cap now
sits in bonus(), test_pointer.py fails on the old code and passes on the new, and the failing data refits to 2.436 -> 2.593. Runs tagged _g used the old pointer
with a held-out guard (no refit diverged in them); no other run shows a loss out of range. Runs from here on use the fix.

### Variants of the hidden-key pointer (change over the drafter alone, all requests, seeds 0 / 1 / 2)
| drafter | keys, store, pointer | |
|---|---|---|
| once | 4096 d, all rows, refit every 200 | +3.3 / +4.9 / +3.4 |
| once | 256 d | +3.3 / +4.9 / +3.3 |
| once | 64 d | +3.0 / +4.5 / +3.0 |
| once | one store shared by all tenants | +3.4 / +5.0 / +3.4 |
| once | 4096 d, latest 16k rows per tenant | +2.2 / +3.9 / +2.4 |
| once | 64 d, 64k rows, pointer frozen after request 400 | +2.6 / +3.3 / +2.4 |
| once | 64 d, 16k rows, pointer frozen | +1.8 / +1.6 / +1.6 |
| live | 64 d, 64k rows, pointer frozen | +1.8 / +1.8 / +1.6 |
A shared store is no better than private ones: recall gives no cross-tenant transfer, and isolation is free. The cheap configuration (160 bytes a row, frozen
pointer) gives up about a third of the gain of the best one, and once + cheap recall no longer clearly beats live training
(2.800 / 3.011 / 2.998 vs 2.799 / 3.041 / 3.001).

## E6. Can the final projection alone learn enough? (gate for the rejected-token update; fold h0, one seed; h1 running)
Same data, steps and loss; change vs the untrained public drafter. One learning rate per arm except `down`, so small differences between arms mean little.
| trainable | params | step | adapters trained on | unseen public |
|---|---|---|---|---|
| final MLP projection, 256 coordinates | 1.0 M | 0.24 s | +2.8 | -0.2 |
| final MLP projection, 1024 coordinates | 4.2 M | 0.24 s | +7.2 | -0.4 |
| final MLP projection, dense (best LR) | 50 M | 0.24 s | +13.9 | -1.1 |
| last MLP | 151 M | 0.25 s | +15.4 | 0.0 |
| last layer | 193 M | 0.27 s | +15.6 | +0.3 |
| Q+V LoRA, r 32, every layer | 2.1 M | 0.32 s | +21.1 | +5.2 |
| Q+O LoRA | 2.6 M | 0.32 s | +22.5 | +5.2 |
| all linear maps, LoRA | 12.9 M | 0.38 s | +26.4 | +5.3 |
Reading: with the memo's own parameterisation (1024 coordinates) the final projection gets about a quarter of the gain on trained adapters, dense about half,
and none of it carries to unseen adapters. Training only the last layer does not either; 2 M parameters spread over all layers do.

## E7. Recall in vLLM
src/livedraft/recall.py: per-adapter ring on the GPU, lookup before each draft, pointer inside the captured draft graph. 0.4 GiB for 32 adapters x 64k rows.
test_recall_server.py: 746 of 746 lookups and drafts equal the simulation's. First smoke run failed (token tensor shape), switched itself off and kept serving;
fixed. Plain vs recall on trace A at k = 7 and 3, normal load and 4x, running. The pointer was fitted on the simulated stream, whose adapters overlap trace A's.

## E2, third seed
Transfer +1.87 % [1.61, 2.17]; own traffic +6.74 %; history only -1.19 %; live on others +0.66 %. All three seeds agree. Donor matrix (2 seeds): one donor raises another
adapter by 3.2 % on average (99 % of pairs positive) and itself by 21.9 %, so transfer is mostly generic rather than between related adapters.

## E6, second fold: the gate fails
Change vs the untrained drafter, h0 / h1, one seed. 1024 coordinates of the final projection: trained adapters +7.2 / +4.7, unseen -0.4 / +0.2. Dense final projection: +13.9 / +9.7, unseen
-1.1 / -0.3. Whole drafter: +26.5 / +20.2, unseen +5.2 / +5.3. All-linear LoRA r32 (1.2 % of the parameters): +26.4 / +18.7, unseen +5.3 / +5.3. The rejected-token update is not pursued.
This tests cross-entropy training of that projection, not the memo's rule itself; the rule edits the same weights, so this is taken as an estimate of its reach.

## E7, recall in vLLM: slower than plain
Trace A, trained-once DFlash, one run each, 4x load (server saturated, 15,051 requests):
| k | tau plain / recall | output tok/s plain / recall |
|---|---|---|
| 7 | 3.165 / 3.225 (+1.9 %) | 5,538 / 5,244 (-5.3 %) |
| 3 | 2.541 / 2.582 (+1.6 %) | 6,296 / 5,945 (-5.6 %) |
Normal load, k 7: tau +2.6 %, mean ms/token 10.5 -> 12.1. Normal load, k 3 is void: two recall jobs, one with the faulty build, shared an output file.
bench_recall.py: 2.2 ms a step at k 7 and 1.7 ms at k 3 (64 requests), mostly the scan of 64k rows per request and the full-vocabulary normaliser. A hash table on the next
token keeps +2.4 / +2.8 / +2.0 % (64 ways) in simulation. Even free lookup is worth at most about 2 % here, so recall is not a headline method. Parked.

## E8. One live LoRA for all adapters, one per adapter, or both (3 seeds)
Changing fleet (3,600 requests, 18 tenants, 3 version changes). Same starting drafter, rows and passes; rank-32 LoRA on every linear map. Change in request-weighted tau vs trained once, mean of seeds:
| LR | shared | per adapter | both |
|---|---|---|---|
| 3e-4 | +2.34 | +2.95 | +3.33 |
| 1e-3 | +3.08 | +3.00 | +3.35 |
| 3e-3 | +1.05 | -0.93 | -2.32 |
At 1e-3 (best for every arm), seeds 0 / 1 / 2 with 95 % paired bootstrap:
- per adapter vs shared: -0.11 [-0.24, 0.02], -0.12 [-0.28, 0.03], 0.00 [-0.15, 0.14]: a tie. First 25 requests of an arriving tenant: -0.53, -0.70, +0.05.
- both vs shared: +0.19 [0.07, 0.31], +0.26 [0.10, 0.43], +0.33 [0.20, 0.47].
At 3e-4 per adapter beats shared on every seed (+0.27, +1.00, +0.48), so a comparison at one untuned rate can come out either way.
Reading: in draft quality sharing does not beat a per-adapter LoRA trained live on the same compute; it equals it with 1 LoRA instead of 18-21. Combining them adds 0.2-0.3 %.
This is simulation: the cost of batching per-adapter drafter LoRAs in vLLM has not been measured. The learning rates were compared on the scored streams themselves.
The smoke job lfsmoke_both failed only while printing (80 requests hold no arrivals).

### E8, seeds 3 and 4, and rank 8
LR 1e-3, tau on all requests, shared / per adapter / both: seed 3 2.952 / 2.951 / 2.964, seed 4 2.825 / 2.827 / 2.838 (trained once 2.826, 2.762). The tie holds over five seeds.
Rank 8 (seeds 0 / 1 / 2): shared 2.787 / 3.023 / 2.982, per adapter 2.793 / 3.042 / 2.990, both 2.804 / 3.053 / 2.998. Per-adapter LoRAs lose nothing against rank 32
(2.794 / 3.044 / 2.990); the shared LoRA loses 0.3 to 0.8 %.

## E9. What a batched LoRA per adapter on the drafter costs in vLLM: 4 to 5 % of throughput
src/livedraft/draft_lora.py: vLLM's multi-LoRA kernels on every linear map of DFlash and on its fused context projection, inside the compiled model and the captured graphs.
B = 0, so drafts equal the plain drafter's and the speed difference is the cost. test_draft_lora.py: equal to a row-by-row reference at ranks 8 and 32.
Control that the LoRAs are applied (random B, size n; tau of Remora / Threads / base model, one process): 0: 2.313 / 1.749 / 2.307; 0.05: 2.263 / 1.765 / 2.307;
0.2: 2.137 / 1.683 / 2.307; 0.5: 1.546 / 1.384 / 2.307; 1: 1.001 / 1.000 / 2.307. On the trace server n = 1 gives tau 1.02 (plain 3.10). A first control at n = 0.05 was too weak to
show anything and was misread for a while as the LoRAs not being applied.

Trace A, 300 s of schedule at 4x load (server saturated), 7,625 requests, 32 adapters loaded, three runs per cell in mixed order, commit 66134d9ea4. Mean (SD) over the runs:
| k | drafter | tau | output tok/s | change | mean ms/token |
|---|---|---|---|---|---|
| 7 | one shared, no LoRA | 3.125 (0.018) | 5,542 (50) | | 14.35 |
| 7 | + LoRA per adapter, rank 8 | 3.145 (0.009) | 5,295 (44) | -4.5 % | 15.15 |
| 7 | + LoRA per adapter, rank 32 | 3.121 (0.019) | 5,281 (28) | -4.7 % | 15.05 |
| 3 | one shared, no LoRA | 2.528 (0.004) | 6,267 (36) | | 11.55 |
| 3 | + LoRA per adapter, rank 8 | 2.531 (0.004) | 5,993 (52) | -4.4 % | 12.08 |
| 3 | + LoRA per adapter, rank 32 | 2.532 (0.011) | 6,027 (43) | -3.8 % | 12.03 |
Every LoRA run is slower than every shared run at the same k. Rank hardly matters, so the cost looks like the extra kernel calls and not the size of the LoRAs (not profiled).
Both arms run compiled, with captured graphs. With the tie in quality (E8) this makes sharing about 4 to 5 % faster than the strongest per-adapter design tried here.
Limits: one trace, a saturated server, DFlash only, vLLM's own kernels; LoRA on every linear map (fewer maps would cost less; their quality live is not measured).
No training ran during these runs.

### E9 at normal load
Trace A at its own pace, first 600 s, 3,494 requests, k 7, rank 8, three runs per arm (range in brackets), shared / per-adapter LoRAs:
mean ms/token 10.20 [10.14, 10.23] / 11.60 [11.55, 11.65] (+13.7 %); median latency 4.5 / 6.8 s (+49 %); p95 latency 22.6 / 28.8 s (+27 %); tau 3.10 / 3.10. Output tok/s is set by the arrivals (4,277 / 4,238).
Larger than the 4 to 5 % at saturation because slower steps keep more requests in flight (35 / 39 on average) and bursts hit the 64-request limit more often (requests waiting in 16-18 % / 29-37 % of log samples).
So this depends on the load and on max_num_seqs. One request in two of the six runs (one per arm) failed with a dropped connection.

## E10. E8's comparison on the paper's shifting stream: sharing leads by about 1 %
shiftlora.py runs the paper's own stream, starting drafter, scoring and loss; trained once reproduces its 3.061 (all five stages equal). DFlash, rank 32, tau over all requests, mean of seeds 0 to 2 (change vs trained once):
| LR | shared | per adapter, same rows | per adapter, paper's specialist recipe | both |
|---|---|---|---|---|
| 3e-4 | 3.280 (+7.2 %) | 3.256 (+6.4 %) | 3.202 (+4.6 %) | 3.293 (+7.6 %) |
| 1e-3 | 3.316 (+8.3 %) | 3.281 (+7.2 %) | 3.247 (+6.1 %) | 3.316 (+8.3 %) |
| 3e-3 | 3.274 (+7.0 %) | 3.169 (+3.5 %) | 3.253 (+6.3 %) | 3.140 (+2.6 %) |
Each arm at its best rate, against shared, seeds 0 / 1 / 2 (95 % paired bootstrap over requests):
- per adapter on the same rows: -1.09 [-1.24, -0.93], -1.08 [-1.23, -0.94], -1.01 [-1.18, -0.83].
- per adapter with the paper's recipe (3e-3): -1.87 [-2.07, -1.66], -1.86 [-2.06, -1.67], -1.93 [-2.10, -1.73].
- both: -0.01, -0.04, +0.02 (all intervals contain 0).
Shared beats the same-row per-adapter LoRAs at every rate and seed. At 1e-3 the gap is in long math (-1.2 %), long code (-1.9 %) and returning chat (-1.2 %), and absent in the first chat stage and the style adapters.
Reading: the paper's 2.6 to 2.7 % for DFlash is against full specialist drafters; against the best per-adapter LoRA here it is about 1 %, and on the changing fleet (E8) it is 0.
Limits: simulation, DFlash only; seeds change request order and replay but not the starting drafter, so they vary little; rates compared on the scored stream.
The result files were first written to probe/pool/out_shift (the reused code resets OUT) and then moved; nothing there was overwritten.

### E10, two other stage orders and rank 8 (LR 1e-3; per adapter = same rows)
- Two permuted stage orders (shiftlora.py STAGES=1,3,2,4,0 and 3,2,1,0,4; seed 0 only): per adapter vs shared -1.03 [-1.18, -0.88] and -0.92 [-1.07, -0.76]. Trained once is 3.061 in both, as it must be.
- Rank 8, seeds 0 / 1 / 2: per adapter vs shared -0.77 [-0.92, -0.61], -0.74 [-0.88, -0.60], -0.80 [-0.97, -0.62]. Against rank 32 shared loses 0.7 %, per adapter 0.4 %.
So sharing's lead of about 1 % on this stream does not come from the stage order or from rank 32.

## E11. Second target, Llama-3.1-8B-Instruct: one LoRA per adapter is slightly better than sharing
Public DFlash drafter with the same architecture as Qwen's; 21 public adapters with prompts from their own training sets (llama_ids.py, llama_prep.py).
orca-ORPO was dropped (it answers everything with "the the the", which would inflate tau) and replaced by a Portuguese text-to-SQL adapter.
Check of the port: tau of the untrained drafter on 128 held-out prompts per adapter, simulator / vLLM: magicoder 3.956 / 4.034, bitext 3.312 / 3.389, medo1 2.326 / 2.333, alpaca4 3.537 / 3.585,
textflow 4.349 / 4.374, metamath 3.704 / 3.718, gorani 1.625 / 1.631, svg 3.011 / 3.038: the simulator is 0.3 to 2.3 % lower everywhere. vLLM's answers are not token-identical to the cached ones (67-96 % share their first 64 tokens).
None of the 21 answer sets is degenerate. textflow (edit a text) copies: 55 % of its 8-grams are in the prompt.

E8's comparison on Llama (ana_llama.py; 3,600 requests, 18 tenants, rank 32). Change in tau vs trained once, seeds 0 / 1 / 2:
| LR | shared | per adapter | both |
|---|---|---|---|
| 3e-4 | +3.51 / +2.76 / +2.03 | +4.58 / +3.76 / +3.07 | +4.93 / +4.03 / +3.34 |
| 1e-3 | +4.59 / +3.76 / +2.85 | +5.27 / +3.98 / +3.42 | +5.51 / +4.10 / +3.48 |
| 3e-3 | +2.96 / +1.54 / +0.73 | +0.26 / -1.69 / -1.79 | -1.52 / -3.66 / -3.88 |
At 1e-3, best of the three for every arm and seed, with 95 % paired bootstrap:
- per adapter vs shared: +0.65 [0.50, 0.80], +0.22 [0.08, 0.35], +0.55 [0.42, 0.69]. Without textflow +0.64, +0.15, +0.57.
- both vs shared: +0.88, +0.33, +0.62 (no interval contains 0).
- first 25 requests of an arriving tenant, per adapter vs shared: +0.27, +0.13, -0.16 (all intervals contain 0); both vs shared +0.56, +0.50, +0.31 (the last contains 0).
Reading: live training helps on a second target (+2.9 to +4.6 % for one shared LoRA). Sharing is not better in draft quality: it loses 0.2 to 0.7 % here, ties on Qwen's changing fleet (E8) and wins 1 % on Qwen's shifting stream (E10).
The case for sharing is therefore cost (E9, measured on Qwen only), not quality.
Limits: simulation, DFlash, three rates compared on the scored stream, seeds share one pool of 21 adapters.

## E12. Adapt, then freeze: stopping early loses most of the gain while new adapters keep arriving
lorafleet.py STOP=n: the shared live LoRA (rank 32, LR 1e-3) stops training after 1,200 or 2,400 of the 3,600 requests of the changing fleet. DFlash, simulation; change in tau on the requests after the stop (ana_freeze.py, 95 % paired bootstrap), seeds 0 / 1 / 2:
| target | stop after | gain over trained once, frozen | gain over trained once, still live | live vs frozen |
|---|---|---|---|---|
| Qwen | 1,200 | +1.00 / +1.63 / +0.85 | +3.03 / +6.20 / +2.34 | +2.01 [1.76, 2.29] / +4.49 [4.08, 4.92] / +1.49 [1.27, 1.69] |
| Qwen | 2,400 | +2.91 / +7.15 / +1.98 | +3.55 / +8.94 / +2.90 | +0.63 [0.41, 0.85] / +1.67 [1.37, 1.99] / +0.90 [0.66, 1.17] |
| Llama | 1,200 | +1.88 / +0.26 / +1.28 | +4.99 / +4.37 / +3.30 | +3.06 [2.78, 3.35] / +4.10 [3.84, 4.37] / +1.99 [1.80, 2.20] |
| Llama | 2,400 | +1.26 / +4.53 / +4.38 | +3.85 / +6.10 / +5.07 | +2.56 [2.24, 2.88] / +1.50 [1.22, 1.77] / +0.66 [0.44, 0.89] |
Live vs frozen on adapters first seen after the stop: +1.2 to +5.4 % (Qwen), +1.6 to +6.4 % (Llama). On adapters already seen before it: +0.2 to +4.4 % (Qwen; one of six intervals contains 0), +0.4 to +1.5 % (Llama).
A drafter frozen after a third of the stream keeps 6 to 39 % of the live gain. Limits: new adapters arrive until request 2,760 and versions change, by design; a fleet that stops changing would need less. One freeze, no scheduled retraining tested.
Repeat noise: before the stop the runs are the same computation; GPU rounding makes single step counts differ after the first update, but pooled tau agrees within 0.05 %.

## E13. Prompts or adapters? Same prompts, three ways of answering them (Llama-3.1-8B, factorial.py, ana_factorial.py)
2,256 prompts from the own data of 6 adapters, none in the starting drafter's history, answered greedily (coupled) each domain by its own adapter, (crossed) by a random one of the 6, balanced within domain, (fixed) all by the base model.
One shared live LoRA against six LoRAs grouped by adapter, by prompt domain or at random, and 36 for adapter x domain. Same rows, order and passes in every arm. "Random" is the cost of splitting the data six ways without learning anything from the split.
Change in tau vs shared, each arm at the better of 3e-4 and 1e-3, seeds 0 / 1 / 2, 95 % paired bootstrap:
| stream | shared vs trained once | by adapter | by domain | adapter x domain | random |
|---|---|---|---|---|---|
| coupled | +5.1 % | -0.09 / -0.03 / +0.03 (all contain 0) | same as by adapter | same | -2.8 / -2.7 / -2.7 |
| crossed | +2.5 % | -0.72 / -0.72 / -0.48 | -0.27 / -0.33 / -0.34 | -0.93 / -0.89 / -0.80 | -1.6 / -1.5 / -1.5 |
| fixed | +2.3 % | one target: same as shared | -0.13 / -0.12 / -0.37 (first two contain 0) | same as by domain | -1.4 / -1.2 / -1.3 |
(Widths about +-0.2.) Crossed, by adapter vs by domain at the same rate: -0.47, -0.42, -0.38 at 1e-3 and -0.45, -0.40, -0.14 (contains 0) at 3e-4.
Reading: splitting costs 1.2 to 2.8 %, and what a group shares pays some or all of it back. Prompt domain pays back more than adapter identity, but no grouping beats one shared LoRA on any of the three streams at the better rate.
At 3e-4 grouping by adapter does win on coupled (+0.6 %), as in E8 and E11: an untuned rate again favours splitting.
Suggests, not shown: the sign changes between E8, E10 and E11 come from how much data each adapter has and how closely its prompts follow it.
Limits: one assignment of prompts to adapters and one starting drafter (seeds change order, replay and random groups); known domain labels; about 380 requests per group; tau of the three streams is not comparable because the answers differ; simulation, DFlash.
Also running: E12's middle option, the same training in bursts every 240, 600 or 1,200 requests, and one batch in 2 or 4.

### E12, the middle options: late bursts and less training (ana_burst.py; shared live LoRA, rank 32, LR 1e-3, changing fleet, seeds 0 / 1 / 2)
BURST=n runs exactly the batches of every-8-requests training, but together every n requests. EVERY=n trains on one batch in n. Gain in tau over trained once, whole stream; in brackets the share of the every-batch gain that is kept:
| training | Qwen | Llama |
|---|---|---|
| every 8 requests | +2.52 / +4.56 / +2.17 | +4.59 / +3.76 / +2.85 |
| burst every 240 | +2.11 / +4.25 / +1.87 (84-93 %) | +3.86 / +3.16 / +2.54 (84-89 %) |
| burst every 600 | +1.84 / +3.69 / +1.34 (62-81 %) | +2.24 / +2.15 / +2.14 (49-75 %) |
| burst every 1,200 | +1.31 / +3.00 / +1.03 (47-66 %) | +1.59 / +1.21 / +1.73 (32-61 %) |
| half the batches | +2.00 / +3.56 / +1.85 (78-85 %) | +3.50 / +2.79 / +2.05 (72-76 %) |
| a quarter | +1.24 / +2.22 / +1.29 (49-59 %) | +2.23 / +1.82 / +1.42 (48-50 %) |
Every variant is below every-batch training on every seed (all 30 intervals exclude 0): by 0.3 to 0.7 % for bursts every 240 and 0.3 to 1.0 % for half the batches.
Reading: freshness is worth something at equal compute, and the gain falls off gradually, so a short delay (240 requests) costs little. Simulation; requests, not seconds; serving interference of a burst is not modelled.

## E14. Speed-up of the shared drafter over plain decoding, per adapter (vLLM, Qwen3-8B, ana_plain.py)
Trace A at its own pace, first 600 s, 3,489 requests answered in all runs, DFlash trained once, k 7, three runs per arm. Mean ms per token 17.5 -> 10.2; median latency 35-39 s -> 4.5-4.6 s; p95 149-166 s -> 22-23 s.
Plain decoding cannot keep up with this trace (3,077 tokens/s, requests queue), so the latency gap is mostly queueing; ms per token is the fairer number.
All 11 adapters seen are faster with the drafter: 1.60x (style_chinese) to 2.90x (torchlight), median 1.87x. The plain runs were made about four hours after the drafter runs, not interleaved.

## Corrections after the review of 2026-12-17 (specdecode/probe/icml/FLEETSPEC_REVIEW_HANDOFF.md; numbers recomputed here and equal)
- **The changing fleet loses its incumbents.** Adapters leave when their prompts run out. Of the last 1,200 requests 0 / 39 / 0 (Qwen) and 44 / 107 / 59 (Llama) use an adapter version of the history; 68-73 % of all requests go to versions absent from it, and 81-97 % of the steps saved by live training are there. E8, E11 and E12 are therefore stress tests of high churn, not of an ordinary service.
- **E12** reports gains after the stop. Over the whole stream, training on past request 2,400 saves 0.18 / 0.60 / 0.35 % (Qwen) and 0.85 / 0.39 / 0.20 % (Llama) of verification steps, for another 150 updates. Whether that pays is not shown.
- **E2**: against the frozen drafter, other tenants' traffic gives only +0.61 / +1.06 / +0.66 %; the larger +1.42 to +1.87 % is against continued training on history, which itself loses 0.6 to 1.2 %. "Own traffic" admits six held-out tenants at once: it is the effect of including the group. Not a headline.
- **E9** measures the cost of applying LoRAs whose output is zero, not trained specialists.
- **E13**: every stream mixes domains, so it separates ways of grouping, not prompt diversity from target diversity.

## E15. A fleet that keeps its incumbents: what new adapters add to the value of live training (simulation, DFlash, fleet_stream.steady, ana_steady.py)
Answers the review's first point. 1,392 requests; the schedule is drawn before any prompt, the six adapters of the history share incumbent traffic equally from start to end, and the code stops if one runs out. Six adapters absent from the history arrive one per sixth of the stream
and together send a fixed share of requests ("back 0.6": 60 % in the middle third only, then the old fleet alone). Shared LoRA, rank 32, LR 1e-3. Change in tau over the whole stream against the drafter trained once, seeds 0 / 1 / 2:
| requests from new adapters | Qwen live | Qwen burst every 240 | Qwen stop at half | Llama live | Llama burst every 240 | Llama stop at half |
|---|---|---|---|---|---|---|
| 0 | +1.27 / +0.65 / +1.29 | +1.06 / +0.58 / +1.08 | +0.99 / +0.54 / +1.09 | +1.70 / +2.98 / +3.06 | +1.36 / +2.51 / +2.48 | +1.25 / +2.18 / +2.20 |
| 5 % | +0.91 / +0.49 / +0.82 | +0.81 / +0.41 / +0.78 | +0.49 / +0.42 / +0.64 | +0.73 / +1.73 / +1.91 | +0.62 / +1.32 / +1.64 | +0.48 / +1.16 / +1.60 |
| 15 % | +1.30 / +0.69 / +0.69 | +1.05 / +0.48 / +0.53 | +0.98 / +0.39 / +0.56 | +1.20 / +1.46 / +1.88 | +0.98 / +1.25 / +1.65 | +0.91 / +1.16 / +1.49 |
| 30 % | +1.74 / +1.43 / +1.18 | +1.29 / +1.18 / +1.06 | +1.23 / +0.77 / +0.94 | +1.78 / +1.37 / +1.90 | +1.49 / +1.17 / +1.57 | +1.32 / +1.06 / +1.50 |
| 60 % | +3.36 / +2.85 / +2.16 | +2.54 / +1.86 / +1.66 | +2.29 / +1.22 / +1.87 | +2.82 / +1.51 / +2.58 | +2.18 / +1.12 / +2.08 | +1.90 / +1.15 / +1.98 |
| back 0.6 | +1.05 / +0.61 / +0.99 | +0.83 / +0.43 / +0.74 | +0.91 / +0.46 / +0.75 | +1.26 / +1.90 / +2.08 | +0.78 / +1.45 / +1.73 | +0.80 / +1.26 / +1.53 |
All intervals exclude 0. One refresh at half time keeps less (Qwen +0.2 to +1.4, Llama +0.3 to +1.5).
Reading:
- Live training helps a fleet with no new adapters too, and the gain is still larger in the last third (Qwen +1.0 to +2.1, Llama +2.6 to +5.5). So it is not only about arrivals.
- On Qwen the gain grows from 15 % new requests on and roughly doubles to triples at 60 %. On Llama it shows no trend: incumbents gain as much as new adapters.
- Bursts every 240 requests keep 62 to 95 % of the live gain and stopping at half 43 to 87 %; live is 0.04 to 1.0 % and 0.07 to 1.6 % above them. Refresh is the policy to beat.
- After the old mixture returns, live training still leads the frozen drafter on it (last third +0.7 to +1.5 Qwen, +1.8 to +4.3 Llama): no sign of forgetting.
Limits: the history is short (128 prompts per adapter), so gains at 0 % partly mean "more data helps"; the seven-week history (PLAN_warm.md) tests that. Streams with different shares hold different requests, so compare gains, not tau. Equal incumbent rates, three seeds, one rate.

## E16. Seven-week drafters on a live server, a month later (window D), plan in PLAN_warm.md
Both drafters start from the seven weeks before window A (prewarm_eagle_vocab, prewarm_dflash) and serve trace D (28 Mar–24 Apr 2024, 33,774 requests in 1.5 h; 2.9% to two adapters absent from the history) at full load and at half load (D_k05), two runs each, trainer on the serving GPU. Frozen against itself between runs: tau within 0.5%, median latency within 2%, p95 within 1.5%.
Change against the same drafter frozen, run 1 | run 2 (`ana_live.py`):

| load | drafter | policy | tau | median latency | mean | p95 |
|---|---|---|---|---|---|---|
| full | EAGLE-3 | live, publish every 40 | +0.7 / +1.3% | −1.4 / +3.5% | −7.8 / −3.7% | −9.5 / −6.5% |
| full | EAGLE-3 | live, every 160 | +0.5 / +0.1% | +0.9 / −1.2% | −4.3 / −5.4% | −4.9 / −9.3% |
| full | EAGLE-3 | weights only (vocabulary frozen) | +1.4 / +1.2% | **−1.0 / −2.6%** | −6.3 / −7.1% | −8.0 / −7.8% |
| full | EAGLE-3 | vocabulary only | −1.8 / −1.9% | +5.1 / +4.9% | +6.7 / +7.3% | +7.4 / +5.1% |
| full | EAGLE-3 | early (50 versions, then freeze) | +0.3 / +0.5% | +3.1 / +2.5% | −0.5 / +3.6% | −2.1 / +0.7% |
| full | EAGLE-3 | periodic (900 s, 64-step bursts) | +0.2 / +0.1% | −0.0 / −5.9% | −1.2 / −10.5% | −1.4 / −14.8% |
| full | DFlash | live every 160 | +0.1 / −0.1% | +5.6 / −1.7% | +4.0 / −2.2% | +5.8 / −3.0% |
| full | DFlash | early | −0.0 / +0.0% | +2.0 / −2.2% | +2.4 / −3.4% | +5.0 / −4.2% |
| full | DFlash | periodic | −0.1 / −0.2% | +1.4 / −0.6% | +0.4 / +0.5% | +2.3 / +1.2% |
| half | EAGLE-3 | live every 40 | +1.8 / +1.5% | +11.4 / +11.8% | +13.0 / +12.3% | +13.6 / +12.9% |
| half | EAGLE-3 | live every 160 | +1.0 / +0.4% | +3.1 / +2.1% | +4.1 / +3.4% | +3.9 / +2.8% |
| half | EAGLE-3 | weights only | +1.6 / +0.9% | +11.5 / +10.1% | +13.0 / +9.6% | +13.3 / +9.3% |
| half | EAGLE-3 | vocabulary only | −2.1 / −2.2% | +1.2 / +0.4% | +1.6 / −0.1% | +1.6 / −0.8% |
| half | EAGLE-3 | early | −0.4 / −0.6% | +2.6 / +0.1% | +3.5 / +1.3% | +4.2 / +1.2% |
| half | EAGLE-3 | periodic | +0.7 / +0.1% | +0.3 / +0.8% | +1.4 / +2.0% | +1.7 / +3.0% |
| half | DFlash | live every 160 | +0.5 / +0.3% | +4.9 / +5.1% | +7.2 / +6.7% | +8.9 / +7.3% |
| half | DFlash | early | −0.0 / +0.2% | +4.1 / +3.3% | +5.2 / +5.5% | +7.2 / +7.5% |
| half | DFlash | periodic | +0.0 / −0.1% | +1.2 / +3.2% | +2.7 / +4.5% | +3.1 / +5.0% |

- By the pre-registered rule (lower median latency than frozen in both runs) one policy pays: EAGLE-3 weights-only at full load (−1.0 / −2.6%). Nothing pays at half load, and nothing pays for DFlash at either load.
- After a seven-week start the drafter has little left to learn a month later: tau gains are at most 1.8% (EAGLE-3) and about zero for DFlash.
- At half load, training on the serving GPU costs 10–14% time per token for EAGLE-3 trained every 40 steps (the trainer runs whenever the server has room, and at half load it nearly always does). At full load it rarely gets room, and the small tau gain lowers mean and p95 latency by 4–9% in both runs for the three always-on EAGLE-3 arms, beyond the 2% frozen-to-frozen noise; median latency is within noise.
- The EAGLE-3 gain is in the weights: the vocabulary update alone lowers tau by about 2% in all four runs, and freezing the vocabulary keeps all of the gain.
- Early-then-freeze and periodic bursts give no tau gain here (≤0.7%), unlike the cold-start simulations of E12, where most of the gain came early.
- Compared with the archived seven-week results on window A (EAGLE-3 live +13.2% / +8.3% latency at 50/80% load, −22.4% at full): the half-load cost reproduces (+11–12%), the full-load gain is much smaller (mean −4 to −8%, median within noise).

## E17. Batched per-adapter drafter LoRAs vs one shared LoRA, served in vLLM (bank.py)

Qwen3-8B, DFlash (7 drafts), 21 adapters. Both arms start from the drafter trained once and see the same batches (three passes over the 256 training prompts per adapter, rank 32, LR picked on the first half of the held-out prompts: 1e-3 for both). `own` gives each row's gradient to its adapter's LoRA and serves them with vLLM's batched LoRA kernels; `shared` merges its one LoRA into the drafter; `copies` loads the shared LoRA into every slot of the batched kernels (drafts like `shared`, pays the kernel). Greedy, 21 × 64 held-out prompts, at most 384 tokens, three repeats.

| concurrency | arm | output tok/s | tau |
|---|---|---|---|
| 16 | once | 2,461 ± 8 | 2.695 |
| 16 | shared | **2,556 ± 18** | 2.834 |
| 16 | own | 2,475 ± 13 | **2.851** |
| 64 | once | 4,166 ± 56 | 2.699 |
| 64 | shared | **4,397 ± 42** | 2.837 |
| 64 | own | 4,184 ± 18 | **2.854** |
| 64 | copies (1 run) | 4,153 | 2.829 |

- Per-adapter LoRAs buy +0.6% tau over one shared LoRA and lose 3.2% (c16) / 4.8% (c64) of throughput. `copies` matches `own`'s throughput with `shared`'s tau, so the cost is the batched-LoRA kernels in the draft forward, not the per-adapter weights.
- Both trained arms beat the drafter trained once by +5.2 to +5.9% tau; only `shared` turns that into throughput (+3.9% c16, +5.5% c64). `own` gets +0.4 to +0.6%.
- Per adapter, in simulation on the served half of the held-out prompts: per-adapter LoRAs lead on 14 of 21 adapters (own / shared from 0.965 on terse to 1.060 on tmf), geometric mean 3.112 vs 3.084 (+0.9 %); the worst tenant is chinese for both (1.858 vs 1.838). Memory is not the issue: a rank-32 LoRA on every linear map of the DFlash drafter is 12.9 M weights (26 MB in bf16) per adapter.
- With E8 (tie in tau in simulation on the changing fleet), E10, E11 and E13: specialising the drafter per adapter, even implemented efficiently in one batched backbone, does not buy enough acceptance to pay for itself.

## E18. Identical-prefix intervention: the adapted features carry the adapter, not the text (Qwen3-8B, ident.py)
The paper's probe and feature swap use each adapter's own texts, so they could read the text's domain instead of the adapter. Here all 16 public adapters read the same tokens: 64 held-out prompts (4 per adapter) and the base model's greedy answer to each (256 tokens). At 8 cut points per answer every adapter (and the base model) gives its next 8 greedy tokens (vLLM).
**Probe.** Linear probe for which of the 16 adapters is active, from one answer token's state; trained on the tokens of 48 prompts, tested on the other 16 (texts it never saw; chance 0.062):

| state | layer 2 | layer 18 | layer 33 | final |
|---|---|---|---|---|
| held-out accuracy, identical tokens | 0.695 | 0.798 | 0.855 | 0.950 |
| paper, each adapter's own texts | 0.60 | 0.79 | 0.86 | 0.94 |

**Drafter.** The DFlash drafter pooled over all adapters (inherit.py all pooled) drafts the first block after each cut, scored against adapter a's own continuation. Same tokens in every case; only the features it reads differ. Accepted drafts in the block (of 7):

| cuts | n | a's own features | base model's | another adapter's (mean of 15) |
|---|---|---|---|---|
| all | 6,288 | **2.830** | 2.747 (−2.9 %) | 2.691 (−4.9 %) |
| where a's next token differs from the base model's | 966 | **0.930** | 0.552 (−41 %) | 0.616 (−34 %) |

- Adapter identity is readable from the states of identical text, as well as from each adapter's own texts: the probe does not depend on the domain of the text.
- Where an adapter departs from the base model, the drafter follows it only when it reads that adapter's features: 13 of 16 adapters lose 22–58 % of their accepted drafts with the base model's features. The three exceptions (homeomix, homeopure, thinksafe: 0–7 %, n = 19–31) depart from the base model least often.
- One shared drafter specialises implicitly: the adapter is identified from the features the target already sends it.

## E19. Feature swap on the second target, Llama-3.1-8B-Instruct (llama_swap.py)
The paper's Figure 6b on Llama: tau of each adapter's held-out rows when the drafter reads the adapted features (as served) or the base model's features for the same tokens, 21 adapters.

| drafter | mean tau drop with base features | median | largest | Pearson r with feature displacement (layer 30) |
|---|---|---|---|---|
| public (frozen) | 5.3 % | 3.7 % | 14.0 % (custsvc) | 0.41 |
| trained once on the fleet's history | 9.5 % | 4.0 % | 37.5 % (dialect) | 0.72 |
| Qwen3-8B, paper (pooled EAGLE-3) | 8.2 % | | 39 % (remora) | 0.83 |

- The finding reproduces on a second target: a drafter trained on adapted outputs relies on the adapted features, more so where the adapter moves them more.
- The public drafter, never trained on adapted outputs, relies on them less (5.3 %, r 0.41).

## E20. Telling the drafter which adapter is active adds nothing (inherit.py all aemb)
The DFlash drafter pooled over every adapter (3 passes over all training rows, as inherit.py all pooled), trained together with one learned vector per adapter added to its view of the target features (after fc and hidden_norm; zero at the start, LR 3e-3). Scored on every adapter's 128 held-out prompts with its own vector, with none, and with another adapter's. Geometric-mean tau:

| target | pooled, no adapter vector | + adapter vector, own | vector off | wrong adapter's vector |
|---|---|---|---|---|
| Qwen3-8B (21 adapters) | 3.1038 | 3.1053 (+0.05 %) | 3.0964 | 3.0873 |
| Llama-3.1-8B (21 adapters) | 3.6012 | 3.6005 (−0.02 %) | 3.5983 | 3.5918 |
| Gemma-4-12B (13 adapters) | 3.4640 | 3.4808 (+0.48 %) | 3.4466 | 3.4554 |

- An explicit adapter identity, learned jointly, raises tau by at most 0.5 % (Gemma) and not at all on Qwen and Llama: the adapted features already tell the drafter which adapter is active (E18, E19). The paper's per-adapter FiLM and LoRA results point the same way.
- Llama pooled drafter feature swap (llama_swap.py, ONLY=pooled): base features cost 13.1 % of tau on average (median 10.6 %, largest 43.5 % on dialect), Pearson r with displacement 0.81 (Qwen DFlash in the paper: 14.1 %).

## E21. End-to-end serving on the second target, Llama-3.1-8B-Instruct (xserve.py, stock vLLM 0.33)
All 21 adapters' held-out prompts (2,671; the first 128 warm up) in mixed batches, greedy, at most 384 tokens, DFlash with 7 drafts, one H100, 64 requests in flight, run 1:

| drafter | output tok/s | speed-up over plain | tau |
|---|---|---|---|
| none (plain decoding) | 2,362 | 1.00x | – |
| public, frozen | 4,291 | 1.82x | 2.851 |
| trained once on the fleet's history (6 adapters) | 4,642 | 1.97x | 3.022 |
| pooled over all 21 adapters (offline, every adapter seen) | **4,977** | **2.11x** | **3.370** |

- Training the drafter on adapted outputs turns into wall-clock throughput on a second target: +8.2 % (history) and +16.0 % (every adapter) over the public drafter.
- Means of two runs (paper Table tab:targets, research/icml/paper_tables.py): c64 plain 2,388, public 4,475 (1.87x), history 4,731 (1.98x), pooled 5,132 (2.15x); c16 plain 922, public 2,373 (2.57x), history 2,467 (2.68x), pooled 2,724 (2.95x).

## E22. Per-adapter speed-up over plain decoding: public, trained once, live (vLLM, Qwen3-8B, trace A, first 600 s; ana_speedup.py)
serve_live.py at commit 46ee710f06, DFlash with 7 drafts, two runs per drafter; plain decoding is E14's three bkn_none runs (made earlier, not interleaved). Live: rank-32 LoRA trained on the serving GPU from the drafter trained once, published every 160 steps. Seconds of decoding per token pooled over each adapter's requests; S = plain / drafter, 3,488 requests answered in every run, 11 adapters.

| drafter | median S | smallest S | adapters slower than plain | below 1.5x | tau (runs 1 / 2) | median latency (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|
| public, frozen | 1.58x | 1.35x (style_chinese) | 0 | 4 | 2.880 / 2.882 | 10.61 / 8.70 | 12.44 / 11.76 |
| trained once | 1.74x | 1.52x | 0 | 0 | 3.132 / 3.115 | 5.93 / 5.27 | 10.54 / 9.98 |
| live | 1.76x | 1.53x | 0 | 0 | 3.193 / 3.157 | 5.36 / 5.26 | 10.35 / 10.19 |

      tianzl66/Qwen3-8B-InstructionFollowing-LoRA-Seed n 1363 pub 1.58x once 1.74x live 1.73x
      NicoDeVargas/qwen3-8b-npc-dialogue-lora          n  419 pub 1.54x once 1.74x live 1.72x
      tianzl66/Qwen3-8B-Magicoder-50K-LoRA-E1-Seed43   n  392 pub 2.17x once 2.62x live 2.74x
      e1879/threads-qwen3-8b-lora                      n  370 pub 1.45x once 1.65x live 1.71x
      samadpls/torchlight-qwen3-8b-lora                n  297 pub 2.39x once 2.69x live 2.77x
      style_chinese                                    n  209 pub 1.35x once 1.52x live 1.53x
      style_french                                     n  143 pub 1.49x once 1.70x live 1.76x
      style_terse                                      n  100 pub 1.59x once 1.74x live 1.71x
      RemoraAI/remora-lite-8b-v1                       n   95 pub 1.36x once 1.75x live 2.06x
      u-opsd/qwen3-8b-thinking                         n   51 pub 1.76x once 2.09x live 1.98x
      Madhu2133/qwen3-8b-code-grpo-v10                 n   49 pub 2.32x once 2.37x live 2.34x

- No drafter slows any adapter down on this trace. Training on adapted traffic (once or live) lifts the four adapters below 1.5x with the public drafter above it.
- Live beats the public drafter on 11 of 11 adapters but the drafter trained once on only 6 of 11 here (tau +1.3 to +1.9 %): over ten minutes of window A, the trained-once drafter already fits this traffic (as in E16).

## E23. Third target, Gemma-4-12B-it: another model family (gemma_ids.py, gemma_prep.py)
Public DFlash drafter z-lab/gemma4-12B-it-DFlash (5 layers, reads 6 target layers, 262k vocabulary); 13 public plain-LoRA adapters (code x3, Indian criminal law, decensoring, roleplay, medical QA, tool calls, IT helpdesk, financial extraction, humanised writing, Korean anti-cliche, SQL), each answering 224 prompts from a public set in its domain (its own training set where public), greedy, at most 256 tokens; 160 training and 64 held-out prompts per adapter. Features with the adapter merged (Transformers); the cached answers match the model's own greedy tokens 97.8-100 %. The drafter drafts slightly better with Gemma's scaled embedding (gemma_prep.py check), which the simulator uses.

**Shared vs per-adapter, live, changing fleet** (lorafleet.py, ~2,000 requests: 6 adapters in history, 5 arrive, 2 change version; rank 32, LR 1e-3). tau over the stream, seeds 0 / 1 / 2:

| | trained once | live, shared LoRA | live, a LoRA per adapter |
|---|---|---|---|
| tau | 2.698 / 2.736 / 2.805 | **2.840 / 2.904 / 2.965** | 2.834 / 2.895 / 2.957 |
| vs once | | +5.3 / +6.1 / +5.7 % | +5.0 / +5.8 / +5.4 % |

**Pooled vs specialists, offline** (inherit.py: one drafter on all 13 adapters vs one per adapter, same recipe: 3 passes, full fine-tune from the public drafter; held-out prompts): geometric-mean tau: public 2.789, pooled 3.464, specialists 3.274. Pooled / specialist: 1.058 (ahead on 13 of 13, 1.021 on roleplay to 1.184 on aether). With the same 3 passes a specialist gets only 12 steps; with 4x the passes (12, _ep12) the specialists lead: pooled / specialist 0.991 (pooled ahead on 3 of 13, 0.975 to 1.010). As on Qwen (99.97 % of 16 specialists), one pooled drafter is about as good as one per adapter.

**Feature swap** (llama_swap.py, TARGET=gemma): tau drop with base-model features for the same tokens: public drafter 6.1 % (median 3.8 %, largest 20.9 % humanizer, r 0.34 with displacement of the last state read); pooled drafter 9.0 % (median 7.6 %, largest 20.8 %, r 0.65).

**Serving** (xserve.py, 702 timed requests, 64 in flight, one H100, run 1):

| drafter | output tok/s | vs plain | tau |
|---|---|---|---|
| none | 1,654 | 1.00x | – |
| public, frozen | 2,479 | 1.50x | 2.597 |
| trained once on history | 2,569 | 1.55x | 2.804 |
| pooled over all 13 | **2,696** | **1.63x** | **2.968** |

Means of two runs: c64 plain 1,633, public 2,440 (1.49x), history 2,541 (1.56x), pooled 2,632 (1.61x); c16 plain 600, public 1,445 (2.41x), history 1,543 (2.57x), pooled 1,628 (2.71x).

**Fleet, all three seeds**: live shared vs once +5.3 / +6.2 / +5.7 %, per adapter +5.0 / +5.8 / +5.4 % (shared ahead by 0.2-0.3 %). Feature swap with the history drafter: 7.3 % (median 7.5 %, largest 21.3 %, r 0.52).

## E24. Broad offline training vs live training (changing fleet, ana_broad.py)
"Broad offline": the drafter trained offline on every adapter's training rows, including adapters that only arrive later in the stream (inherit.py all pooled; it knows the whole fleet in advance). It has seen the training-row prompts the stream replays, so tau is over the stream's held-out rows only. Seeds 0 / 1 / 2 (– still running):

| target | once, from history | live, from history | once, broad offline | live, from broad offline |
|---|---|---|---|---|
| Qwen3-8B | 2.837 / 2.910 / 2.908 | 2.911 / 3.008 / 2.960 | **2.994 / 3.106 / 3.060** | 2.991 / 3.100 / 3.045 |
| Llama-3.1-8B | 2.841 / 3.002 / 2.948 | 2.961 / 3.111 / 3.031 | **3.123 / 3.240 / 3.154** | 3.118 / 3.237 / 3.156 |
| Gemma-4-12B | 2.785 / 2.780 / 2.790 | 2.923 / 2.926 / 2.934 | **2.974 / 2.974 / 2.974** | 2.976 / 2.978 / 2.984 |

- A drafter trained in advance on every adapter it will serve beats live training from a partial history: +2.9 / +3.3 / +3.4 % (Qwen), +5.5 / +4.1 / +4.1 % (Llama), +1.7 / +1.6 / +1.4 % (Gemma).
- Live training on top of it adds nothing (−0.5 to +0.3 %): the gain from live training is the data it collects about adapters and traffic not known in advance, not continued optimisation. This bounds when the trainer must stay on: when the fleet is known and its outputs can be generated up front, broad offline training is enough.
- Gemma's held-out rows and drafter are the same in every seed (all prompts are used), hence the identical once-broad numbers.

## E25. Q/O-only drafter LoRA (MAPS=qo / qomlp): updates that leave cached context keys and values valid
A rank-32 LoRA on the q and o maps only (and the MLP for qomlp) never changes the keys and values the drafter caches for the context, so an update during serving cannot leave stale K/V for requests in flight. Same streams, starts and schedules as the all-linear LoRA. Share of the all-linear LoRA's live gain over the drafter trained once that is kept:

| stream | all linear maps (LR 1e-3) | q,o (1e-3) | q,o (3e-3) | q,o + MLP (1e-3) |
|---|---|---|---|---|
| Qwen changing fleet, tau s0 / s1 / s2 | 2.798 / 3.048 / 2.990 | 2.780 / 3.006 / 2.979 | 2.770 / 3.008 / 2.955 | **2.790 / 3.038 / 2.982** |
| share of gain kept (once 2.729 / 2.915 / 2.926) | 100 % | 75 / 69 / 83 % | 60 / 70 / 45 % | **89 / 92 / 87 %** |
| Llama changing fleet, tau | 3.005 / 3.131 / 3.009 | 2.966 / 3.094 / 2.982 | 2.966 / 3.086 / 2.971 | **3.002 / 3.123 / 3.006** |
| share kept (once 2.873 / 3.017 / 2.926) | 100 % | 71 / 68 / 68 % | 70 / 61 / 55 % | **97 / 93 / 96 %** |
| Qwen shifting stream (once 3.0608), mean of 3 seeds | 3.3159 | 3.2720 (83 %) | 3.2799 (86 %) | **3.3005 (94 %)** |

- q,o alone keeps 68–86 % of the live gain (0.4–1.4 % lower tau than all maps); q,o plus the MLP, which also leaves cached K/V valid, keeps 87–97 % (within 0.3 % of all maps on the changing fleets). With the MLP at LR 3e-3 the gain drops (11–77 %; Qwen 34 / 66 / 11 %, Llama 77 / 59 / 52 %), so 1e-3 stays.

## E22 update: per-adapter speed-ups, three runs each
Public 1.36–2.42x (median 1.59x, 3 adapters below 1.5x); trained once 1.54–2.75x (median 1.77x); live 1.54–2.78x (median 1.78x). None slower than plain; live beats once on 7 of 11 adapters and public on 11 of 11.
Unrounded live/once per adapter: 0.990, 0.975, 1.044, 1.020, 1.009, 1.0003 (Chinese, a tie at two decimals), 1.009, 0.979, 1.131, 0.958, 1.023, so the rounded table shows six wins, one tie and four losses.

## E26. Per-adapter speed-ups over the whole WildChat trace A (ana_trace_adapters.py, existing replay logs)
Seconds of decoding per output token, pooled over each adapter's requests, full 2.4 h trace, 24 adapters (10 present from the start, 14 arriving later). Live on the serving GPU vs trained once:
- EAGLE-3: faster on 24 / 24 adapters; median live/once 1.257 (start) and 1.137 (late), minimum 1.06; trainer on its own GPU 1.427 and 1.248. Late arrivals vs plain decoding: once 1.89x, live 2.10x, own GPU 2.28x.
- DFlash: faster on 24 / 24; median 1.096 (start) and 1.075 (late), minimum 1.05.
- Lighter loads: EAGLE-3 0.8x 24 / 24 faster (1.30 / 1.12), 0.5x 16 / 24 (1.17 / 1.02); DFlash 0.8x 21 / 24 (about 1.02), 0.5x no gain (0.99-1.00).
Per-token time includes queueing, so part of the ratio is the live server's shorter queue.

## E27. SLO goodput at fixed GPU budgets (ana_goodput.py, existing replay logs; live/goodput.json)
Requests per second meeting both a TTFT and a TPOT target, trace A. One GPU: live on the serving GPU vs trained once is 1.7-2.1x for EAGLE-3 (2.26 vs 1.08 req/s at 0.5 s / 10 ms) and 1.2-1.4x for DFlash (3.27 vs 2.40). Two GPUs: two live servers (each half the trace) beat two trained-once servers by 5-15 % for EAGLE-3 at the tighter targets and tie for DFlash; both beat one server plus a dedicated trainer GPU everywhere (EAGLE-3 at 0.5 s / 10 ms: 5.15, 4.49, 3.26). At loose targets every two-GPU setup meets 99.7 %.

## E28. Q/O+MLP drafter LoRA served end to end (serve_live.py; plugin branch icml/lora-maps, commit b7e22c7: LIVEDRAFT_LORA_MAPS=qomlp, trainer logs peak memory)
Trace A, first 600 s, DFlash k=7 from once_dflash_k7, trainer on the serving GPU (--every 160 --max-rows 10000 --lora-rank 32), three runs each, same commit for both arms:

| arm | tau (runs) | tok/s | median / mean latency (s) | trainer peak allocated / reserved |
|---|---|---|---|---|
| trained once (sa_once) | 3.1315 / 3.1155 / 3.0967 (3.115) | 4,280 | 5.22 / 7.84 | - |
| live, all maps (sq_all) | 3.1823 / 3.1753 / 3.1533 (3.170) | 4,270 | 4.77 / 7.19 | 10.45 / 10.78 GiB |
| live, q,o + MLP (sq_qomlp) | 3.1809 / 3.1328 / 3.1555 (3.156) | 4,268 | 4.75 / 7.22 | 10.22 / 10.61 GiB |

Q/O+MLP keeps 75 % of the all-map live tau gain end to end (90-95 % offline, E25) at the same throughput and latency; it saves 0.2 GiB of trainer memory; both publish the same merged weights, so publication cost is unchanged. Throughput is set by the arrival rate in these runs.

## E29. Live per-adapter drafter LoRAs vs one live shared LoRA, end to end (plugin branch icml/lora-maps, commits e9118e6..99e1dba)
New plugin mode: `livedraft train --bank 1` keeps one rank-32 LoRA (and optimizer) per adapter, trains each only on its own adapter's pieces (fresh + equal replay as usual, gradients averaged and clipped per adapter) and publishes all of them to <dir>/bank_<v>.pt; servers with LIVEDRAFT_DRAFT_LORA=32 and LIVEDRAFT_DRAFT_LORA_LIVE=<dir> copy each adapter's LoRA into vLLM's batched multi-LoRA drafter kernels (draft_lora.py, 32 slots), one adapter per engine step. Same trace, drafter, pace and runs as E28:

| arm | tau (runs) | tok/s | median / mean latency (s) |
|---|---|---|---|
| live LoRA per adapter (sb_own_r*b) | 3.1893 / 3.1653 / 3.1617 (3.172) | 4,283 | 7.73 / 10.45 |
| live shared LoRA, merged (sq_all) | 3.170 | 4,270 | 4.77 / 7.19 |
| trained once | 3.115 | 4,280 | 5.22 / 7.84 |

Per-adapter LoRAs match the shared LoRA's tau (+0.06 %) but the multi-LoRA kernels on every drafting step raise median latency by 62 % near saturation, so they end up slower than not training at all. Their trainer takes 1.4-2.9 s per step against 0.9-2.5 s shared (one backward per adapter in the batch), peak 9.8-10.6 GiB. (sb_own_r1-r3 crashed on an evicted piece; fixed in 99e1dba and rerun as r*b.)

## E30. Fixed batch size, varying adapters per batch (inherit.py TPB=m, ana_tpb.py, tpb_table.py; live/tpb.json)
Pooled DFlash drafter trained offline with batches of exactly 40 sequences holding m adapters (40/m rows each), same rows and steps; geometric-mean tau over adapters on held-out prompts vs default random batches (seed 0; seed-1 repeats queued):
- Qwen3-8B: m=1 -0.36 %, m=20 +0.02 %. Llama-3.1-8B: m=5 -0.07 %, m=20 -0.17 %. Gemma-4-12B: m=1 -0.38 %, 2 -0.25 %, 5 -0.09 %, 10 -0.02 %; pooled / specialist (13 offline specialists) 1.054 at m=1 vs 1.058 default.
- So at fixed batch size mixing moves tau by at most 0.4 %; the EAGLE-3 batch-40 vs batch-4 gap (1.005 vs 0.961 against specialists) is mostly batch size. Paper text changed accordingly ("Interference is mostly a batch-size effect").

## E31. When to stop training: adapt-then-freeze and per-arrival training (lorafleet.py / shiftlora.py STOPF, ARRIVE; ana_policies.py, policy_table.py; live/policies.json)
Share of the continuous live gain over trained once (all rows; mean of three seeds), and share of 8-request steps trained:

| policy | Qwen fleet | Llama fleet | Gemma fleet | steps trained | Qwen shifting stream |
|---|---|---|---|---|---|
| freeze after 10 % | 10 % | 7 % | 45 % | 10 % | 1 % |
| freeze after a third (E12) | 46 % | 43 % | - | 33 % | - |
| freeze at half | 72 % | 68 % | 79 % | 50 % | 98 % |
| train 100 requests after each new adapter/version (shift: 64) | 73 % | 72 % | 75 % | 34-42 % | 94 % |
| train 300 after each (shift: 192) | 97 % (s0) | 92 % (s0) | queued | 82-83 % | 98 % |

Broad offline (trained on every adapter in advance, future ones included) is 132-234 % of the live gain on held-out rows, and live on top of it changes little (E24). Held-out rows give the same picture (freeze 10 %: 16 / 8 / 53 %; freeze at half 67 / 68 / 81 %).

## E32. Adapt-then-freeze on the real server, WildChat trace A (trace_run.git.sh 46ee710 --stop-after; ana_trace_freeze.py; live/trace_freeze.json)
EAGLE-3, depth 3, trainer on the serving GPU (--every 40 --max-rows 10000 --lora-rank 32 --lora-lr 3e-4), full 2.4 h trace, one sample (continuous = A_share_lora_lr3e4, first sample):

| arm | tau | median / mean / p99 latency (s) | TTFT p99 (s) |
|---|---|---|---|
| trained once | 2.046 | 24.4 / 51.4 / 207 | 197 |
| freeze after 160 steps (966 s, 11 % of the trace) | 2.216 | 11.4 / 21.6 / 95 | 78 |
| freeze after 1104 steps (4949 s, 57 %) | 2.360 | 7.1 / 12.5 / 69 | 51 |
| continuous (1,488 steps) | 2.372 | 7.4 / 12.2 / 64 | 37 |

The 13 adapters that first arrive after the 11 % freeze decode a median 8.4 % faster per token than with the drafter trained once (all 13 faster), against 14.2 % with continuous training. Freezing at 57 % (3 adapters still to come) matches continuous; its median is slightly lower because the trainer no longer takes GPU time. DFlash runs (stop after 80 / 512 of about 720 steps) are running.

## E30–E32 completed (2026-12-20 evening; analyses re-run on the finished queue)
- **E30, seed 1 done** (Δτ vs random batches, s0 / s1): Qwen m=1 −0.36 / −0.41 %, m=2 −0.07 / −0.15, m=5 −0.06 / +0.04, m=10 −0.09 / −0.15, m=20 −0.09 / +0.02; Llama m=1 −0.75 / −0.89, m=2 −0.57 / −0.40, m=5 −0.25 / −0.07, m=10 −0.30 / −0.22, m=20 −0.14 / −0.17; Gemma m=1 −0.70 / −0.38, m=2 −0.25 / −0.41, m=5 +0.06 / −0.09, m=10 −0.02 / +0.19 (random batches, seed 1: −0.02 / −0.04 / +0.15). One adapter per batch costs up to 0.9 % (Llama); from 5 adapters per batch up, at most 0.3 %. Still far below the batch-4 vs batch-40 gap.
- **E31, all three seeds** (share of the continuous live gain, all rows): train 300 after each arrival 95 % Qwen (97 / 97 / 91), 94 % Llama (92 / 94 / 95), 91 % Gemma (96 / 92 / 87) at 84 / 82 / 77 % of steps. Gemma freeze after a third (new, STOP=671; 659 in seed 2, whose stream has 1,978 requests): 62 % (56 / 70 / 60), held-out 67 %. Seed-0 Gemma split: freezing at 10 % keeps 63 % of the gain on the six history adapters and 35 % on arrivals.
- **E32, DFlash** (Ad3_fz_e80 / e512 vs Lt_once and Ad3_share_lora_e160; depth 3, trainer on the serving GPU, one sample):

| arm | tau | median / mean / p99 latency (s) | TTFT p99 (s) |
|---|---|---|---|
| trained once | 2.502 | 7.2 / 11.2 / 62 | 31 |
| freeze after 80 steps (1003 s, 12 %) | 2.598 | 4.9 / 7.8 / 53 | 12 |
| freeze after 512 steps (4725 s, 55 %) | 2.627 | 4.5 / 7.4 / 51 | 11 |
| continuous | 2.628 | 4.7 / 7.6 / 52 | 11 |

  The 12 adapters first arriving after the 12 % freeze decode a median 9.3 % faster than trained once (12 / 12), vs 8.8 % with continuous training: DFlash gets most of its (smaller) live gain early.

## E33. Live training served end to end on Llama-3.1-8B and Gemma-4-12B (xlive_trace.py, xlive.py, ana_xlive.py; live/xlive.json)
vLLM 0.33 + livedraft plugin (copy of 99e1dba as site_git/99e1dbacec-x: the DFlash trainer falls back to model.language_model.embed_tokens.weight and rope_parameters, which Gemma 4 needs), one H100 per server, every adapter loaded, DFlash k=7 from the drafter trained once on the changing fleet's history (fleetx_hist_s0). Stream = fleet_stream.build(0) as a Poisson trace (Llama 3,600 requests, Gemma 2,013), prompts as token ids, greedy, <=384 new tokens. Live = trainer on the serving GPU, r32 LoRA, --every 20 or 160, --max-rows 10000. Three runs per cell (offline-on-every-adapter reference: one run). tau (change vs once) / median latency (change):

| target, load | once | live, step/20 | live, step/160 | offline on every adapter | publishes (step/20) |
|---|---|---|---|---|---|
| Llama 4 req/s | 2.889 / 0.94 s | 3.036 (+5.1 %) / 1.05 s (+12 %) | 2.936 (+1.6 %) / 0.95 s (+1 %) | 3.361 (+16.3 %) / 0.82 s (-13 %) | 45 |
| Llama 12 | 2.889 / 1.23 | 3.017 (+4.4 %) / 1.74 (+41 %) | 2.933 (+1.5 %) / 1.27 (+3 %) | 3.362 (+16.3 %) / 1.07 (-13 %) | 39 |
| Llama 18 | 2.888 / 1.44 | 2.947 (+2.1 %) / 1.94 (+35 %) | 2.917 (+1.0 %) / 1.55 (+8 %) | 3.367 (+16.6 %) / 1.17 (-19 %) | 13 |
| Llama 21 | 2.892 / 2.47 | 2.912 (+0.7 %) / 2.77 (+12 %) | - | - | 5 |
| Gemma 3 | 2.724 / 1.66 | 2.807 (+3.0 %) / 1.82 (+10 %) | 2.723 (0.0 %) / 1.70 (+2 %) | 2.924 (+7.3 %) / 1.52 (-9 %) | 26 |
| Gemma 8 | 2.722 / 2.05 | 2.801 (+2.9 %) / 2.70 (+32 %) | 2.722 (0.0 %) / 2.07 (+1 %) | 2.931 (+7.7 %) / 1.89 (-8 %) | 21 |
| Gemma 10 | 2.724 / 2.99 | 2.781 (+2.1 %) / 3.73 (+25 %) | 2.732 (+0.3 %) / 3.01 (+1 %) | 2.921 (+7.2 %) / 2.00 (-33 %) | 10 |
| Gemma 11 | 2.723 / 3.33 | 2.771 (+1.8 %) / 4.37 (+31 %) | - | - | 8 |

- The tau gain carries over to serving (Llama +4.4-5.1 % at light/middle load vs +2.8-4.6 % simulated; Gemma +2.9-3.0 % vs +5.3-6.2 % simulated; plugin recipe and Gemma's unscaled served embeddings differ from the simulation, not separated).
- On these steady Poisson streams the trainer on the serving GPU costs latency at every load: TPOT +6-38 %, median +10-41 % at step/20; +1-8 % at step/160 for tau +0-1.6 %. At the highest rates it is paused most of the time (5 / 8 publishes) and still costs 12 / 31 % median. The trained-once servers keep up even at 21 / 11 req/s (median 2.5 / 3.3 s), so there is no long queue for a tau gain to shorten, unlike WildChat trace A at 1x.
- The drafter trained offline on every adapter (E24's reference) is best: +16 % / +7-8 % tau and 8-33 % lower median latency.
- Practical: 11 runs first failed at server start because /dev/shm (922 GB, 695 GB of it dev_patel_pool) had no room for more capture rings (7-8 GB each); xlive.py now starts one live server at a time when >= 12 GB is free, and the failed runs were repeated. Three week-old orphaned rings (/dev/shm/dev_patel_ld_aurl_own40_r2, base70_own40, base70_share160, 16.5 GB, from 2026-12-13) were left in place.
