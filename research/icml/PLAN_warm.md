# Does continued training repay its cost after seven weeks of history? (written 2026-12-17, before any run on window D)
From specdecode/probe/icml/FLEETSPEC_REVIEW_HANDOFF.md, items 2 to 4. An internal check: the 2026-12-17 decision to leave the seven-week drafters out of the paper stands unless changed.

**Window D.** WildChat 28 March to 24 April 2024, after every window used before (W_pre ends 7 February, A ends 27 March). Four weeks folded onto one and played in 1.5 h: 33,774 requests, 22.5k an hour (A: 22.0k).
2.9 % of requests go to two adapters absent from W_pre. 90 prompts also occur in W_pre. D_k05 keeps half of the requests. The drafters were last trained on traffic seven weeks older than D.
**Fixed in advance.** Depth 3, bf16, KV fraction 0.80 in every arm, rank 32, EAGLE-3 LR 3e-4, DFlash LR 1e-3, trainer on the serving GPU, as in the archived runs on A. All arms from commit 46ee710f06.
**EAGLE-3**: frozen | live40 (a step per 40 new pieces) | live160 | early (as live40, stops for good after 400 steps, capture off) | periodic (64 steps every 15 min) | weights only (live40, fixed vocabulary) | words only (live40's pace, predicted rows, no gradient steps).
**DFlash**: frozen | live160 | early | periodic. 400 steps and 6 x 64 steps are close to what live160 took per 1.5 h on A, so these three have similar budgets placed differently.
**Two loads, two runs of each arm**, the second in reversed order. Reversal of order and free GPU assignment stand in for randomisation.
**Primary endpoint**: median end-to-end latency at fixed arrivals, against the same drafter frozen. Secondary: p95/p99 latency, p99 time to first token, median inter-token time, tau, errors, steps and installs. A policy "pays" at a load if it lowers median latency in both runs. Frozen DFlash is the best plain option and stays in the table.
**Not covered**: one window, so no claim about weeks in general; two runs share prompts; the historical training cost is common to all arms.
