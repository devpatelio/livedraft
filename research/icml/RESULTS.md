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
