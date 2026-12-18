"""The per-request tree bias in livedraft.tree's copy of vLLM's Triton attention equals masked attention computed directly.
Batch: decode requests whose last Q query rows form a tree (random ancestor masks), one request with no tree, one prefill of 40 tokens."""
import sys, torch
sys.path.insert(0, "/mnt/work/dev_patel/lora_research/livedraft-icml/src")
from livedraft.tree import patched_attention
ua = patched_attention(); torch.manual_seed(0); dev = "cuda"
H, KV, D, BS, Q = 32, 8, 128, 16, 16
ctx = [100, 37, 260, 5, 0]; qlen = [Q, Q, Q, 1, 40]; tree = [True, True, False, False, False]
n = len(ctx); seq = [c + q for c, q in zip(ctx, qlen)]; nb = sum((s + BS - 1) // BS for s in seq) + 4
kc = torch.randn(nb, BS, KV, D, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
bt = torch.zeros(n, 64, dtype=torch.int32, device=dev); nxt = 0
for i, s in enumerate(seq):
    m = (s + BS - 1) // BS; bt[i, :m] = torch.arange(nxt, nxt + m, dtype=torch.int32); nxt += m
q = torch.randn(sum(qlen), H, D, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
cu = torch.tensor([0] + list(torch.tensor(qlen).cumsum(0)), dtype=torch.int32, device=dev)
bias = torch.zeros(n + 2, Q, Q, device=dev); masks = {}
for i in range(n):
    if tree[i]:
        par = [-1] + [int(torch.randint(0, j, (1,))) - 1 if j > 0 else -1 for j in range(Q - 1)]   # node j's parent: an earlier node or the root
        anc = torch.zeros(Q, Q, dtype=torch.bool); anc[0, 0] = True
        for j in range(1, Q):
            p = par[j]; anc[j] = anc[p + 1].clone() if p >= 0 else anc[0].clone(); anc[j, j] = True; anc[j, 0] = True
        masks[i] = anc; bias[i] = torch.where(anc, 0.0, float("-inf")).to(dev)
ua(q=q, k=kc, v=vc, out=out, cu_seqlens_q=cu, max_seqlen_q=max(qlen), seqused_k=torch.tensor(seq, dtype=torch.int32, device=dev), max_seqlen_k=max(seq),
   softmax_scale=D ** -0.5, causal=True, alibi_slopes=None, window_size=(-1, -1), block_table=bt, softcap=0, q_descale=None, k_descale=None, v_descale=None,
   qq_bias=bias.view(-1, Q))
worst = 0.
for i in range(n):
    s, c, L = seq[i], ctx[i], qlen[i]; blocks = bt[i, :(s + BS - 1) // BS].long()
    k = kc[blocks].reshape(-1, KV, D)[:s].float().repeat_interleave(H // KV, 1); v = vc[blocks].reshape(-1, KV, D)[:s].float().repeat_interleave(H // KV, 1)
    qq = q[cu[i]:cu[i + 1]].float(); sc = torch.einsum("qhd,khd->hqk", qq, k) * D ** -0.5
    allow = torch.arange(s, device=dev)[None] <= (c + torch.arange(L, device=dev))[:, None]
    if i in masks: allow[:, c:] &= masks[i].to(dev)
    ref = torch.einsum("hqk,khd->qhd", sc.masked_fill(~allow[None], float("-inf")).softmax(-1), v)
    err = (ref - out[cu[i]:cu[i + 1]].float()).abs().max().item(); worst = max(worst, err); print(f"request {i} ctx {c} query {L} tree {tree[i]}: max error {err:.4f}")
print("PASS" if worst < 0.05 else "FAIL", worst)
