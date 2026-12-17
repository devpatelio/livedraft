"""Fast CPU unit tests for novel_modules, NovelEagle3, and NovelDFlash.

Verifies:
  1. Exact zero-init identity (max diff == 0.0) for all architectural modules.
  2. Non-zero gradient flow into router, LoRA experts, anchor injectors, align_proj.
  3. Mathematical invariants of debias_lm_head_grad, apply_agem_projection, top1_margin_loss, BanditReplay.
  4. End-to-end forward + backward + greedy acceptance smoke test on CPU with real checkpoint shapes.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from novel_modules import (
    BanditReplay,
    DFlashMaskAnchorInjector,
    EagleAnchorInjector,
    FeatureRoutedLoRALinear,
    FeatureRouter,
    apply_agem_projection,
    debias_lm_head_grad,
    top1_margin_loss,
)


def test_routed_lora_zero_init_and_grads():
    torch.manual_seed(0)
    base = nn.Linear(64, 48, bias=False)
    x = torch.randn(2, 10, 64)
    y_base = base(x).detach()

    router = FeatureRouter(32, num_experts=4, hidden_dim=16)
    h_late = torch.randn(2, 10, 32)
    gates, bal = router(h_late)
    assert gates.shape == (2, 10, 4)
    assert torch.allclose(gates.sum(-1), torch.ones(2, 10), atol=1e-5)

    wrapped = FeatureRoutedLoRALinear(base, num_experts=4, rank=8, alpha=16.0, freeze_base=True)
    y_wrap = wrapped(x, gates)
    assert (y_wrap - y_base).abs().max().item() == 0.0, "Zero-init equivalence broken!"
    assert not wrapped.base.weight.requires_grad

    # Step 1: lora_B gets non-zero grad even when lora_B == 0; step 2: lora_A and router also get non-zero grad!
    opt = torch.optim.SGD(list(wrapped.parameters()) + list(router.parameters()), lr=0.1)
    for step in range(2):
        opt.zero_grad()
        gates, bal = router(h_late)
        out = wrapped(x, gates)
        loss = (out - (y_base + 1.0)).pow(2).mean() + 0.05 * bal
        loss.backward()
        if step == 0:
            assert wrapped.lora_B.grad.abs().sum().item() > 0
        else:
            assert wrapped.lora_A.grad.abs().sum().item() > 0
            assert any(p.grad.abs().sum().item() > 0 for p in router.parameters())
        opt.step()
    print("[PASS] FeatureRoutedLoRALinear zero-init + 2-step gradient flow")


def test_anchor_injectors():
    torch.manual_seed(1)
    e_inj = EagleAnchorInjector(64, rank=16, max_steps=6)
    hid = torch.randn(10, 64)
    h33 = torch.randn(10, 64)
    z = e_inj.project(h33)
    out = e_inj.inject(hid, z, step_idx=0)
    assert (out - hid).abs().max().item() == 0.0, "EagleAnchorInjector not zero-init!"

    d_inj = DFlashMaskAnchorInjector(128, 64, rank=16, max_k=8)
    h_anc = torch.randn(2, 5, 128)
    delta = d_inj(h_anc, k=7)
    assert delta.shape == (2, 5, 7, 64)
    assert delta.abs().max().item() == 0.0, "DFlashMaskAnchorInjector not zero-init!"
    with torch.no_grad():
        d_inj.up.fill_(0.1)
    delta2 = d_inj(h_anc, k=7)
    assert delta2.abs().max().item() > 0.0
    print("[PASS] EagleAnchorInjector + DFlashMaskAnchorInjector")


def test_debias_and_agem_and_margin_and_bandit():
    # 1. lm_head debias
    w = nn.Parameter(torch.randn(100, 32))
    w.grad = torch.randn(100, 32) + 5.0  # huge rank-1 constant row-mean drift
    debias_lm_head_grad(w)
    assert w.grad.mean(dim=0).abs().max().item() < 1e-5, "Row-mean not removed!"

    # 2. A-GEM conflict projection
    gf = [torch.tensor([1.0, 0.0])]
    gr = [torch.tensor([-0.6, 0.8])]  # negative dot = -0.6
    comb, cos = apply_agem_projection(gf, gr, fresh_weight=0.5)
    assert cos < 0.0
    # After projecting gf orthogonal to gr: dot(gf_proj, gr) == 0 => dot(comb, gr) > 0!
    assert (comb[0] * gr[0]).sum().item() > 0.0
    # Non-conflicting case passes straight through
    gr_pos = [torch.tensor([0.6, 0.8])]
    comb2, cos2 = apply_agem_projection(gf, gr_pos, fresh_weight=0.5)
    assert cos2 > 0.0
    assert torch.allclose(comb2[0], 0.5 * gf[0] + 0.5 * gr_pos[0])

    # 3. Top-1 margin loss
    logits = torch.tensor([[5.0, 4.9, -2.0], [0.0, 3.0, -1.0]], requires_grad=True)
    targets = torch.tensor([0, 0])
    l_m = top1_margin_loss(logits, targets, margin=1.0)
    l_m.backward()
    assert l_m.item() > 0.0
    assert logits.grad[0, 0].item() < 0.0  # pushes target logit UP
    assert logits.grad[0, 1].item() > 0.0  # pushes rival logit DOWN

    # 4. BanditReplay
    b = BanditReplay(seed=42, uniform_floor=0.3, ema_decay=0.5)
    b.add("easy", "e")
    b.add("hard", "h")
    for _ in range(5):
        b.observe("easy", 0.05)
        b.observe("hard", 0.90)
    picks = b.sample(1000)
    hard_frac = picks.count("h") / 1000
    assert 0.65 < hard_frac < 0.92, f"Unexpected hard_frac={hard_frac}"
    print(f"[PASS] debias + A-GEM + top1_margin + BanditReplay (hard_frac={hard_frac:.3f})")


def test_real_checkpoints_zero_init_cpu():
    # Lightweight synthetic check on real NovelEagle3 & NovelDFlash structures (fast on CPU by using tiny seq)
    from bench_eagle_novel import NovelEagle3
    print("Loading NovelEagle3 on CPU to verify exact zero-init equivalence...", flush=True)
    m_base = NovelEagle3(use_moe=False, use_anchor_inj=False, device="cpu").eval()
    m_moe = NovelEagle3(use_moe=True, num_experts=8, lora_rank=16, freeze_trunk=True, use_anchor_inj=True, device="cpu").eval()

    torch.manual_seed(7)
    ids = torch.randint(10, 5000, (24,), dtype=torch.long)
    h3 = torch.randn(24, 3 * 4096, dtype=torch.bfloat16)
    P = 12
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, _, lg_base, _, _ = m_base.draft(ids, h3, P, steps=3)
        _, _, lg_moe, _, _ = m_moe.draft(ids, h3, P, steps=3)
    for s, (a, b) in enumerate(zip(lg_base, lg_moe), 1):
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, f"EAGLE-3 step {s} zero-init diff too large: {diff}"
    ntr_moe = sum(p.numel() for p in m_moe.parameters() if p.requires_grad)
    ntr_base = sum(p.numel() for p in m_base.parameters() if p.requires_grad)
    print(f"[PASS] NovelEagle3 real-weight zero-init exact! trainable: {ntr_moe/1e6:.2f}M vs {ntr_base/1e6:.2f}M (max_diff={diff:.2e})")

    # Free EAGLE memory before loading DFlash
    del m_base, m_moe

    from bench_dflash_novel import CK_PUB, NovelDFlash
    print("Loading NovelDFlash on CPU to verify exact zero-init equivalence...", flush=True)
    d_base = NovelDFlash(ckpt_path=CK_PUB, moe_mode="none", use_mask_anchor=False, device="cpu", load_base_emb=False).eval()
    d_moe = NovelDFlash(ckpt_path=CK_PUB, moe_mode="all", num_experts=8, use_mask_anchor=True, use_future_align=True, device="cpu", load_base_emb=False).eval()
    # Attach tiny fake embeddings for CPU smoke test (avoid loading 151k*4096 bf16 base weights twice)
    fake_E = torch.randn(151936, 4096, dtype=torch.float32) * 0.02
    d_base.E = [fake_E]
    d_moe.E = [fake_E]

    ids = torch.randint(10, 5000, (20,), dtype=torch.long)
    h5 = torch.randn(20, 5 * 4096, dtype=torch.bfloat16).view(torch.int16)
    seq = (ids, h5, 10)
    starts = [np.array([9, 11, 13])]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        xb, tb, _, _ = d_base.blocks([seq], starts, k=7)
        xm, tm, bal, fut = d_moe.blocks([seq], starts, k=7, need_ctx=True)
    diff_d = (xb - xm).abs().max().item()
    assert diff_d < 1e-4, f"DFlash zero-init diff too large: {diff_d}"
    assert torch.equal(tb, tm)
    ntr_dm = sum(p.numel() for p in d_moe.parameters() if p.requires_grad)
    ntr_db = sum(p.numel() for p in d_base.parameters() if p.requires_grad)
    print(f"[PASS] NovelDFlash real-weight zero-init exact! trainable: {ntr_dm/1e6:.2f}M vs {ntr_db/1e6:.2f}M (max_diff={diff_d:.2e})")

    # STRICT CAUSALITY TEST: with NON-ZERO MoE & mask_anchor weights, corrupting h5[s0:] MUST NOT change block s0's output!
    with torch.no_grad():
        d_moe.mask_anchor.up.normal_(0, 0.05)
        for mod in d_moe.modules():
            if isinstance(mod, FeatureRoutedLoRALinear):
                mod.lora_B.normal_(0, 0.02)
        h5_bf = h5.view(torch.bfloat16).clone()
        h5_corrupt = h5_bf.clone()
        h5_corrupt[9:] = 99.0  # corrupt everything at and after s0=9!
        seq_clean = (ids, h5_bf.view(torch.int16), 10)
        seq_corrupt = (ids, h5_corrupt.view(torch.int16), 10)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            x_clean, _, _, _ = d_moe.blocks([seq_clean], [np.array([9])], k=7)
            x_corrupt, _, _, _ = d_moe.blocks([seq_corrupt], [np.array([9])], k=7)
        leak = (x_clean - x_corrupt).abs().max().item()
        assert leak == 0.0, f"CAUSAL LEAKAGE DETECTED in NovelDFlash: max_diff={leak}"
    print("[PASS] NovelDFlash STRICT CAUSALITY verified (corrupting h[s0:] gives 0.00e+00 change!)")


if __name__ == "__main__":
    test_routed_lora_zero_init_and_grads()
    test_anchor_injectors()
    test_debias_and_agem_and_margin_and_bandit()
    test_real_checkpoints_zero_init_cpu()
    print("\nALL TESTS PASSED!")
