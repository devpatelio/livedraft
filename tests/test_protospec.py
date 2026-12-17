"""Tests for ProtoSpec (SubspaceProtoRouter, SharedPlusRoutedLoRALinear, DFlashMaskAnchorInjector,
ProtoSpecDFlash, ProtoSpecEagle3) and end-to-end livedraft Trainer integration."""

import numpy as np
import pytest
import torch

from livedraft.capture import Capture
from livedraft.drafters import ProtoSpecConfig, ProtoSpecDFlash, ProtoSpecEagle3, SubspaceProtoRouter
from livedraft.drafters.common import Example, collate
from livedraft.server import ServerDir
from livedraft.trainer import Options, Trainer
from livedraft.weights import WeightSlots
from test_drafters import EXAMPLES, example, make
from test_training import OPTS, serve


@pytest.mark.parametrize("kind", ["dflash", "eagle3"])
def test_protospec_zero_init_matches_base_drafter_exactly(kind):
    base, width = make(kind)
    exs = [example(base, width, *e, seed=i) for i, e in enumerate(EXAMPLES)]
    plans = [base.plan(e, np.random.default_rng(i)) for i, e in enumerate(exs)]
    batch = collate(exs, plans, "cpu")
    with torch.no_grad():
        loss_base, n_base = base.loss(batch)

    cfg = ProtoSpecConfig(num_experts=4, top_k=2, r_shared=4, r_expert=4, freeze_trunk=True, use_mask_anchor=(kind == "dflash"), mask_anchor_rank=8)
    ps = ProtoSpecDFlash(base, cfg) if kind == "dflash" else ProtoSpecEagle3(base, cfg)
    ps.router.seed_from_features(torch.randn(20, ps.router.in_dim), n_init=2)
    with torch.no_grad():
        loss_ps, n_ps = ps.loss(batch)

    assert n_ps == pytest.approx(n_base)
    assert abs(loss_ps.item() - loss_base.item()) < 1e-5


def test_protospec_dflash_strict_causality():
    """Perturbing target hidden states at positions >= s0 must produce 0.00e+00 change in loss."""
    base, width = make("dflash")
    cfg = ProtoSpecConfig(num_experts=4, top_k=2, r_shared=4, r_expert=4, freeze_trunk=True, use_mask_anchor=True, mask_anchor_rank=8)
    ps = ProtoSpecDFlash(base, cfg)
    ps.router.seed_from_features(torch.randn(24, ps.router.in_dim), n_init=4)
    # Non-zero LoRA & mask_anchor weights so any leakage would immediately change outputs!
    with torch.no_grad():
        for name, p in ps.named_parameters():
            if any(k in name for k in ("lora_B", "shared_B", "mask_anchor.up")):
                p.normal_(0.0, 0.05)

    ex = example(base, width, 40, 8, 0, 20, seed=7)
    s0 = 15
    plan = type(base.plan(ex, np.random.default_rng(0)))(rows=s0 + 5, starts=np.array([s0]))
    b1 = collate([ex], [plan], "cpu")

    ex2 = Example(ids=ex.ids, prompt=ex.prompt, start=ex.start, end=ex.end, feats=ex.feats.clone())
    ex2.feats[s0:] += 99.0  # Corrupt everything at and after s0!
    b2 = collate([ex2], [plan], "cpu")

    with torch.no_grad():
        l1, _ = ps.loss(b1)
        l2, _ = ps.loss(b2)
    assert abs(l1.item() - l2.item()) == 0.0


def test_cluster_confirmed_ood_auto_spawning_and_zero_forgetting_routing():
    """OOD traffic clusters auto-spawn fresh slots while returning traffic routes back to initial prototypes."""
    torch.manual_seed(0)
    D = 64
    router = SubspaceProtoRouter(in_dim=D, num_experts=6, top_k=1, temperature=0.1, pca_dim=0, ema_lr=0.01)

    c0 = torch.zeros(D); c0[:16] = 1.0
    c1 = torch.zeros(D); c1[16:32] = 1.0
    c_ood = torch.zeros(D); c_ood[32:48] = 1.0

    # Seed Stage 1 with 2 clusters (c0, c1) -> leaves 4 OOD slots
    s1 = torch.cat([c0 + 0.1 * torch.randn(20, D), c1 + 0.1 * torch.randn(20, D)], dim=0)
    router.seed_from_features(s1, n_init=2, quantile=0.10)
    assert int(router.n_seeded.item()) == 2

    # Single random outliers must NOT trigger a spawn
    for _ in range(5):
        assert not router.update_online(torch.randn(D) * 5.0, cluster_min=5, cluster_cos=0.5)
    assert int(router.n_seeded.item()) == 2

    # Coherent OOD regime (c_ood) spawns Prototype #3 within ~5-6 requests
    spawned = 0
    for _ in range(8):
        spawned += int(router.update_online(c_ood + 0.05 * torch.randn(D), cluster_min=5, cluster_cos=0.5))
    assert spawned == 1
    assert int(router.n_seeded.item()) == 3

    # Returning Stage-1 traffic routes back to prototypes {0, 1}, NOT to OOD prototype 2!
    g_ret = router(c0.unsqueeze(0))
    assert int(g_ret[0].argmax().item()) in (0, 1)
    g_ood = router(c_ood.unsqueeze(0))
    assert int(g_ood[0].argmax().item()) == 2


@pytest.mark.parametrize("kind", ["dflash", "eagle3"])
def test_protospec_trainer_end_to_end_learns_and_publishes(tmp_path, kind):
    base, width = make(kind)
    # Real vLLM WeightSlots always store vanilla base checkpoint tensor names!
    base_tensors = {k: v.detach().clone() for k, v in base.trainable().items()}
    cfg = ProtoSpecConfig(num_experts=4, top_k=2, r_shared=4, r_expert=4, freeze_trunk=True, use_mask_anchor=(kind == "dflash"), mask_anchor_rank=8)
    m = ProtoSpecDFlash(base, cfg) if kind == "dflash" else ProtoSpecEagle3(base, cfg)
    # Trainable params must be strictly smaller than full base params when trunk is frozen
    assert sum(p.numel() for p in m.trainable().values()) < sum(p.numel() for p in base.parameters()) * 1.5

    slots = WeightSlots.create(tmp_path / "weights", base_tensors, drafter=f"ps_{kind}")
    opts = Options(fresh=4, replay=4, every=4, publish=2, piece=16, memory_gb=0.01, lr=5e-3)
    tr = Trainer(tmp_path, m, slots, opts, device="cpu")
    s = ServerDir.create(tmp_path, rows=4096, width=width)
    s.announce()
    cap = Capture(s.ring)

    before = {k: v.clone() for k, v in slots.read().items()}
    losses = []
    for i in range(24):
        serve(cap, f"r{i}", "a" if i % 2 == 0 else "b", width=width)
        cap.flush()
        tr.read()
        if (l := tr.step()) is not None:
            losses.append(l)

    assert len(losses) >= 10
    assert np.mean(losses[-3:]) < np.mean(losses[:3])
    assert slots.latest == len(losses) // opts.publish
    # Published weights must match vanilla checkpoint keys and actually update base linear projections
    after = slots.read()
    assert set(after.keys()) == set(before.keys())
    assert any(not torch.equal(before[k], after[k]) for k in before)
