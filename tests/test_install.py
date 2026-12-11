import pytest
import torch
import torch.nn as nn

from livedraft.install import Installer
from livedraft.weights import WeightSlots

CKPT = {
    "fc.weight": (4, 8),
    "layers.0.self_attn.q_proj.weight": (4, 8),
    "layers.0.self_attn.k_proj.weight": (2, 8),
    "layers.0.self_attn.v_proj.weight": (2, 8),
    "layers.0.self_attn.k_norm.weight": (2,),
    "layers.0.mlp.gate_proj.weight": (6, 4),
    "layers.0.mlp.up_proj.weight": (6, 4),
    "lm_head.weight": (10, 4),
}


def weights(seed):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(s, generator=g).bfloat16() for k, s in CKPT.items()}


def holder(*shape):
    m = nn.Module()
    m.weight = nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False)
    return m


class VllmDrafter(nn.Module):
    """Laid out the way vLLM lays out a drafter: fused q/k/v and gate/up, padded output head, fused context K/V."""

    def __init__(self, w):
        super().__init__()
        layer, self.model = nn.Module(), nn.Module()
        layer.self_attn, layer.mlp = nn.Module(), nn.Module()
        a = layer.self_attn
        a.qkv_proj, a.k_norm, a.q_size, a.kv_size = holder(8, 8), holder(2), 4, 2
        layer.mlp.gate_up_proj = holder(12, 4)
        self.model.layers, self.model.fc, self.lm_head = nn.ModuleList([layer]), holder(4, 8), holder(16, 4)
        a.qkv_proj.weight.data = torch.cat([w[f"layers.0.self_attn.{x}_proj.weight"] for x in "qkv"])
        a.k_norm.weight.data = w["layers.0.self_attn.k_norm.weight"].clone()
        layer.mlp.gate_up_proj.weight.data = torch.cat([w[f"layers.0.mlp.{x}_proj.weight"] for x in ("gate", "up")])
        self.model.fc.weight.data = w["fc.weight"].clone()
        self.lm_head.weight.data[:10] = w["lm_head.weight"]
        self.model._fused_kv_weight = a.qkv_proj.weight[4:].clone()
        self.model._k_norm_weights = a.k_norm.weight[None].clone()


def matches(drafter, w):
    want = VllmDrafter(w)
    ok = all(torch.equal(p, q) for p, q in zip(drafter.parameters(), want.parameters()))
    return ok and all(torch.equal(getattr(drafter.model, k), getattr(want.model, k)) for k in ("_fused_kv_weight", "_k_norm_weights"))


def setup(tmp_path):
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    drafter = VllmDrafter(weights(0))
    return slots, drafter, Installer(drafter, slots, weights(0))


def test_published_weights_reach_every_part_of_the_drafter(tmp_path):
    slots, drafter, inst = setup(tmp_path)
    fused = drafter.model._fused_kv_weight
    slots.publish(weights(1))
    assert inst.stage() and matches(drafter, weights(0))  # not visible before the engine is between steps
    assert inst.commit() == 1
    assert matches(drafter, weights(1))
    assert drafter.model._fused_kv_weight is fused  # captured CUDA graphs read this very tensor


def test_nothing_happens_without_a_new_version(tmp_path):
    _, drafter, inst = setup(tmp_path)
    assert not inst.stage()
    assert inst.commit() is None


def test_a_late_server_catches_up_with_the_newest_version(tmp_path):
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    slots.publish(weights(1))
    slots.publish(weights(2))
    drafter = VllmDrafter(weights(0))
    inst = Installer(drafter, slots, weights(0))
    inst.stage()
    assert inst.commit() == 2 and matches(drafter, weights(2))


def test_an_unexpected_layout_is_refused_at_startup(tmp_path):
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    drafter = VllmDrafter(weights(0))
    drafter.model.layers[0].self_attn.q_size = 2  # we would write q, k and v to the wrong rows
    with pytest.raises(RuntimeError, match="q_proj|k_proj|v_proj"):
        Installer(drafter, slots, weights(0))


def test_a_small_staging_buffer_installs_a_version_piece_by_piece(tmp_path):
    """The spare GPU copy is one chunk, not the whole drafter, so it does not take memory from vLLM's KV cache."""
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    drafter = VllmDrafter(weights(0))
    inst = Installer(drafter, slots, weights(0), chunk=40)
    assert inst.staging.numel() == 40 < slots.size
    slots.publish(weights(1))
    pieces = 0
    while True:
        assert inst.stage()
        pieces += 1
        if (v := inst.commit()) is not None:
            break
        assert inst.version == 0
    assert v == 1 and inst.version == 1 and pieces == -(-slots.size // 40)
    assert matches(drafter, weights(1))
    assert not inst.stage()


def test_a_newer_version_mid_install_restarts_from_it(tmp_path):
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    drafter = VllmDrafter(weights(0))
    inst = Installer(drafter, slots, weights(0), chunk=40)
    slots.publish(weights(1))
    inst.stage()
    assert inst.commit() is None
    slots.publish(weights(2))
    while (v := (inst.stage(), inst.commit())[1]) is None:
        pass
    assert v == 2 and matches(drafter, weights(2))
