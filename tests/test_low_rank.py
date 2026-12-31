"""Training small low-rank matrices in place of the whole drafter."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from livedraft.drafters.common import collate
from livedraft.drafters.low_rank import add_low_rank
from livedraft.trainer import Trainer
from livedraft.weights import WeightSlots
from test_drafters import EXAMPLES, example, make
from test_training import OPTS, serve, server

LOW_RANK = replace(OPTS, lora_rank=8, lora_lr=2e-2)


def loss(m, width):
    exs = [example(m, width, *e, seed=i) for i, e in enumerate(EXAMPLES)]
    return m.loss(collate(exs, [m.plan(e, np.random.default_rng(i)) for i, e in enumerate(exs)], "cpu"))[0]


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_the_published_weights_draft_like_the_trained_ones(kind):
    m, width = make(kind)
    names, before = set(m.trainable()), loss(m, width).item()
    params, merged = add_low_rank(m, 8)
    assert loss(m, width).item() == pytest.approx(before, rel=1e-5)  # new matrices change nothing yet
    with torch.no_grad():
        for p in params.values():
            p.add_(torch.randn_like(p) * 0.05)
    plain, _ = make(kind)
    with torch.no_grad():
        for n, p in plain.trainable().items():
            p.copy_(merged[n])
    trained = loss(m, width).item()
    assert trained == pytest.approx(loss(plain, width).item(), rel=1e-4)
    assert trained != pytest.approx(before, rel=1e-3)
    assert names <= set(dict(m.named_parameters()))  # every tensor of the checkpoint can still be published


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_only_the_small_matrices_and_the_output_layer_are_trained(kind):
    m, width = make(kind)
    params, _ = add_low_rank(m, 8)
    whole = {n for n in params if n.rpartition(".")[2] not in ("lora_A", "lora_B")}
    assert whole == ({"lm_head.weight"} if kind == "eagle3" else set())  # its rows change words
    assert params["fc.lora_A"].shape[0] == 8 and params["layers.0.mlp.up_proj.lora_A"].shape[0] == 4
    loss(m, width).backward()
    assert all((p.grad is not None) == p.requires_grad for p in m.parameters())


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_the_drafter_still_learns(tmp_path, kind):
    m, width = make(kind)
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, LOW_RANK, device="cpu")
    before = {k: v.clone() for k, v in slots.read().items()}
    _, a = server(tmp_path, width=width)
    losses = []
    for i in range(60):
        serve(a, f"r{i}", "x", width=width)
        a.flush()
        tr.read()
        if (l := tr.step()) is not None:
            losses.append(l)
    assert np.mean(losses[-5:]) < 0.5 * np.mean(losses[:5])
    assert slots.latest == len(losses) // OPTS.publish
    assert any(not torch.equal(before[k], v) for k, v in slots.read().items())


def test_each_kind_of_weight_has_its_own_learning_rate(tmp_path):
    m, _ = make("eagle3")
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, LOW_RANK, device="cpu")
    rate = {id(p): g["lr"] for g in tr.opt.param_groups for p in g["params"]}
    assert rate[id(m.lm_head.weight)] == LOW_RANK.lr
    assert {rate[id(p)] for n, p in tr.params.items() if "lora_" in n} == {LOW_RANK.lora_lr}
    assert len(rate) == len(tr.params)


def test_a_lora_per_adapter_trains_only_on_its_adapter_and_is_published_as_a_file(tmp_path):
    m, width = make("dflash")
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, replace(LOW_RANK, bank=1), device="cpu")
    before = {k: v.clone() for k, v in slots.read().items()}
    _, a = server(tmp_path, width=width)
    losses = []
    for i in range(60):
        serve(a, f"r{i}", "x" if i % 2 else "y", width=width, odd=i % 2 == 1)
        a.flush()
        tr.read()
        if (l := tr.step()) is not None:
            losses.append(l)
    assert np.mean(losses[-5:]) < 0.5 * np.mean(losses[:5])
    assert len(tr.banks) == 2 and slots.latest == 0  # one LoRA per adapter; the shared weights are never published
    assert all(torch.equal(before[k], v) for k, v in slots.read().items())
    v = int((tmp_path / "bank.version").read_text())
    data = torch.load(tmp_path / f"bank_{v}.pt")
    assert len(data) == 2 and set(next(iter(data.values()))) == set(tr.low_rank)
    (x, y) = data.values()
    assert any(not torch.equal(x[n][1], y[n][1]) for n in x)  # the two adapters learned different changes
