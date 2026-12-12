"""EAGLE-3 can only draft the words in its vocabulary. Live learning swaps in the ones the traffic needs."""

import dataclasses

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from livedraft.cli import export
from livedraft.install import Installer
from livedraft.trainer import Trainer
from livedraft.vocab import Vocabulary, predictor
from livedraft.weights import WeightSlots, load_checkpoint, load_words
from test_drafters import make
from test_install import VllmDrafter, weights
from test_training import OPTS, serve, server


def vocabulary(words=(0, 1, 2, 3), size=12):
    return Vocabulary(np.array(words), size)


def test_words_the_traffic_needs_replace_ones_nobody_uses():
    v = vocabulary()
    v.see(np.array([0, 1, 1, 7, 7, 7, 9, 9]))
    assert v.update() == [(3, 7), (2, 9)]  # the most needed word first; of two unused words the rarer, which has the higher id
    assert v.words.tolist() == [0, 1, 9, 7]


def test_a_word_seen_once_gets_no_row():
    v = vocabulary()
    v.see(np.array([7]))
    assert v.update() == []


def test_a_word_is_not_traded_for_one_that_is_used_as_much():
    v = vocabulary()
    v.see(np.array([0, 0, 1, 1, 2, 2, 3, 3, 7, 7, 7]))
    assert v.update() == []  # swapping back and forth would keep retraining rows
    v.see(np.array([7] * 4))
    assert v.update() == [(3, 7)]


def test_ids_outside_the_vocabulary_are_ignored():
    v = vocabulary()
    v.see(np.array([-1, 50, 50]))
    assert v.update() == []


def test_new_rows_are_predicted_from_the_targets_own_head():
    g = torch.Generator().manual_seed(0)
    target, true = torch.randn(400, 8, generator=g), torch.randn(8, 8, generator=g)
    words = torch.arange(300)
    rows = predictor(target, target[words] @ true + 1, words)(torch.tensor([310, 399]))
    assert torch.allclose(rows, target[[310, 399]] @ true + 1, atol=0.1)


def test_a_swapped_word_starts_from_its_prediction_and_is_then_learned():
    m, _ = make("eagle3")
    head, n = m.lm_head.weight, m.lm_head.weight.shape[0]
    old = int((m.target_to_draft == 2).nonzero()[0, 0])
    missing = int((m.target_to_draft < 0).nonzero()[0, 0])
    opt = torch.optim.AdamW(m.trainable().values(), lr=1e-3)
    (head ** 2).sum().backward()
    opt.step()
    m.swap([(2, missing)], torch.full((1, head.shape[1]), 0.5), opt)
    assert m.target_to_draft[old] == -1 and m.target_to_draft[missing] == 2
    assert head.shape[0] == n and (head[2] == 0.5).all()
    assert (opt.state[head]["exp_avg"][2] == 0).all() and (opt.state[head]["exp_avg"][3] != 0).any()


def test_the_servers_get_the_words_together_with_the_weights(tmp_path):
    words = torch.arange(10)
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d", words=words)
    drafter = VllmDrafter(weights(0))
    drafter.draft_id_to_target_id = nn.Parameter(torch.zeros(10, dtype=torch.long), requires_grad=False)
    inst, live = Installer(drafter, slots, weights(0)), drafter.draft_id_to_target_id
    words[4] = 77
    slots.publish(weights(1), words)
    assert inst.stage() and live[4] == 0
    inst.commit()
    assert matches_weights(drafter) and live.tolist() == [0, 0, 0, 0, 73, 0, 0, 0, 0, 0]  # vLLM stores word - row
    assert slots.read_words().tolist() == words.tolist()


def matches_weights(drafter):
    d = VllmDrafter(weights(1))
    return torch.equal(drafter.lm_head.weight, d.lm_head.weight)


def test_a_drafter_with_the_whole_vocabulary_has_no_words(tmp_path):
    slots = WeightSlots.create(tmp_path / "w", weights(0), drafter="d")
    assert slots.read_words() is None
    inst = Installer(VllmDrafter(weights(0)), slots, weights(0))
    slots.publish(weights(1))
    assert inst.stage() and inst.commit() == 1


@pytest.mark.parametrize("rank", [0, 8])
def test_the_drafter_learns_words_it_could_not_draft(tmp_path, rank):
    opts = dataclasses.replace(OPTS, lora_rank=rank)
    m, width = make("eagle3")  # can draft even words only
    m.target_head = torch.randn(50, 32)
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d", words=m.words.clone())
    tr = Trainer(tmp_path, m, slots, opts, device="cpu")
    _, cap = server(tmp_path, width=width)
    for i in range(12):
        serve(cap, f"r{i}", "x", width=width, odd=True)
        cap.flush()
        tr.read()
        tr.step()
    words = slots.read_words()
    assert set(range(1, 40, 2)) <= set(words) and len(set(words)) == 20
    again, _ = make("eagle3")
    Trainer(tmp_path, again, slots, opts, device="cpu")  # a restarted trainer goes on with the same words
    assert again.words.tolist() == words.tolist() and (again.target_to_draft[torch.tensor(words)] == torch.arange(20)).all()


def test_the_vocabulary_can_be_left_alone(tmp_path):
    m, _ = make("eagle3")
    m.target_head = torch.randn(50, 32)
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d", words=m.words.clone())
    assert Trainer(tmp_path, m, slots, dataclasses.replace(OPTS, words=0), device="cpu").vocab is None


def test_export_writes_the_new_words(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    save_file({"lm_head.weight": torch.zeros(3, 4).bfloat16(), "d2t": torch.tensor([0, 1, 2]), "t2d": torch.tensor([True, False, True, False, True, False])}, d / "model.safetensors")
    assert load_words(d).tolist() == [0, 2, 4]
    slots = WeightSlots.create(tmp_path / "root" / "weights", load_checkpoint(d), drafter="d", words=load_words(d))
    slots.publish({"lm_head.weight": torch.ones(3, 4)}, np.array([0, 5, 4]))
    export(tmp_path / "root", tmp_path / "out", drafter_dir=d)
    assert load_words(tmp_path / "out").tolist() == [0, 5, 4]
    assert load_file(tmp_path / "out" / "model.safetensors")["t2d"].tolist() == [True, False, False, False, True, True]
