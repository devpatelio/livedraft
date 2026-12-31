"""Capture, assembly, training and publishing together, on a tiny drafter and made-up servers."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from livedraft.capture import Capture, adapter_key
from livedraft.server import ServerDir, live_servers
from livedraft.trainer import Options, Trainer
from livedraft.weights import WeightSlots
from test_drafters import make

OPTS = Options(fresh=4, replay=4, every=4, publish=2, piece=16, memory_gb=0.01, lr=3e-3)


def server(root, width=96):
    s = ServerDir.create(root, rows=4096, width=width)
    s.announce()
    return s, Capture(s.ring)


def serve(cap, rid, adapter, n=80, prompt=6, width=96, odd=False):
    """A 'target model' whose output counts up by 2 and whose hidden states show the current token."""
    ids = np.arange(n) * 2 % 40 + odd
    emb = torch.randn(50, width // 2, generator=torch.Generator().manual_seed(1)).bfloat16()
    aux = lambda t: [emb[t], emb[t] * 0.5]
    cap.start(rid, prompt, adapter)
    for a, b in [(0, prompt)] + [(i, i + 1) for i in range(prompt, n)]:
        t = torch.tensor(ids[a:b])
        cap.rows([rid], np.array([0, b - a]), t, torch.arange(a, b), aux(t))
    cap.finish(rid)


def trainer(root, kind="eagle3"):
    m, width = make(kind)
    slots = WeightSlots.create(root / "weights", m.trainable(), drafter="d")
    return m, width, slots, Trainer(root, m, slots, OPTS, device="cpu")


@pytest.mark.parametrize("kind", ["eagle3", "dflash"])
def test_the_drafter_learns_from_what_the_servers_serve(tmp_path, kind):
    m, width, slots, tr = trainer(tmp_path, kind)
    before = {k: v.clone() for k, v in slots.read().items()}
    sa, a = server(tmp_path, width=width)
    sb, b = server(tmp_path, width=width)
    losses = []
    for i in range(30):
        serve(a, f"r{i}", "x", width=width)
        serve(b, f"r{i}", "y", width=width)
        a.flush(), b.flush()
        tr.read()
        if (l := tr.step()) is not None:
            losses.append(l)
    assert len(losses) >= 20
    assert np.mean(losses[-5:]) < 0.5 * np.mean(losses[:5])
    assert slots.latest == len(losses) // OPTS.publish
    assert any(not torch.equal(before[k], v) for k, v in slots.read().items())
    assert set(tr.replay.by) == {adapter_key("x"), adapter_key("y")}


def test_too_little_traffic_trains_nothing(tmp_path):
    _, width, slots, tr = trainer(tmp_path)
    _, a = server(tmp_path, width=width)
    serve(a, "r", "x", n=30, width=width)
    a.flush()
    tr.read()
    assert tr.step() is None and slots.latest == 0


def test_a_server_that_fell_behind_loses_only_its_own_requests(tmp_path):
    _, width, slots, tr = trainer(tmp_path)
    s, a = server(tmp_path, width=width)
    tr.read()
    for i in range(200):  # overruns the 4096-row ring before the trainer reads it
        serve(a, f"r{i}", "x", width=width)
    a.flush()
    tr.read()
    while tr.step() is not None:
        pass
    for p in tr.replay.by.get(next(iter(tr.replay.by), 0), []):
        n = p.req.confirmed
        assert (p.req.tokens(n) == (np.arange(n) * 2 % 40)).all()


def test_training_resumes_from_the_published_weights(tmp_path):
    m, width, slots, tr = trainer(tmp_path)
    new = {k: v + 1 for k, v in slots.read().items()}
    slots.publish(new)
    m2, *_ = make("eagle3")
    Trainer(tmp_path, m2, slots, OPTS, device="cpu")
    for k, p in m2.trainable().items():
        assert torch.allclose(p.detach(), new[k].float())


def test_leftovers_of_dead_servers_are_removed(tmp_path):
    s, _ = server(tmp_path)
    assert live_servers(tmp_path) == [s.path]
    s.close()
    assert live_servers(tmp_path) == []
    t, _ = server(tmp_path)
    assert not s.path.exists() and live_servers(tmp_path) == [t.path]


def test_a_trainer_that_shares_a_gpu_waits_until_the_server_has_room(tmp_path, monkeypatch):
    _, width, _, tr = trainer(tmp_path)
    _, a = server(tmp_path, width=width)
    serve(a, "r", "x", width=width)
    a.flush()
    tr.read()
    crowded, slept = [True, True, False], []
    tr.shared = SimpleNamespace(crowded=lambda: crowded.pop(0) if crowded else False)
    monkeypatch.setattr("livedraft.trainer.time.sleep", slept.append)
    assert tr.step() is not None
    assert len(slept) == 2 and not crowded


def feed(tr, cap, n, width, k=0):
    for i in range(n):
        serve(cap, f"f{k}-{i}", "x", width=width)
    cap.flush()
    tr.read()


def test_adapt_then_freeze_publishes_its_last_step_and_stops_the_capture(tmp_path):
    m, width = make("eagle3")
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, replace(OPTS, stop_after=3), device="cpu")
    s = ServerDir.create(tmp_path, rows=4096, width=width)
    s.announce()
    cap, k = Capture(s.ring, root=tmp_path), 0
    while not tr.done():
        feed(tr, cap, 1, width, k := k + 1)
        tr.step()
    assert tr.steps == 3 and slots.latest == 2  # after step 2, and the last one
    assert torch.equal(slots.read()["fc.weight"], m.trainable()["fc.weight"].detach().to(slots.read()["fc.weight"].dtype))
    seen = tr.pieces
    feed(tr, cap, 5, width, k + 1)
    while tr.inbox:
        tr.inbox.popleft()
        seen += 1
    assert seen == tr.pieces and not cap.uids


def test_bursts_wait_for_their_time_and_publish_once(tmp_path, monkeypatch):
    m, width = make("eagle3")
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, replace(OPTS, period=100.0, burst=5), device="cpu")
    _, cap = server(tmp_path, width=width)
    now = [0.0]
    monkeypatch.setattr("livedraft.trainer.time.monotonic", lambda: now[0])
    feed(tr, cap, 6, width)
    assert tr.step() is None and tr.steps == 0
    now[0] = 101.0
    losses = [tr.step() for _ in range(7)]
    assert sum(l is not None for l in losses) == 5 and tr.steps == 5 and slots.latest == 1
    now[0] = 150.0
    feed(tr, cap, 6, width, 1)
    assert tr.step() is None
    now[0] = 201.0
    assert tr.step() is not None


def test_words_only_leaves_the_weights_alone(tmp_path):
    m, width = make("eagle3")
    slots = WeightSlots.create(tmp_path / "weights", m.trainable(), drafter="d")
    tr = Trainer(tmp_path, m, slots, replace(OPTS, words_only=1), device="cpu")
    before = {k: v.clone() for k, v in slots.read().items()}
    _, cap = server(tmp_path, width=width)
    for i in range(8):
        feed(tr, cap, 1, width, i)
        tr.step()
    assert tr.steps >= 4 and slots.latest == tr.steps // OPTS.publish
    assert all(torch.equal(before[k], v) for k, v in slots.read().items())
