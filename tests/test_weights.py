import pytest
import torch

from livedraft.weights import WeightSlots


def tensors(v=0.0):
    return {"b": torch.full((2, 3), v), "a": torch.full((4,), v + 1)}


def test_starts_from_the_given_weights_at_version_zero(tmp_path):
    WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    w = WeightSlots.open(tmp_path / "w")
    assert w.latest == 0
    assert torch.equal(w.read()["a"], torch.ones(4, dtype=torch.bfloat16))


def test_publish_is_visible_to_readers(tmp_path):
    w = WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    r = WeightSlots.open(tmp_path / "w")
    assert w.publish(tensors(5.0)) == 1
    assert r.latest == 1
    assert r.read()["b"][1, 2] == 5


def test_reader_can_tell_that_a_slot_was_reused(tmp_path):
    w = WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    w.publish(tensors(1.0))
    assert w.intact(1)
    w.publish(tensors(2.0))
    assert w.intact(1)
    w.publish(tensors(3.0))  # same slot as version 1
    assert not w.intact(1)


def test_create_reuses_an_existing_directory(tmp_path):
    w = WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    w.publish(tensors(4.0))
    again = WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    assert again.latest == 1 and again.read()["b"][0, 0] == 4


def test_another_drafter_is_refused(tmp_path):
    WeightSlots.create(tmp_path / "w", tensors(), drafter="d")
    with pytest.raises(ValueError, match="other"):
        WeightSlots.create(tmp_path / "w", tensors(), drafter="other")
