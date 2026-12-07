import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from livedraft.cli import export, find_server
from livedraft.server import ServerDir
from livedraft.weights import WeightSlots, load_checkpoint


def drafter(path):
    path.mkdir()
    save_file({"fc.weight": torch.zeros(2, 4).bfloat16(), "embed_tokens.weight": torch.ones(5, 2).bfloat16(), "d2t": torch.arange(3)}, path / "model.safetensors")
    (path / "config.json").write_text('{"x": 1}')
    return path


def test_export_writes_a_drafter_with_the_learned_weights(tmp_path):
    d = drafter(tmp_path / "d")
    slots = WeightSlots.create(tmp_path / "root" / "weights", load_checkpoint(d), drafter="d")
    slots.publish({"fc.weight": torch.full((2, 4), 3.0)})
    assert export(tmp_path / "root", tmp_path / "out", drafter_dir=d) == 1
    got = load_file(tmp_path / "out" / "model.safetensors")
    assert got["fc.weight"].tolist() == [[3.0] * 4] * 2
    assert got["embed_tokens.weight"].sum() == 10 and got["d2t"].tolist() == [0, 1, 2]
    assert json.loads((tmp_path / "out" / "config.json").read_text()) == {"x": 1}


def test_export_does_not_overwrite(tmp_path):
    d = drafter(tmp_path / "d")
    WeightSlots.create(tmp_path / "root" / "weights", load_checkpoint(d), drafter="d")
    with pytest.raises(FileExistsError):
        export(tmp_path / "root", d, drafter_dir=d)


def test_the_trainer_learns_what_to_train_from_a_running_server(tmp_path):
    assert find_server(tmp_path) is None
    s = ServerDir.create(tmp_path, rows=8, width=4, method="eagle3", k=3)
    assert find_server(tmp_path) is None
    s.announce()
    assert find_server(tmp_path)["method"] == "eagle3"
    s.close()
    assert find_server(tmp_path) is None
