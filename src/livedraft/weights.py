"""Drafter weights in shared memory: the trainer publishes, any number of servers install.

Two slots hold the two newest versions as flat bfloat16. Version v lives in slot v % 2, so a server that is still
copying the previous version is not disturbed; if it is slower than that, `intact` tells it to start over.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch


def load_checkpoint(path) -> dict[str, torch.Tensor]:
    """The parts of a drafter checkpoint that get trained: all but the token embedding and the vocabulary maps."""
    from safetensors.torch import load_file

    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {path}")
    out = {}
    for f in files:
        out |= load_file(str(f))
    return {k: v for k, v in out.items() if v.is_floating_point() and "embed_tokens" not in k}


def load_words(path) -> torch.Tensor | None:
    """The word each output row of a drafter checkpoint stands for, if it does not have all of the target's."""
    from safetensors.torch import load_file

    for f in sorted(Path(path).glob("*.safetensors")):
        offsets = load_file(str(f)).get("d2t")
        if offsets is not None:
            return offsets.long() + torch.arange(len(offsets))
    return None


class WeightSlots:
    def __init__(self, path: Path):
        self.path = Path(path)
        meta = json.loads((self.path / "layout.json").read_text())
        self.drafter, self.size, self.layout = meta["drafter"], meta["size"], meta["tensors"]
        self.head = np.memmap(self.path / "head.bin", dtype=np.int64, mode="r+", shape=(3,))  # latest, slot 0, slot 1
        self.slots = [
            torch.from_file(str(self.path / f"slot{s}.bin"), shared=True, size=self.size, dtype=torch.bfloat16)
            for s in (0, 1)
        ]
        n = meta.get("words", 0)  # output rows whose words may change
        self.words = [np.memmap(self.path / f"words{s}.bin", dtype=np.int64, mode="r+", shape=(n,)) for s in (0, 1)] if n else None

    @classmethod
    def create(cls, path, tensors: dict[str, torch.Tensor], drafter: str, words: torch.Tensor | None = None) -> "WeightSlots":
        """Open the slots in `path`, first creating them from `tensors` if nobody has yet."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (path / "layout.json").exists():
                layout, size = [], 0
                for name in sorted(tensors):
                    layout.append([name, size, list(tensors[name].shape)])
                    size += tensors[name].numel()
                for s in (0, 1):
                    x = torch.from_file(str(path / f"slot{s}.bin"), shared=True, size=size, dtype=torch.bfloat16)
                    for name, off, _ in layout:
                        x[off : off + tensors[name].numel()].copy_(tensors[name].flatten().bfloat16())
                    if words is not None:
                        words.numpy().astype(np.int64).tofile(path / f"words{s}.bin")
                np.array([0, 0, -1], dtype=np.int64).tofile(path / "head.bin")
                tmp = path / "layout.json.tmp"
                tmp.write_text(json.dumps(dict(drafter=drafter, size=size, tensors=layout, words=0 if words is None else len(words))))
                os.rename(tmp, path / "layout.json")
        slots = cls(path)
        if slots.drafter != drafter:
            raise ValueError(f"{path} holds weights of {slots.drafter!r}, not of {drafter!r}; use another directory")
        return slots

    @classmethod
    def open(cls, path) -> "WeightSlots":
        return cls(path)

    @property
    def latest(self) -> int:
        return int(self.head[0])

    def intact(self, version: int) -> bool:
        return int(self.head[1 + version % 2]) == version

    def publish(self, params: dict[str, torch.Tensor], words=None) -> int:
        v = self.latest + 1
        s = v % 2
        self.head[1 + s] = -1
        for name, off, shape in self.layout:
            p = params[name].detach()
            if list(p.shape) != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {list(p.shape)}")
            self.slots[s][off : off + p.numel()].copy_(p.bfloat16().flatten())
        if self.words is not None:
            self.words[s][:] = self.words[(v - 1) % 2] if words is None else np.asarray(words)
        self.head[1 + s] = v
        self.head[0] = v
        return v

    def read_words(self) -> np.ndarray | None:
        """The newest version's words."""
        while self.words is not None:
            v = self.latest
            x = np.array(self.words[v % 2])
            if self.intact(v):
                return x
        return None

    def read(self, version: int | None = None) -> dict[str, torch.Tensor]:
        """A copy of one version (the newest by default)."""
        while True:
            v = self.latest if version is None else version
            x = self.slots[v % 2].clone()
            if self.intact(v):
                return {n: x[o : o + int(np.prod(sh))].view(sh) for n, o, sh in self.layout}
            if version is not None:
                raise ValueError(f"version {version} has been replaced")
