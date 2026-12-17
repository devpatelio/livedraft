"""Pieces shared by both drafters. Examples have very different lengths, so everything that can be is kept packed (one
row per real token, no padding); only the attention's keys and values are padded."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass
class Example:
    """Learn to draft output tokens start..end of one request, given everything before them."""

    ids: np.ndarray  # prompt and output so far, cut a few tokens after `end`
    prompt: int
    start: int
    end: int
    feats: torch.Tensor | None = None  # target hidden states, at least `plan.rows` of them


@dataclass
class Plan:
    rows: int  # how many leading rows of hidden states this example reads
    starts: np.ndarray  # positions drafted from


@dataclass
class Batch:
    feats: torch.Tensor  # [total rows, width]
    row_of: torch.Tensor  # example of each row
    row_pos: torch.Tensor  # position of each row
    rows: list[int]
    ids: torch.Tensor  # all examples' tokens, concatenated
    id_start: torch.Tensor  # where each example's tokens begin
    id_len: torch.Tensor
    starts: list[np.ndarray]
    prompts: torch.Tensor | None = None  # prompt length per example (for output-only causal routing)


def target_tensor(target_dir, name: str) -> torch.Tensor | None:
    """One of the target's weights, or None if it has no such weight."""
    from safetensors import safe_open

    index = Path(target_dir) / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    with safe_open(str(Path(target_dir) / files.get(name, "model.safetensors")), "pt") as f:
        return f.get_tensor(name).bfloat16() if name in f.keys() else None


def collate(examples: list[Example], plans: list[Plan], device, feats: torch.Tensor | None = None) -> Batch:
    to = lambda x: torch.as_tensor(np.asarray(x)).to(device, non_blocking=True)
    rows = [p.rows for p in plans]
    lens = [len(e.ids) for e in examples]
    if feats is None:
        feats = torch.cat([e.feats[:n] for e, n in zip(examples, rows)]).to(device)
    return Batch(
        feats=feats,
        row_of=to(np.repeat(np.arange(len(rows)), rows)),
        row_pos=to(np.concatenate([np.arange(n) for n in rows])),
        rows=rows,
        ids=to(np.concatenate([np.asarray(e.ids, dtype=np.int64) for e in examples])),
        id_start=to(np.cumsum([0] + lens[:-1])),
        id_len=to(lens),
        starts=[p.starts for p in plans],
        prompts=to([e.prompt for e in examples]),
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class MLP(nn.Module):
    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def inv_freq(dim: int, theta: float) -> torch.Tensor:
    return 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)


def apply_rope(freq, x, pos):
    """x [n, heads, dim], pos [n]."""
    f = pos.float()[:, None] * freq
    f = torch.cat([f, f], -1)[:, None]
    a, b = x.chunk(2, -1)
    return x * f.cos().to(x.dtype) + torch.cat([-b, a], -1) * f.sin().to(x.dtype)


def pad(n: int, width: int, row, col, x):
    """Packed x -> [n, width, ...], zero where there is nothing."""
    return x.new_zeros(n, width, *x.shape[1:]).index_put((row, col), x)
