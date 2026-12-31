"""Training a drafter through small matrices: its layers stay frozen in half precision, and each learns only a low-rank change.

Servers never see the small matrices. What is published is the checkpoint's own tensors with the changes added in. The output layer
of a drafter with its own vocabulary is trained whole, because its rows change meaning when words are swapped.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    """A frozen linear layer plus B A. The frozen weight keeps its name in the checkpoint."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        w = base.weight
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = nn.Parameter(w.data if w.device.type == "cpu" else w.data.bfloat16(), requires_grad=False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return F.linear(x, self.weight) + F.linear(F.linear(x, self.lora_A), self.lora_B)

    @torch.no_grad()
    def merged(self) -> torch.Tensor:
        return self.weight.float() + self.lora_B @ self.lora_A


class Merged:
    """The drafter's tensors by name, each merged when it is asked for, so that there is never a second drafter in GPU memory."""

    def __init__(self, model: nn.Module):
        self.tensors = dict(model.named_parameters())
        self.layers = {f"{name}.weight": m for name, m in model.named_modules() if isinstance(m, LowRankLinear)}

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.layers[name].merged() if name in self.layers else self.tensors[name]


def add_low_rank(model: nn.Module, rank: int) -> tuple[dict[str, nn.Parameter], Merged]:
    """Freeze the drafter and let every linear layer learn a low-rank change, of half the rank in the MLPs, whose layers are the
    largest. Returns what to train and what to publish."""
    for name, p in model.named_parameters():
        p.requires_grad_(name == "lm_head.weight")
    import os
    maps = os.environ.get("LIVEDRAFT_LORA_MAPS", "all")  # qomlp: only the query, output and MLP maps, which leave the keys and values cached for the context valid
    keep = None if maps == "all" else {"qomlp": {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}, "qo": {"q_proj", "o_proj"}}[maps]
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Linear) and name != "lm_head" and (keep is None or name.rpartition(".")[2] in keep):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, LowRankLinear(m, max(1, rank // 2) if ".mlp." in name else rank))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}, Merged(model)
