"""Server side: puts newly published drafter weights into the drafter vLLM is running.

A side thread brings a new version into GPU memory in small chunks, so serving is not held up. The engine thread then
copies it into the live parameters between two steps, in place, because vLLM's captured CUDA graphs point at them.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import torch
import torch.nn as nn

from .cuda import pin
from .weights import WeightSlots

log = logging.getLogger("livedraft")
CHUNK = 1 << 25  # 64 MB of bfloat16


def locate(drafter: nn.Module, name: str, shape) -> torch.Tensor:
    """The part of vLLM's parameters that holds this checkpoint tensor."""
    params = dict(drafter.named_parameters())
    parent, _, leaf = name.removesuffix(".weight").rpartition(".")
    get = lambda n: params.get("model." + n, params.get(n))
    if leaf in ("q_proj", "k_proj", "v_proj"):
        attn = drafter.get_submodule("model." + parent)
        first = {"q_proj": 0, "k_proj": attn.q_size, "v_proj": attn.q_size + attn.kv_size}[leaf]
        p = get(f"{parent}.qkv_proj.weight")
    elif leaf in ("gate_proj", "up_proj"):
        p = get(f"{parent}.gate_up_proj.weight")
        first = 0 if leaf == "gate_proj" else p.shape[0] // 2
    else:
        p, first = get(name), 0
    if p is None:
        raise RuntimeError(f"vLLM's drafter has no parameter for {name}")
    view = p.data[first : first + shape[0]]
    if list(view.shape) != list(shape):
        raise RuntimeError(f"{name}: the checkpoint has shape {list(shape)}, vLLM's drafter has {list(view.shape)}")
    return view


class Installer:
    def __init__(self, drafter: nn.Module, slots: WeightSlots, checkpoint: dict[str, torch.Tensor]):
        """`checkpoint` is what vLLM has just loaded; it is used to make sure we know where everything goes."""
        self.drafter, self.slots, self.version, self.ready = drafter, slots, 0, None
        self.views = [(locate(drafter, n, sh), off) for n, off, sh in slots.layout]
        for (view, _), (name, _, _) in zip(self.views, slots.layout):
            if not torch.equal(view.cpu().bfloat16(), checkpoint[name].cpu().bfloat16()):
                raise RuntimeError(f"vLLM's drafter holds something else where {name} should be")
        self.words = None
        if slots.words is not None:
            self.words = getattr(drafter, "draft_id_to_target_id", None)
            if self.words is None or self.words.shape != slots.words[0].shape:
                raise RuntimeError("vLLM's drafter does not keep its vocabulary where livedraft expects it")
        self.device = self.views[0][0].device
        self.cuda = self.device.type == "cuda"
        self.staging = torch.empty(slots.size, dtype=torch.bfloat16, device=self.device)
        self._stream = torch.cuda.Stream(self.device) if self.cuda else None
        self._committed = None
        for s in slots.slots:
            pin(s)

    def watch(self, poll: float = 0.1) -> None:
        def loop():
            while True:
                try:
                    if self.ready is not None or not self.stage():
                        time.sleep(poll)
                except Exception:
                    log.exception("could not read new drafter weights; this server keeps the ones it has")
                    return

        threading.Thread(target=loop, daemon=True, name="livedraft-install").start()

    def stage(self) -> bool:
        """Bring the newest version into GPU memory. True if there is one to commit."""
        v = self.slots.latest
        if v <= self.version:
            return False
        if self._committed is not None:
            self._committed.synchronize()  # the previous commit may still be reading the staging memory
        src = self.slots.slots[v % 2]
        for i in range(0, src.numel(), CHUNK):
            if self.cuda:
                with torch.cuda.stream(self._stream):
                    self.staging[i : i + CHUNK].copy_(src[i : i + CHUNK], non_blocking=True)
                    done = self._stream.record_event()
                while not done.query():
                    time.sleep(0.001)
                time.sleep(0.004)  # leave the bus to the engine
            else:
                self.staging[i : i + CHUNK].copy_(src[i : i + CHUNK])
        if self.words is not None:
            self.offsets = torch.from_numpy(self.slots.words[v % 2] - np.arange(len(self.words))).to(self.device)
        if not self.slots.intact(v):
            return False
        self.ready = v
        return True

    @torch.inference_mode()
    def commit(self) -> int | None:
        """Engine thread, between steps: switch to the staged version, if any."""
        if self.ready is None:
            return None
        for view, off in self.views:
            view.copy_(self.staging[off : off + view.numel()].view_as(view), non_blocking=True)
        if self.words is not None:
            self.words.copy_(self.offsets)  # vLLM keeps word minus row
        self._refresh()
        if self.cuda:
            self._committed = torch.cuda.Event()
            self._committed.record()
        self.version, self.ready = self.ready, None
        return self.version

    def _refresh(self) -> None:
        """vLLM's DFlash keeps second copies of some weights, fused across layers."""
        m = self.drafter.model
        fused, at = getattr(m, "_fused_kv_weight", None), 0
        for i, layer in enumerate(m.layers):
            attn = layer.self_attn
            if fused is not None:
                kv = attn.qkv_proj.weight[attn.q_size :]
                fused[at : at + len(kv)].copy_(kv)
                at += len(kv)
            if hasattr(m, "_k_norm_weights"):
                m._k_norm_weights[i].copy_(attn.k_norm.weight)
