"""Server side: puts newly published drafter weights into the drafter vLLM is running.

A side thread brings a new version into GPU memory one chunk at a time, and the engine thread copies each chunk into the
live parameters between two steps, in place, because vLLM's captured CUDA graphs point at them. Only one chunk is kept on
the GPU: a whole spare copy of the drafter (2 GB for DFlash) would be taken from vLLM's KV cache. While a version goes in,
the drafter briefly mixes old and new parts; that can only cost acceptance, never correctness, since the target verifies
every drafted token.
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
    # with per-adapter LoRAs on (draft_lora.py), each linear layer is wrapped and its weight is at <name>.base.weight
    keys = lambda n: ("model." + n, n, "model." + n.removesuffix(".weight") + ".base.weight", n.removesuffix(".weight") + ".base.weight")
    get = lambda n: next((params[k] for k in keys(n) if k in params), None)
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
    def __init__(self, drafter: nn.Module, slots: WeightSlots, checkpoint: dict[str, torch.Tensor], chunk: int = CHUNK):
        """`checkpoint` is what vLLM has just loaded; it is used to make sure we know where everything goes."""
        self.drafter, self.slots, self.version, self.ready = drafter, slots, 0, None  # ready: (version, start, end) staged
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
        self.chunk = min(chunk, slots.size)
        self.staging = torch.empty(self.chunk, dtype=torch.bfloat16, device=self.device)
        self._next = None  # (version, offset) of the next chunk to stage
        self._stream = torch.cuda.Stream(self.device) if self.cuda else None
        self._committed = None
        for s in slots.slots:
            pin(s)

    def watch(self, poll: float = 0.1) -> None:
        def loop():
            while True:
                try:
                    if self.ready is not None:
                        time.sleep(0.002)  # the engine has not taken the last chunk yet
                    elif not self.stage():
                        time.sleep(poll)
                except Exception:
                    log.exception("could not read new drafter weights; this server keeps the ones it has")
                    return

        threading.Thread(target=loop, daemon=True, name="livedraft-install").start()

    def stage(self) -> bool:
        """Bring the next chunk of the newest version into GPU memory. True if there is one to commit."""
        v = self.slots.latest
        if self._next is None or self._next[0] != v:  # nothing under way, or a newer version arrived: start it afresh
            if v <= self.version:
                return False
            self._next = (v, 0)
        v, a = self._next
        b = min(a + self.chunk, self.slots.size)
        if self._committed is not None:
            self._committed.synchronize()  # the previous commit may still be reading the staging memory
        src = self.slots.slots[v % 2][a:b]
        if self.cuda:
            with torch.cuda.stream(self._stream):
                self.staging[: b - a].copy_(src, non_blocking=True)
                done = self._stream.record_event()
            while not done.query():
                time.sleep(0.001)
            time.sleep(0.004)  # leave the bus to the engine
        else:
            self.staging[: b - a].copy_(src)
        if b == self.slots.size and self.words is not None:
            self.offsets = torch.from_numpy(self.slots.words[v % 2] - np.arange(len(self.words))).to(self.device)
        if not self.slots.intact(v):  # overwritten while we read it: begin again with whatever is newest
            self._next = None
            return False
        self.ready = (v, a, b)
        return True

    @torch.inference_mode()
    def commit(self) -> int | None:
        """Engine thread, between steps: copy the staged chunk into the drafter. The version, once it is all in."""
        if self.ready is None:
            return None
        v, a, b = self.ready
        for view, off in self.views:
            lo, hi = max(a, off), min(b, off + view.numel())
            if lo < hi:
                view.view(-1)[lo - off : hi - off].copy_(self.staging[lo - a : hi - a], non_blocking=True)
        last = b == self.slots.size
        if last:
            if self.words is not None:
                self.words.copy_(self.offsets)  # vLLM keeps word minus row
            self._refresh()
        if self.cuda:
            self._committed = torch.cuda.Event()
            self._committed.record()
        self._next = None if last else (v, b)  # before ready is cleared: the side thread may stage the next chunk at once
        self.ready = None
        if not last:
            return None
        self.version = v
        return v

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
