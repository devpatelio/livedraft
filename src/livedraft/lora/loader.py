"""Puts adapters into pages.

Each adapter is one pinned block of CPU memory. Its upload starts on a side stream when its first request arrives, so the
batch keeps decoding, and giving it pages is then a copy within the GPU. It stays there until its pages are needed.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections import OrderedDict, deque
from types import SimpleNamespace

import torch

from . import pages
from .pages import PAGE

log = logging.getLogger("vllm.livedraft")
SMALL = 64  # upload buffers: a few for adapters up to this rank, and one for anything larger
SMALL_BUFFERS = 5


class Pool:
    """Which pages belong to which adapter. Evicts the one used longest ago, but never one the current batch uses."""

    def __init__(self, count: int):
        self.free, self.held = set(range(count)), OrderedDict()
        self.count, self.in_use = count, set()

    def take(self, adapter, n: int, evict) -> list[int]:
        """`n` pages for `adapter`, in a row if possible: those load faster."""
        while len(self.free) < n:
            victim = next((a for a in self.held if a not in self.in_use), None)
            if victim is None:
                raise RuntimeError(f"the running batch needs more than the {self.count} LoRA pages there are; raise LIVEDRAFT_LORA_PAGES")
            evict(victim)
            self.release(victim)
        free = sorted(self.free)
        start = next((i for i in range(len(free) - n + 1) if free[i + n - 1] - free[i] == n - 1), 0)
        got = free[start : start + n]
        self.free -= set(got)
        self.held[adapter] = got
        return got

    def release(self, adapter) -> None:
        self.free |= set(self.held.pop(adapter))

    def touch(self, adapter) -> None:
        self.held.move_to_end(adapter)


def runs(numbers: list[int]) -> list[tuple[int, int, int]]:
    """[5, 6, 9] -> [(0, 5, 2), (2, 9, 1)]: (position, first number, length) of each consecutive run."""
    out = []
    for i, x in enumerate(numbers):
        if out and out[-1][1] + out[-1][2] == x:
            out[-1][2] += 1
        else:
            out.append([i, x, 1])
    return [tuple(r) for r in out]


def pack(weights: dict, shapes: dict, pin: bool = True):
    """One flat block with an adapter's weights, page by page: `weights` maps (module, slice) to its (A, B).

    Returns the block and, for each matrix pair, (module, slice, pages, inputs, outputs, offset). In the block, the pair is
    A as [pages, 16, inputs] and then B as [pages, outputs, 16], padded with zeros to whole pages.
    """
    layout, size = [], 0
    for (name, i), (a, b) in weights.items():
        max_rank, inputs, outputs = shapes[name, i]
        rank = a.shape[0]
        if a.shape[1] != inputs or tuple(b.shape) != (outputs, rank) or rank > max_rank:
            raise ValueError(f"the weights of {name} have shapes {tuple(a.shape)} and {tuple(b.shape)}, which do not fit the model")
        n = -(-rank // PAGE)
        layout.append((name, i, n, inputs, outputs, size))
        size += n * PAGE * (inputs + outputs)
    flat = torch.zeros(size, dtype=torch.bfloat16, pin_memory=pin)
    for (name, i, n, inputs, outputs, at), (a, b) in zip(layout, weights.values()):
        mid, rank = at + n * PAGE * inputs, a.shape[0]
        flat[at:mid].view(n * PAGE, inputs)[:rank] = a.to(flat.dtype)
        padded = torch.zeros(outputs, n * PAGE, dtype=flat.dtype)
        padded[:, :rank] = b.to(flat.dtype)
        flat[mid : mid + n * PAGE * outputs] = padded.view(outputs, n, PAGE).permute(1, 0, 2).reshape(-1)
    return flat, tuple(layout)


class Loader:
    def __init__(self, manager, device):
        self.manager, self.device, self.ready = manager, device, False
        self.layers, self.others = {}, {}
        for name, m in manager.modules.items():
            (self.layers if hasattr(m, "lora_pools") else self.others)[name] = m
        self.shapes = {
            (name, i): (a.shape[2], a.shape[3], b.shape[2])
            for name, m in self.layers.items()
            for i, (a, b) in enumerate(zip(m.lora_a_stacked, m.lora_b_stacked))
        }
        self.max_rank = max(s[0] for s in self.shapes.values())
        self.pool, self.packed, self.loaded, self.staged = Pool(pages.count), {}, {}, OrderedDict()
        self.stream = torch.cuda.Stream(device)
        per_rank, small = sum(i + o for _, i, o in self.shapes.values()), min(SMALL, self.max_rank)
        sizes = [small] * SMALL_BUFFERS + ([self.max_rank] if self.max_rank > SMALL else [])
        # allocated now, so that vLLM leaves room for them
        self.buffers = [
            SimpleNamespace(data=torch.empty(per_rank * r, dtype=torch.bfloat16, device=device), used=None, uploaded=None, big=r > SMALL, views={})
            for r in sizes
        ]
        self.idle = {big: deque(b for b in self.buffers if b.big == big) for big in (False, True)}

    # ---- an adapter's weights, ready to upload

    def weights_of(self, model) -> dict:
        """The adapter's (A, B) for each (module, slice) it changes."""
        if any(self.manager._get_lora_layer_weights(model, n) for n in self.others):
            raise ValueError("livedraft's LoRA pages do not support adapters that change the embeddings or the output layer")
        out = {}
        for name, layer in self.layers.items():
            w = self.manager._get_lora_layer_weights(model, name)
            if not w:
                continue
            a, b = (w.lora_a, w.lora_b) if isinstance(w.lora_a, (list, tuple)) else ([w.lora_a], [w.lora_b])
            if len(a) != len(layer.lora_a_stacked):
                raise ValueError(f"livedraft's LoRA pages do not support this adapter's weights for {name}")
            out.update({(name, i): (x, y) for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None})
        return out

    def prepare(self, adapter: int):
        model = self.manager._registered_adapters[adapter]
        entry = self.packed.get(adapter)
        if entry is None or entry.model is not model:
            weights = self.weights_of(model)
            flat, layout = pack(weights, self.shapes)
            # 0 for what the adapter leaves alone, so that the kernels skip it
            column = torch.full(pages.ranks.shape[:2], pages.NO_LIMIT, dtype=torch.int32)
            for name, layer in self.layers.items():
                for tensors in (layer.lora_a_stacked, layer.lora_b_stacked):
                    for i in range(len(tensors)):
                        column[pages.row_of(tensors), i] = weights[name, i][0].shape[0] if (name, i) in weights else 0
            for layer in self.others.values():
                for t in (layer.lora_a_stacked, layer.lora_b_stacked):
                    row = pages.row_of((t,)) if torch.is_tensor(t) else None
                    if row is not None:
                        column[row] = 0
            entry = SimpleNamespace(model=model, flat=flat, layout=layout, column=column.pin_memory(), pages=max((x[2] for x in layout), default=0))
            self.packed[adapter] = entry
            for gone in [a for a in self.packed if a not in self.manager._registered_adapters]:
                del self.packed[gone]
        return entry

    def upload(self, adapter: int):
        """Start copying the adapter to a buffer on the GPU."""
        entry = self.prepare(adapter)
        if adapter in self.staged and self.staged[adapter][1] is entry:
            return
        if adapter in self.staged:
            self.unstage(adapter)
        big = entry.pages * PAGE > SMALL
        if not self.idle[big]:  # drop the oldest upload nobody has used yet
            self.unstage(next(a for a, (b, _) in self.staged.items() if b.big == big))
        buffer, size = self.idle[big].popleft(), entry.flat.numel()
        if buffer.used is not None:
            self.stream.wait_event(buffer.used)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            buffer.data[:size].copy_(entry.flat, non_blocking=True)
            buffer.uploaded = self.stream.record_event()
        self.staged[adapter] = (buffer, entry)

    def unstage(self, adapter: int):
        buffer, entry = self.staged.pop(adapter)
        buffer.used = buffer.uploaded
        self.idle[buffer.big].append(buffer)
        return buffer, entry

    def arrived(self, adapter: int) -> None:
        """A request for this adapter is in the queue."""
        model = self.manager._registered_adapters.get(adapter)
        if self.ready and model is not None and (adapter not in self.loaded or self.loaded[adapter].model is not model):
            self.upload(adapter)

    # ---- pages and slots

    def copies(self, buffer, layout, run):
        """What to copy where to fill one run of consecutive pages."""
        first, page, length = run
        src, dst = [], []
        for name, i, n, inputs, outputs, at in layout:
            k = min(length, n - first)
            if k <= 0:
                continue
            mid, pool_a, pool_b = at + n * PAGE * inputs, *self.layers[name].lora_pools[i]
            src += [
                buffer[at + first * PAGE * inputs : at + (first + k) * PAGE * inputs].view(k, PAGE, inputs),
                buffer[mid + first * PAGE * outputs : mid + (first + k) * PAGE * outputs].view(k, outputs, PAGE),
            ]
            dst += [pool_a[page : page + k], pool_b[page : page + k]]
        return dst, src

    def load(self, adapter: int) -> None:
        self.upload(adapter)
        buffer, entry = self.unstage(adapter)
        mine = self.pool.take(adapter, entry.pages, self.evict)
        stream = torch.cuda.current_stream()
        stream.wait_event(buffer.uploaded)
        for run in runs(mine):
            key = (entry.layout, run)
            if key not in buffer.views:
                if len(buffer.views) >= 64:
                    buffer.views.pop(next(iter(buffer.views)))
                buffer.views[key] = self.copies(buffer.data, entry.layout, run)
            torch._foreach_copy_(*buffer.views[key])
        buffer.used = stream.record_event()
        row = torch.tensor(mine, dtype=torch.int32).pin_memory()
        self.loaded[adapter] = SimpleNamespace(model=entry.model, column=entry.column, row=row)

    def evict(self, adapter: int) -> None:
        if adapter in self.manager._active_adapters:
            self.manager.deactivate_adapter(adapter)
        self.loaded.pop(adapter, None)

    def activate(self, adapter: int) -> bool:
        """In place of the manager's activate_adapter: give the adapter a slot."""
        m, model = self.manager, self.manager._registered_adapters[adapter]
        if adapter in self.loaded and self.loaded[adapter].model is not model:  # reloaded under the same id
            self.evict(adapter)
            self.pool.release(adapter)
        if adapter in m._active_adapters:
            m._active_adapters.touch(adapter)
            self.pool.touch(adapter)
            return False
        with torch.inference_mode():
            if adapter not in self.loaded:
                self.load(adapter)
            self.pool.touch(adapter)
            if len(m._active_adapters) >= m.lora_slots:
                m._active_adapters.remove_oldest()
            slot, entry = m.lora_index_to_id.index(None), self.loaded[adapter]
            pages.table[slot, : len(entry.row)].copy_(entry.row, non_blocking=True)
            pages.ranks[:, :, slot].copy_(entry.column, non_blocking=True)
        m._active_adapters[adapter] = None
        m.lora_index_to_id[slot] = adapter
        m._active_adapters.touch(adapter)
        return True

    def start(self) -> None:
        """vLLM is done warming up. Until now its own code ran, which only pretends to load adapters."""
        for adapter in list(self.manager._active_adapters):
            self.manager.deactivate_adapter(adapter)
        # Warm-up requests only protect dummy adapters, whose IDs can be reused at runtime.
        self.pool.in_use.clear()
        self.ready = True


def install(runner) -> Loader:
    worker_manager = runner.lora_manager
    manager = worker_manager._adapter_manager
    loader = Loader(manager, runner.device)
    activate, load, apply = manager.activate_adapter, worker_manager._load_adapter, worker_manager._apply_adapters

    def activate_adapter(adapter):
        return loader.activate(adapter) if loader.ready else activate(adapter)

    def load_adapter(request):
        model = load(request)
        loader.weights_of(model)  # refuse what we cannot serve here, where vLLM can still report it
        return model

    def apply_adapters(requests):
        loader.pool.in_use = {r.lora_int_id for r in requests if r}
        for adapter in loader.pool.in_use:  # so that loading one adapter never takes another's slot or pages
            if adapter in manager._active_adapters:
                manager._active_adapters.touch(adapter)
            if adapter in loader.loaded:
                loader.pool.touch(adapter)
        return apply(requests)

    manager.activate_adapter, worker_manager._load_adapter, worker_manager._apply_adapters = activate_adapter, load_adapter, apply_adapters
    Limit.loader = loader
    log.info("livedraft: LoRA adapters share %d pages of %d ranks", pages.count, PAGE)
    return loader


class Limit:
    """Keeps a batch's adapters within the pool: requests whose adapters do not fit wait."""

    loader: Loader | None = None
    _known: dict = {}

    @classmethod
    def pages_of(cls, request) -> int:
        """Pages for a request's adapter. The scheduler may see it before it is loaded."""
        key = (request.lora_int_id, request.lora_path)
        if key not in cls._known:
            most = cls.loader.max_rank if cls.loader else pages.count * PAGE
            try:
                with open(os.path.join(request.lora_path, "adapter_config.json")) as file:
                    config = json.load(file)
                rank = max([config["r"], *(config.get("rank_pattern") or {}).values()])
            except (OSError, KeyError, ValueError):
                rank = most
            cls._known[key] = -(-min(rank, most) // PAGE)
        return cls._known[key]

    @classmethod
    def too_many(cls, running, waiting) -> list:
        """The waiting requests whose adapters would not fit next to the running ones and those ahead of them."""
        need = {}
        for r in running:
            if r.lora_request:
                need[r.lora_request.lora_int_id] = cls.pages_of(r.lora_request)
        total, out = sum(need.values()), []
        for r in waiting:
            if not r.lora_request or r.lora_request.lora_int_id in need:
                continue
            n = cls.pages_of(r.lora_request)
            if total + n > pages.count:
                out.append(r)
            else:
                need[r.lora_request.lora_int_id] = n
                total += n
        return out


def limit_batches(scheduler_class) -> None:
    schedule, add_request = scheduler_class.schedule, scheduler_class.add_request

    @functools.wraps(schedule)
    def scheduled(self, *args, **kwargs):
        held = []
        if self.lora_config and Limit.loader is not None and len(self.running) < self.scheduler_config.max_num_seqs:
            queues = (self.kv_holding_waiting, self.waiting)
            late = {id(r) for r in Limit.too_many(self.running, [r for q in queues for r in q])}
            for q in queues:
                requests = [r for r in q if id(r) in late] if late else []
                if requests:
                    q.remove_requests(requests)
                    held.append((q, requests))
        try:
            return schedule(self, *args, **kwargs)
        finally:
            for q, requests in held:
                for r in reversed(requests):
                    q.prepend_request(r)

    @functools.wraps(add_request)
    def add(self, request, *args, **kwargs):
        lora = getattr(request, "lora_request", None)
        if lora is not None and Limit.loader is not None:
            try:
                Limit.loader.arrived(lora.lora_int_id)
            except Exception:
                log.exception("starting to load adapter %s early failed; it will be loaded when it is needed", lora.lora_name)
        return add_request(self, request, *args, **kwargs)

    scheduler_class.schedule, scheduler_class.add_request = scheduled, add
