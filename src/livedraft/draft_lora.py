"""A LoRA per adapter on the DFlash drafter, applied to mixed batches with vLLM's own multi-LoRA kernels: the batched per-adapter baseline, for
measuring what it costs to serve. Covers every linear map of the drafter, including the context projection that vLLM fuses over layers.

Weights: A random, B zero, so drafts are those of the plain drafter and any difference in speed is the cost of the LoRAs. `noise` fills B with random
numbers instead: a control, acceptance must collapse if the LoRAs really are applied. `file` loads trained LoRAs: a torch file with `names`, the
served adapters' names in order, and `maps`, for each linear map of the drafter ("fc", "layers.0.self_attn.q_proj", ...) its A [adapters, rank, in] and
B [adapters, out, rank]. Requests of other adapters, and of the base model, then use the plain drafter."""

from __future__ import annotations

import functools
import logging
import os
import time

import numpy as np
import torch
from torch import nn

log = logging.getLogger("vllm.livedraft")


class Rows:
    """Which adapter each row of a batch uses, as the kernels want it, at fixed addresses (CUDA graphs read them)."""

    def __init__(self, adapters: int, rows: int, device):
        from vllm.lora.ops.triton_ops import LoRAKernelMeta

        self.n, self.device = adapters, device
        self.meta = LoRAKernelMeta.make(adapters, rows, device=device)
        self.set(np.zeros(0, np.int32))

    def set(self, who: np.ndarray) -> None:
        """who[i]: adapter of row i, -1 for none. Computed on the CPU; the engine does not wait for the copy."""
        m, n = self.meta, len(who)
        ids, counts = np.unique(who, return_counts=True)
        active, per, start = np.full(self.n + 1, -1, np.int32), np.zeros(self.n + 1, np.int32), np.zeros(self.n + 2, np.int32)
        active[: len(ids)], per[: len(ids)], start[1 : 1 + len(ids)] = ids, counts, np.cumsum(counts)
        flat = np.concatenate([who, np.argsort(who, kind="stable"), active, per, start]).astype(np.int32)
        src = torch.from_numpy(flat).pin_memory().to(self.device, non_blocking=True)
        at = 0
        for to, k in ((m.token_lora_mapping, n), (m.token_indices_sorted_by_lora_ids, n), (m.active_lora_ids, self.n + 1),
                      (m.num_tokens_per_lora, self.n + 1), (m.lora_token_start_loc, self.n + 2)):  # fmt: skip
            to[:k].copy_(src[at : at + k], non_blocking=True)
            at += k

    def add(self, y, x, a, b, sizes) -> None:
        """y += B A x, for every slice of the output. At most three slices per kernel call: vLLM's tuned settings go no further."""
        from vllm.lora.ops.triton_ops import lora_expand, lora_shrink

        args, at = self.meta.meta_args(x.size(0), False), 0
        step = 3 if len(sizes) <= 3 else 2
        for i in range(0, len(sizes), step):
            part = sizes[i : i + step]
            mid = torch.empty((len(part), x.size(0), b[i].size(-1)), dtype=torch.float32, device=x.device)
            lora_shrink(x, a[i : i + step], mid, *args, 1.0)
            lora_expand(mid, b[i : i + step], y, *args, offset_start=at, add_inputs=True)
            at += sum(part)


class Banked(nn.Module):
    """A linear layer of the drafter plus a LoRA per adapter on each slice of its output."""

    def __init__(self, base, width: int, sizes: tuple[int, ...], adapters: int, rank: int, noise: float, rows):
        super().__init__()
        self.base, self.sizes, self._rows = base, sizes, rows
        kw = dict(dtype=torch.bfloat16, device=base.weight.device)
        self.a = tuple(torch.randn(adapters, rank, width, **kw) / rank**0.5 / 8 for _ in sizes)
        self.b = tuple(torch.randn(adapters, s, rank, **kw) * noise for s in sizes)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base"), name)

    def forward(self, x):
        out = self.base(x)
        y = out[0] if isinstance(out, tuple) else out
        rows = self._rows if isinstance(self._rows, Rows) else self._rows()
        rows.add(y, x, self.a, self.b, self.sizes)
        return out


def attach(runner, rank: int, adapters: int, noise: float = 0.0, file: str = "") -> None:
    """Must run before the drafter is compiled and its CUDA graphs are captured."""
    spec = runner.speculator
    model, per, device = spec.model.model, spec.num_query_per_req, runner.device
    query, graph, eager = (Rows(adapters, n, device) for n in (spec.max_num_reqs * per, spec.max_num_reqs * per, spec.max_num_tokens))
    now = {"context": eager, "who": np.zeros(0, np.int32)}
    h, banks = model.fc.weight.shape[0], []

    def wrap(parent, name, sizes, rows):
        base = getattr(parent, name)
        assert sum(sizes) == base.weight.shape[0], (name, sizes, tuple(base.weight.shape))
        bank = Banked(base, base.weight.shape[1], sizes, adapters, rank, noise, rows)
        setattr(parent, name, bank)
        banks.append(bank)
        return bank

    named = {}  # the trainer's module name -> (bank, slice): where a published LoRA goes
    named["fc"] = (wrap(model, "fc", (h,), lambda: now["context"]), 0)
    qkv = []
    for i, layer in enumerate(model.layers):
        at, mlp = layer.self_attn, layer.mlp
        wide = mlp.down_proj.weight.shape[1]
        qkv.append(wrap(at, "qkv_proj", (at.q_size, at.kv_size, at.kv_size), query))
        o, gu, dn = wrap(at, "o_proj", (h,), query), wrap(mlp, "gate_up_proj", (wide, wide), query), wrap(mlp, "down_proj", (h,), query)
        for j, x in enumerate("qkv"):
            named[f"layers.{i}.self_attn.{x}_proj"] = (qkv[-1], j)
        named[f"layers.{i}.self_attn.o_proj"], named[f"layers.{i}.mlp.gate_proj"], named[f"layers.{i}.mlp.up_proj"], named[f"layers.{i}.mlp.down_proj"] = (o, 0), (gu, 0), (gu, 1), (dn, 0)
    live = os.environ.get("LIVEDRAFT_DRAFT_LORA_LIVE")  # a trainer's directory: its per-adapter LoRAs replace these, one adapter per engine step
    if live:
        for q in banks:  # start from the plain drafter: every B zero
            for b in q.b:
                b.zero_()

    names: list[str] = []
    if file:
        got = torch.load(file, map_location=device)
        names, left = got["names"], set(got["maps"])
        assert len(names) <= adapters, f"{len(names)} LoRAs in {file}, room for {adapters}"
        parts = [("fc", banks[0], 0)]
        for i in range(len(model.layers)):
            q, o, g, d = banks[1 + 4 * i : 5 + 4 * i]
            at, mlp = f"layers.{i}.self_attn.", f"layers.{i}.mlp."
            parts += [(at + "q_proj", q, 0), (at + "k_proj", q, 1), (at + "v_proj", q, 2), (at + "o_proj", o, 0)]
            parts += [(mlp + "gate_proj", g, 0), (mlp + "up_proj", g, 1), (mlp + "down_proj", d, 0)]
        for name, bank, i in parts:
            A, B = got["maps"][name]
            assert A.shape == (len(names), *bank.a[i].shape[1:]) and B.shape == (len(names), *bank.b[i].shape[1:]), (name, A.shape, B.shape)
            bank.b[i].zero_()
            bank.a[i][: len(names)].copy_(A)
            bank.b[i][: len(names)].copy_(B)
            left.discard(name)
        assert not left, f"{file} has LoRAs for unknown maps: {sorted(left)}"

    # the context's keys and values: vLLM projects them for all layers at once
    import torch.nn.functional as F

    a, b = tuple(q.a[i] for q in qkv for i in (1, 2)), tuple(q.b[i] for q in qkv for i in (1, 2))
    sizes = tuple(q.sizes[i] for q in qkv for i in (1, 2))

    def project(states, n, layers, heads, dim):
        from vllm import _custom_ops as ops

        assert model._fused_kv_weight is not None
        x = torch.empty_like(states)
        ops.rms_norm(x, states, model._hidden_norm_weight, model._rms_norm_eps)
        y = F.linear(x, model._fused_kv_weight, model._fused_kv_bias)
        now["context"].add(y, x, a, b, sizes)
        kv = y.view(n, layers, 2, heads, dim).permute(2, 1, 0, 3, 4).contiguous()
        return kv[0], kv[1]

    model._project_context_kv = project

    store, prepare, propose, add_requests, remove_request = spec._store_hidden_states, spec._prepare_graph_forward, spec.propose, runner.add_requests, runner._remove_request
    ids: dict[int, int] = {}
    mine: dict[str, int] = {}
    pending: list = []
    from .capture import adapter_key

    if live:
        import threading
        from pathlib import Path

        def watch():
            seen = None
            log.info("livedraft: watching %s for drafter LoRAs", live)
            while True:
                try:
                    v = (Path(live) / "bank.version").read_text().strip()
                except OSError:
                    v = None
                if v and v != seen and not pending:
                    try:
                        data = torch.load(Path(live) / f"bank_{v}.pt", map_location="cpu", weights_only=True)
                        pending.extend((key, {n: (a.contiguous(), b.contiguous()) for n, (a, b) in mods.items()}) for key, mods in data.items())
                    except Exception:  # the trainer may have replaced the file while we read it
                        log.exception("livedraft: could not read drafter LoRAs version %s", v)
                    else:
                        seen = v
                        log.info("livedraft: drafter LoRAs version %s for %d adapters", v, len(data))
                time.sleep(1)

        threading.Thread(target=watch, daemon=True, name="livedraft-draft-lora").start()

    def install_one():
        """Copy one adapter's published LoRAs into its rows, in place, between engine steps."""
        key, mods = pending.pop(0)
        row = ids.setdefault(key, len(ids) % adapters)
        for n, (a, b) in mods.items():
            bank, j = named[n]
            r = a.shape[0]
            bank.a[j][row, :r].copy_(a)
            bank.b[j][row, :, :r].copy_(b)
            if r < bank.a[j].shape[1]:
                bank.b[j][row, :, r:].zero_()

    def store_hidden_states(num_tokens, last, aux, num_graph_tokens=0):
        who = now["who"] if len(now["who"]) == num_tokens else np.full(num_tokens, -1, np.int32)
        graph.set(who[:num_graph_tokens])
        eager_rows = who[num_graph_tokens:]
        eager.set(eager_rows)
        return store(num_tokens, last, aux, num_graph_tokens)

    def prepare_graph_forward(*args):
        now["context"] = graph
        try:
            return prepare(*args)
        finally:
            now["context"] = eager

    def add(scheduler_output):
        add_requests(scheduler_output)
        for q in scheduler_output.scheduled_new_reqs:
            name = q.lora_request and q.lora_request.lora_name
            if file:
                mine[q.req_id] = names.index(name) if name in names else -1
            else:
                mine[q.req_id] = -1 if name is None else ids.setdefault(adapter_key(name), len(ids) % adapters)

    def remove(req_id):
        mine.pop(req_id, None)
        return remove_request(req_id)

    @functools.wraps(propose)
    def banked_propose(*args, **kw):
        if args and not kw.get("dummy_run"):
            if pending:
                install_one()
            batch = args[0]
            who = np.array([mine[q] for q in batch.req_ids], np.int32)
            query.set(np.repeat(who, per))
            now["who"] = np.repeat(who, np.diff(batch.query_start_loc_np[: batch.num_reqs + 1]))
        else:
            now["who"] = np.zeros(0, np.int32)
        return propose(*args, **kw)

    spec._store_hidden_states, spec._prepare_graph_forward, spec.propose = store_hidden_states, prepare_graph_forward, banked_propose
    runner.add_requests, runner._remove_request = add, remove
    size = sum(x.numel() * 2 for q in banks for x in (*q.a, *q.b))
    log.info("livedraft: drafter LoRAs on, %d adapters, rank %d, noise %g, %.2f GiB, trained: %s", adapters, rank, noise, size / 2**30, file or "no")
