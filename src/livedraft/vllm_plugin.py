"""Attaches livedraft to a vLLM server. vLLM loads this through its plugin entry point; it does nothing unless
LIVEDRAFT_DIR, LIVEDRAFT_LORA_PAGES or LIVEDRAFT_RECALL is set.

    LIVEDRAFT_DIR         directory in shared memory, e.g. /dev/shm/livedraft; the same for all servers and the trainer
    LIVEDRAFT_SAMPLE      capture one in this many requests (default 1 = all)
    LIVEDRAFT_RING_GB     shared memory for captured traffic the trainer has not read yet (default 4)
    LIVEDRAFT_LORA_PAGES  keep LoRA adapters in this many pages of 16 ranks (see lora/); works without LIVEDRAFT_DIR
    LIVEDRAFT_RECALL      file with a recall pointer (see recall.py; DFlash only); works without LIVEDRAFT_DIR
    LIVEDRAFT_RECALL_ROWS      positions kept per adapter (default 65536)
    LIVEDRAFT_RECALL_ADAPTERS  adapters with a store of their own (default 32)
    LIVEDRAFT_RECALL_WAYS      0: scan the whole store (slow); n: a hash table on the next token with n rows per bucket, and no full-vocabulary pass
    LIVEDRAFT_DRAFT_LORA  rank of a LoRA per adapter on the drafter (see draft_lora.py; a measurement, DFlash only)

Relies on vLLM internals, so it refuses to run with a version it has not been tested with.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from types import SimpleNamespace

from .capture import Capture
from .cuda import pin
from .install import Installer
from .server import ServerDir
from .weights import WeightSlots, load_checkpoint, load_words

log = logging.getLogger("vllm.livedraft")  # under vLLM's logger, so it shows up in the server's output
SUPPORTED = "0.33."
METHODS = ("eagle3", "dflash")


def check_version(version: str) -> None:
    if not version.startswith(SUPPORTED):
        raise RuntimeError(f"livedraft works with vLLM {SUPPORTED}x, this is {version}. Unset LIVEDRAFT_DIR and LIVEDRAFT_LORA_PAGES to run without it.")


def register() -> None:
    root, pages = os.environ.get("LIVEDRAFT_DIR"), int(os.environ.get("LIVEDRAFT_LORA_PAGES", "0"))
    recall = os.environ.get("LIVEDRAFT_RECALL")
    bank = int(os.environ.get("LIVEDRAFT_DRAFT_LORA", "0"))
    tree = os.environ.get("LIVEDRAFT_TREE") == "1"
    if not root and not pages and not recall and not bank and not tree:
        return
    import vllm

    check_version(vllm.__version__)
    if pages:
        from . import lora

        lora.register(pages)
    if not root and not recall and not bank and not tree:
        return
    from vllm.v1.worker.gpu_worker import Worker

    if getattr(Worker.load_model, "_livedraft", False):
        return
    original = Worker.load_model

    @functools.wraps(original)
    def load_model(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if bank:
            from .draft_lora import attach as attach_bank

            # vLLM keeps compiled models on disk; one compiled without these LoRAs would silently leave them out
            if "draftlora" not in os.environ.get("VLLM_CACHE_ROOT", ""):
                raise RuntimeError("LIVEDRAFT_DRAFT_LORA needs a VLLM_CACHE_ROOT of its own, with 'draftlora' in its name")
            attach_bank(self.model_runner, bank, int(os.environ.get("LIVEDRAFT_DRAFT_LORA_ADAPTERS", "32")), float(os.environ.get("LIVEDRAFT_DRAFT_LORA_NOISE", "0")), os.environ.get("LIVEDRAFT_DRAFT_LORA_FILE", ""))
        if tree:
            from .tree import attach as attach_tree

            if self.vllm_config.speculative_config is None or self.vllm_config.speculative_config.method != "dflash":
                raise RuntimeError("LIVEDRAFT_TREE needs speculative decoding with dflash")
            attach_tree(self.model_runner)
        if recall:
            from .recall import attach as attach_recall

            if self.vllm_config.speculative_config is None or self.vllm_config.speculative_config.method != "dflash":
                raise RuntimeError("LIVEDRAFT_RECALL needs speculative decoding with dflash")
            attach_recall(self.model_runner, recall, int(os.environ.get("LIVEDRAFT_RECALL_ROWS", "65536")), int(os.environ.get("LIVEDRAFT_RECALL_ADAPTERS", "32")), int(os.environ.get("LIVEDRAFT_RECALL_WAYS", "0")))
        if root:
            attach_to_worker(self, root)

    load_model._livedraft = True
    Worker.load_model = load_model


def attach_to_worker(worker, root: str) -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner, cfg = worker.model_runner, worker.vllm_config
    spec = cfg.speculative_config
    if spec is None or spec.method not in METHODS:
        raise RuntimeError(f"livedraft needs speculative decoding with one of {METHODS}; unset LIVEDRAFT_DIR to run without it")
    if cfg.parallel_config.world_size_across_dp != 1:
        raise RuntimeError("livedraft supports one GPU per server for now")
    if not isinstance(runner, GPUModelRunner):
        raise RuntimeError("livedraft needs vLLM's V2 model runner")
    drafter_dir = local_dir(spec.draft_model_config.model, spec.draft_model_config.revision)
    target_dir = local_dir(cfg.model_config.model, cfg.model_config.revision)
    checkpoint = load_checkpoint(drafter_dir)
    fc = checkpoint["fc.weight"]
    attach(
        runner, Path(root), drafter=spec.draft_model_config.model, checkpoint=checkpoint, words=load_words(drafter_dir), width=fc.shape[1],
        every=int(os.environ.get("LIVEDRAFT_SAMPLE", "1")), ring_gb=float(os.environ.get("LIVEDRAFT_RING_GB", "4")),
        meta=dict(method=spec.method, k=spec.num_speculative_tokens, drafter_dir=drafter_dir, target_dir=target_dir),
    )


def local_dir(model: str, revision: str | None) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=revision, allow_patterns=["*.safetensors", "*.json"])


def attach(runner, root: Path, *, drafter: str, checkpoint: dict, width: int, meta: dict, words=None, every: int = 1, ring_gb: float = 4.0, poll: float = 0.1):
    slots = WeightSlots.create(root / "weights", checkpoint, drafter=drafter, words=words)
    installer = Installer(runner.speculator.model, slots, checkpoint)
    server = ServerDir.create(root, rows=int(ring_gb * 2**30) // (width * 2), width=width, **meta)
    pin(server.ring.feats)
    pin(server.ring.toks)
    state = runner.livedraft = SimpleNamespace(installer=installer, server=server, capture=Capture(server.ring, every, root), ready=False)

    def capturing(call):
        """Serving must not depend on capture: the first error turns it off."""
        if state.capture is None:
            return
        try:
            call(state.capture)
        except Exception:
            log.exception("capturing traffic failed and is now off; the server goes on without it")
            state.capture = None

    execute_model, add_requests, remove_request = runner.execute_model, runner.add_requests, runner._remove_request
    propose = runner.speculator.propose

    @functools.wraps(execute_model)
    def execute(scheduler_output, *args, **kwargs):
        if not kwargs.get("dummy_run"):
            if not state.ready:
                state.ready = True
                server.announce()
            version = installer.commit()
            if version is not None:
                log.info("drafter weights: version %d", version)
        return execute_model(scheduler_output, *args, **kwargs)

    def add(scheduler_output):
        add_requests(scheduler_output)
        for r in scheduler_output.scheduled_new_reqs:
            if not r.mm_features and r.prompt_embeds is None:
                capturing(lambda c: c.start(r.req_id, r.prompt_len, r.lora_request and r.lora_request.lora_name))

    def remove(req_id):
        capturing(lambda c: c.finish(req_id))
        return remove_request(req_id)

    @functools.wraps(propose)
    def capture_and_propose(*args, **kwargs):
        # (input batch, attention metadata, slot mappings, last hidden states, auxiliary hidden states, ...)
        if len(args) >= 5 and args[4] and not kwargs.get("dummy_run"):
            ib = args[0]
            if getattr(runner, "adaptive_verification", None) is not None and ib.num_draft_tokens > 0:
                starts = ib.query_start_loc[: ib.num_reqs + 1]  # vLLM shortened some drafts, and did it on the GPU
                capturing(lambda c: c.trimmed_rows(ib.req_ids, starts, ib.num_tokens, ib.input_ids, ib.positions, args[4]))
            else:
                capturing(lambda c: c.rows(ib.req_ids, ib.query_start_loc_np, ib.input_ids, ib.positions, args[4]))
        return propose(*args, **kwargs)

    runner.execute_model, runner.add_requests, runner._remove_request = execute, add, remove
    runner.speculator.propose = capture_and_propose
    installer.watch(poll)
    log.info("livedraft: learning from 1 in %d requests, through %s", every, root)
