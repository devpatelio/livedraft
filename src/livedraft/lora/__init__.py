"""Rank-aware memory for LoRA adapters, and adaptive verification with LoRA. Off unless LIVEDRAFT_LORA_PAGES is set.

vLLM gives every adapter slot room for --max-lora-rank, so one large adapter makes all of them large. Here adapters live in
a pool of LIVEDRAFT_LORA_PAGES pages of 16 ranks and take as many as their own rank needs. A slot is a row of a page table.

    pages.py                    the pool, the page table and every adapter's rank, as the kernels see them
    loader.py                   which adapter gets which pages, and fast loads into them
    mapping.py                  which token belongs to which adapter, worked out on the GPU
    adaptive.py                 what a step costs, for adaptive verification
    shrink_op.py, expand_op.py  vLLM's two LoRA kernels, changed to read pages and to skip ranks an adapter does not have
"""

from __future__ import annotations

import functools
import os

_library = None  # keeps the replaced kernels registered


def register(pages: int) -> None:
    """Runs in every vLLM process, before the model is loaded."""
    global _library
    if _library is not None:
        return
    import torch
    from vllm import envs
    from vllm.config import VllmConfig
    from vllm.lora.model_manager import LoRAModelManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu_worker import Worker

    from . import loader
    from . import pages as state

    # Compiled models remember the shapes of the adapter weights, so keep them apart from those of a stock server.
    if os.path.basename(envs.VLLM_CACHE_ROOT) != "livedraft-lora":
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(envs.VLLM_CACHE_ROOT, "livedraft-lora")

    import vllm.lora.ops.triton_ops  # noqa: F401  registers vLLM's kernels, which ours then replace

    from .expand_op import _lora_expand
    from .shrink_op import _lora_shrink

    _library = torch.library.Library("vllm", "IMPL")
    _library.impl("lora_shrink", _lora_shrink, "CUDA", allow_override=True)
    _library.impl("lora_expand", _lora_expand, "CUDA", allow_override=True)
    state.use(pages)
    allow_adaptive_verification(VllmConfig)
    skip_embeddings(LoRAModelManager)
    loader.limit_batches(Scheduler)

    original = Worker.load_model

    @functools.wraps(original)
    def load_model(self, *args, **kwargs):
        config = self.vllm_config
        if config.lora_config is not None:
            check(config, pages)
        original(self, *args, **kwargs)
        if config.lora_config is not None:
            attach(self.model_runner)

    Worker.load_model = load_model
    warm_up = Worker.compile_or_warm_up_model

    @functools.wraps(warm_up)
    def compile_or_warm_up_model(self, *args, **kwargs):
        out = warm_up(self, *args, **kwargs)
        if self.vllm_config.lora_config is not None:
            self.model_runner.livedraft_lora.start()
        return out

    Worker.compile_or_warm_up_model = compile_or_warm_up_model


def check(config, pages: int) -> None:
    from .pages import PAGE

    rank = config.lora_config.max_lora_rank
    if config.parallel_config.world_size_across_dp != 1:
        raise RuntimeError("LIVEDRAFT_LORA_PAGES supports one GPU per server for now")
    if rank % PAGE:
        raise RuntimeError(f"LIVEDRAFT_LORA_PAGES needs a --max-lora-rank that is a multiple of {PAGE}, not {rank}")
    if pages * PAGE < rank:
        raise RuntimeError(f"LIVEDRAFT_LORA_PAGES={pages} cannot hold an adapter of rank {rank}; use at least {rank // PAGE}")


def allow_adaptive_verification(config_class) -> None:
    """vLLM refuses adaptive verification with LoRA because it maps tokens to adapters on the CPU. mapping.py does not."""
    original = config_class._validate_adaptive_verification

    @functools.wraps(original)
    def validate(self):
        lora = self.lora_config
        object.__setattr__(self, "lora_config", None)
        try:
            return original(self)
        finally:
            object.__setattr__(self, "lora_config", lora)

    config_class._validate_adaptive_verification = validate


def skip_embeddings(manager_class) -> None:
    """Pages are for linear layers. vLLM would still give the embeddings and the output layer room for every slot at the largest
    rank: gigabytes no adapter can use, and past 2^31 numbers its kernels read the wrong addresses."""
    original = manager_class._create_lora_modules

    @functools.wraps(original)
    def create(self):
        skip = {name for m in self.model.modules() for name in getattr(m, "embedding_modules", None) or ()}
        wanted = skip & set(self.lora_config.target_modules or ())
        if wanted:
            raise RuntimeError(f"LIVEDRAFT_LORA_PAGES does not support --lora-target-modules {' '.join(sorted(wanted))}")
        self.supported_lora_modules = [name for name in self.supported_lora_modules if name not in skip]
        return original(self)

    manager_class._create_lora_modules = create


def attach(runner) -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager

    from . import adaptive, loader, mapping

    if not isinstance(runner, GPUModelRunner):
        raise RuntimeError("LIVEDRAFT_LORA_PAGES needs vLLM's V2 model runner")
    runner.livedraft_lora = loader.install(runner)
    mapping.install(runner)
    adaptive.install(AdaptiveVerificationManager)
