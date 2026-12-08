"""Which token belongs to which adapter, worked out on the GPU.

vLLM works it out on the CPU from how many tokens it scheduled for each request. With adaptive verification it decides on the
GPU how many of them to keep, so the CPU does not know. This also saves a wait for the GPU in every step.
"""

from __future__ import annotations

import numpy as np
import torch


def install(runner) -> None:
    """vLLM calls preprocess_state, make_lora_inputs and _set_active_loras one after another, on every real batch."""
    batch = []
    preprocess, set_active = runner.model_state.preprocess_state, runner._set_active_loras

    def preprocess_state(input_batch, *args, **kwargs):
        batch[:] = [input_batch]
        return preprocess(input_batch, *args, **kwargs)

    def set_active_loras(*args, **kwargs):
        if args or kwargs:
            return set_active(*args, **kwargs)
        activate(runner, batch.pop())

    runner.model_state.preprocess_state = preprocess_state
    runner.lora_state.make_lora_inputs = lambda *args: ()
    runner._set_active_loras = set_active_loras


def activate(runner, batch) -> None:
    from vllm.lora.model_manager import DEFAULT_LANGUAGE_WRAPPER_KEY

    manager, state, n = runner.lora_manager._adapter_manager, runner.lora_state, batch.num_reqs
    runner.lora_manager.set_active_adapters(state.get_activate_loras(batch.req_ids), None)
    slot_of = {a: i for i, a in enumerate(manager.lora_index_to_id) if a is not None}
    slots = np.fromiter((slot_of[int(a)] if a > 0 else -1 for a in state.lora_ids[batch.idx_mapping_np]), dtype=np.int64, count=n)

    trimmed = runner.adaptive_verification is not None and batch.num_draft_tokens > 0
    key, layout = ("livedraft", slots.tobytes(), batch.query_start_loc_np[: n + 1].tobytes()), tuple(manager.lora_index_to_id)
    if not trimmed and manager._last_mapping == key and manager._last_slot_layout == layout:
        return
    manager._last_mapping, manager._last_slot_layout = None if trimmed else key, layout
    fill(manager._get_punica_wrapper(DEFAULT_LANGUAGE_WRAPPER_KEY), slots, batch.query_start_loc, batch.num_tokens, manager.lora_slots, manager.vocab_size)


def fill(wrapper, slots: np.ndarray, starts: torch.Tensor, tokens: int, max_loras: int, vocab: int) -> None:
    """Write vLLM's mapping tensors. `slots` is each request's adapter slot or -1, and `starts` where its tokens start."""
    n, device = len(slots), starts.device
    used, which = np.unique(slots, return_inverse=True)
    used, which, request = to(used, device), to(which.reshape(-1).astype(np.int64), device), to(slots, device)
    ends = starts[1 : n + 1].contiguous()
    counts = (ends - starts[:n]).to(torch.int32)
    owner = torch.searchsorted(ends, torch.arange(tokens, device=device, dtype=ends.dtype), right=True).clamp_(max=n - 1)
    token = request[owner]

    wrapper.is_prefill = True
    wrapper.indices_len[:] = [tokens, n, n, tokens]
    wrapper._token_lora_indices[:tokens].copy_(token)
    wrapper._embeddings_indices[:tokens].copy_(token.clamp(min=0) * vocab)
    wrapper._sampler_indices[:n].copy_(request)
    wrapper._sampler_indices_padded[:n].copy_(torch.arange(n, device=device) + torch.where(request < 0, max_loras, request) * n)

    none = bool((slots < 0).all())
    for meta, of, count in ((wrapper.token_mapping_meta, token, counts), (wrapper.prompt_mapping_meta, request, torch.ones_like(counts))):
        meta.num_tokens_per_lora.zero_()
        meta.lora_token_start_loc.zero_()
        meta.active_lora_ids.fill_(-1)
        meta.no_lora_flag_cpu[0], meta.num_active_loras_cpu[0] = none, 0
        if none:
            continue
        k = len(used)
        meta.token_lora_mapping[: len(of)].copy_(of)
        meta.token_indices_sorted_by_lora_ids[: len(of)].copy_(torch.sort(of, stable=True)[1])
        meta.active_lora_ids[:k].copy_(used)
        meta.num_tokens_per_lora.index_add_(0, which, count)
        meta.lora_token_start_loc[1 : k + 1].copy_(torch.cumsum(meta.num_tokens_per_lora[:k], 0))
        meta.num_active_loras_cpu[0] = next((c for c in meta.captured_lora_counts if c >= k), k)


def to(array: np.ndarray, device) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    return tensor.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else tensor
