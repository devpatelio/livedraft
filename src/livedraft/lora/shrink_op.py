# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's lora_shrink_op.py (version 0.33, Apache-2.0), changed by livedraft: it starts only as many
programs as there are tokens for, reads adapters through the page table, and skips the ranks an adapter does not have.

Based on:
Chen, L., Ye, Z., Wu, Y., Zhuo, D., Ceze, L., & Krishnamurthy, A. (2023).
Punica: Multi-Tenant LoRA Serving.
https://arxiv.org/abs/2310.18547
"""

import torch

from vllm import envs
from vllm.lora.ops.triton_ops.kernel_utils import do_shrink_kernel
from vllm.lora.ops.triton_ops.utils import (
    _get_lora_a_ptr,
    get_lora_op_configs,
    is_batch_invariant,
    supports_pdl,
)
from vllm.triton_utils import tl, triton

from . import pages

# What we tuned on an H100. A page is one block of ranks, so block_n must be pages.PAGE.
CONFIG = dict(block_m=16, block_n=16, block_k=128, split_k=8, group_size_m=8, num_warps=4, num_ctas=1, num_stages=2)

# Batch-invariant shrink splits K into this many fixed partials (no atomics).
_BI_SPLIT_K = 8


@triton.jit
def _lora_shrink_reduce_kernel(
    partial_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    token_indices_sorted_by_lora_ids,
    num_tokens_per_lora,
    lora_token_start_loc,
    lora_ids,
    scaling,
    partial_d0_stride,
    partial_d1_stride,
    partial_d2_stride,
    partial_d3_stride,
    output_d0_stride,
    output_d1_stride,
    output_d2_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    cta_n_num = tl.cdiv(N, BLOCK_N)
    cta_m_num = tl.cdiv(M, BLOCK_M)
    pid_m_n = tl.program_id(axis=0)
    num_pid_in_group = GROUP_SIZE_M * cta_n_num
    group_id = pid_m_n // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(cta_m_num - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid_m_n % num_pid_in_group) % group_size_m)
    pid_n = (pid_m_n % num_pid_in_group) // group_size_m

    slice_id = tl.program_id(axis=1)
    lora_idx = tl.program_id(axis=2)
    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        return

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)
    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        return

    cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)
    lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
    cta_lora_seq_indices = (
        token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset
    )
    offset_m = tl.arange(0, BLOCK_M) % cta_m_len
    ram = tl.load(cta_lora_seq_indices + offset_m)
    offset_n = tl.arange(0, BLOCK_N) + pid_n * BLOCK_N
    offset_cm = tl.arange(0, BLOCK_M)
    mask = (offset_cm[:, None] < cta_m_len) & (offset_n[None, :] < N)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for split_id in range(SPLIT_K):
        partial_in = (
            partial_ptr
            + slice_id.to(tl.int64) * partial_d0_stride
            + tl.cast(split_id, tl.int64) * partial_d1_stride
            + ram[:, None] * partial_d2_stride
            + offset_n[None, :] * partial_d3_stride
        )
        accumulator += tl.load(partial_in, mask=mask, other=0.0)

    output = (
        out_ptr
        + slice_id * output_d0_stride
        + ram[:, None] * output_d1_stride
        + offset_n[None, :] * output_d2_stride
    )
    tl.store(output, accumulator * scaling, mask=mask)


@triton.jit
def _find_lora_block(
    block_id,
    lora_ids,
    num_tokens_per_lora,
    MAX_LORAS: tl.constexpr,
    LORA_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Map a block id to (index of its LoRA, block of rows within that LoRA).

    Blocks are numbered LoRA by LoRA, so only about M / BLOCK_M + num_loras of
    them exist. Returns an index >= MAX_LORAS for ids past the last block.
    """
    slots = tl.arange(0, LORA_SLOTS)
    in_range = slots < MAX_LORAS
    ids = tl.load(lora_ids + slots, mask=in_range, other=-1)
    sizes = tl.load(num_tokens_per_lora + slots, mask=in_range, other=0)
    blocks = tl.where(ids >= 0, (sizes + BLOCK_M - 1) // BLOCK_M, 0)
    before = tl.cumsum(blocks, axis=0) <= block_id
    lora_idx = tl.sum(before.to(tl.int32), axis=0)
    pid_m = block_id - tl.sum(tl.where(before, blocks, 0), axis=0)
    return lora_idx, pid_m


@triton.jit
def _lora_shrink_kernel(
    input_ptr,
    lora_ptr,
    out_ptr,
    M,
    N,
    K,
    token_indices_sorted_by_lora_ids,
    num_tokens_per_lora,
    lora_token_start_loc,
    lora_ids,
    scaling,
    input_d0_stride,
    input_d1_stride,
    lora_d0_stride,
    lora_d1_stride,
    lora_d2_stride,
    output_d0_stride,
    output_d1_stride,
    output_d2_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SLICE_NUM: tl.constexpr,
    USE_GDC: tl.constexpr,
    launch_pdl: tl.constexpr,
    STORE_PARTIALS: tl.constexpr = False,
    output_split_stride=0,
    PARTIAL_N: tl.constexpr = 0,
    PARTIAL_K: tl.constexpr = 0,
    WORKLIST_: tl.constexpr = False,
    MAX_LORAS: tl.constexpr = 0,
    LORA_SLOTS: tl.constexpr = 1,
    RANKAWARE_: tl.constexpr = False,
    rank_ptr=None,
    rank_stride=0,
    PAGED_: tl.constexpr = False,
    page_ptr=None,
    page_stride=0,
):
    if STORE_PARTIALS:
        # The split-K partial stage specializes on N and K.
        N = PARTIAL_N
        K = PARTIAL_K
    cta_n_num = tl.cdiv(N, BLOCK_N)
    cta_m_num = tl.cdiv(M, BLOCK_M)

    pid_sk_m_n = tl.program_id(axis=0)
    pid_sk = pid_sk_m_n % SPLIT_K

    pid_m_n = pid_sk_m_n // SPLIT_K
    slice_id = tl.program_id(axis=1)
    if WORKLIST_:
        pid_n = pid_m_n
        lora_idx, pid_m = _find_lora_block(
            tl.program_id(axis=2),
            lora_ids,
            num_tokens_per_lora,
            MAX_LORAS,
            LORA_SLOTS,
            BLOCK_M,
        )
        if lora_idx >= MAX_LORAS:
            return
    else:
        num_pid_in_group = GROUP_SIZE_M * cta_n_num
        group_id = pid_m_n // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(cta_m_num - first_pid_m, GROUP_SIZE_M)

        # Column-major ordering within groups for better cache reuse
        pid_m = first_pid_m + ((pid_m_n % num_pid_in_group) % group_size_m)
        pid_n = (pid_m_n % num_pid_in_group) // group_size_m

        lora_idx = tl.program_id(axis=2)

    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        # Early exit for the no-lora case.
        return

    if RANKAWARE_:
        # Rows of A past this adapter's rank are zero, and so is the output.
        if pid_n * BLOCK_N >= tl.load(rank_ptr + slice_id * rank_stride + lora_id):
            return

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)

    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        # Early exit CTA.
        return

    # num rows this CTA should process.
    cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)

    # Identify all rows that this CTA should process.
    lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
    cta_lora_seq_indices = (
        token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset
    )
    # Load all relevant row indices.
    offset_m = tl.arange(0, BLOCK_M) % cta_m_len
    ram = tl.load(cta_lora_seq_indices + offset_m)

    lora_index = lora_id
    if PAGED_:
        # BLOCK_N is one page, so this CTA's rows of A are page PT[slot, pid_n]. do_shrink_kernel adds pid_n blocks itself.
        lora_index = tl.load(page_ptr + lora_id * page_stride + pid_n) - pid_n

    do_shrink_kernel(
        pid_n,
        pid_sk,
        slice_id,
        lora_index,
        input_ptr,
        lora_ptr,
        out_ptr,
        N,
        K,
        cta_m_len,
        ram,  # array identifying the rows of Input ptr to operate on
        # input strides
        input_d0_stride,
        input_d1_stride,
        # lora strides
        lora_d0_stride,
        lora_d1_stride,
        lora_d2_stride,
        # output strides
        output_d0_stride,
        output_d1_stride,
        output_d2_stride,
        output_split_stride,
        scaling,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        SPLIT_K,
        SLICE_NUM,
        USE_GDC,
        STORE_PARTIALS,
    )


@torch.inference_mode()
def _lora_shrink(
    inputs: torch.Tensor,  #  shape [num_tokens, hidden_size]
    lora_a_weights: list[torch.Tensor],  # shape [num_loras, lora_rank, hidden_size]
    output_tensor: torch.Tensor,  # shape [num_slices, num_tokens, lora_rank]
    token_lora_mapping: torch.Tensor,  # shape [num_tokens]
    token_indices_sorted_by_lora_ids: torch.Tensor,  # shape [num_tokens]
    num_tokens_per_lora: torch.Tensor,  # shape [max-loras + 1]
    lora_token_start_loc: torch.Tensor,  # shape [max-loras + 2]
    lora_ids: torch.Tensor,  # shape [max-loras + 1]
    no_lora_flag_cpu: torch.Tensor,  # shape [1]
    num_active_loras: torch.Tensor,  # CPU tensor [1], number of active LoRAs
    scaling: float,
) -> None:
    """Args:
    inputs (torch.Tensor): Input tensor
    lora_a_weights (list[torch.Tensor]): LoRA weights
    output_tensor (torch.Tensor): output tensor
    token_lora_mapping (torch.Tensor): A tensor mapping each input token
        to the lora-id related to that token. A value of -1 indicates that
        LoRA doesn't apply to that token.
    token_indices_sorted_by_lora_ids (torch.Tensor): Row/Token indices from
        the A matrix grouped by LoRA IDs.
    num_tokens_per_lora (torch.Tensor): num_tokens_per_lora[i] is the number
        of tokens that are to be processed by LoRA ID lora_ids[i]
    lora_token_start_loc (torch.Tensor): A cumulative sum of
        num_tokens_per_lora. lora_token_start_loc[0] is always 0 so that
        lora_token_start_loc[i], along with num_tokens_per_lora[i]
        identifies the region in token_indices_sorted_by_lora_ids that
        LoRA lora_ids[i] should process.
    lora_ids (torch.Tensor): LoRA ids to process.
    no_lora_flag_cpu (torch.Tensor): A CPU tensor of size 1, that indicates
        if there are any requests that require LoRA.
    num_active_loras (torch.Tensor): A CPU tensor of size 1, containing the
        number of active LoRAs. Stored as a tensor (not int) so
        torch.compile treats it as dynamic rather than a constant.
    scaling (float): Scaling factor.

    """
    assert no_lora_flag_cpu.numel() == 1
    if inputs.size(0) == 0:
        # An empty first call has no work to do.
        return
    partials: torch.Tensor | None = None
    if is_batch_invariant:
        # Allocated before the no-LoRA return so profiling sees the scratch.
        # Per-call allocation keeps each CUDA graph's scratch in its own pool.
        partials = torch.empty(
            (
                output_tensor.size(0),
                _BI_SPLIT_K,
                inputs.size(0),
                output_tensor.size(-1),
            ),
            dtype=torch.float32,
            device=output_tensor.device,
        )
    if no_lora_flag_cpu.item():
        # None of the inputs require LoRA.
        return

    assert inputs.dtype == lora_a_weights[0].dtype
    assert inputs.dtype in [torch.float16, torch.bfloat16]
    for weight in lora_a_weights:
        assert weight.dtype in [torch.float16, torch.bfloat16]

    assert inputs.size(1) == lora_a_weights[0].size(-1)
    inputs = inputs.contiguous()
    assert output_tensor.is_contiguous()

    # metadata sanity check
    M = inputs.size(0)
    assert token_lora_mapping.size(0) == M
    assert token_lora_mapping.size(0) == token_indices_sorted_by_lora_ids.size(0)
    assert lora_ids.size(0) == num_tokens_per_lora.size(0)
    assert lora_token_start_loc.size(0) == lora_ids.size(0) + 1

    output_tensor.zero_()

    paged = pages.is_paged(lora_a_weights)
    N, K = lora_a_weights[0].shape[-2:]  # K=hidden_size,N=rank
    if paged:
        lora_ptr_tensor = pages.a_args(lora_a_weights)
        lora_strides_d0, lora_strides_d1, lora_strides_d2 = pages.PAGE * K, K, 1
    else:
        (lora_ptr_tensor, lora_strides_d0, lora_strides_d1, lora_strides_d2) = (
            _get_lora_a_ptr(lora_a_weights, inputs.device)
        )
    NUM_SLICES = len(lora_a_weights)
    MAX_LORAS = lora_ids.size(0)

    # Triton kernel configs
    kernel_config = get_lora_op_configs(
        "shrink",
        max_loras=MAX_LORAS,
        batch=M,
        hidden_size=K,
        rank=N,
        num_slices=NUM_SLICES,
    )
    if paged:
        kernel_config = CONFIG
    BLOCK_M = kernel_config["block_m"]
    BLOCK_N = kernel_config["block_n"]
    BLOCK_K = kernel_config["block_k"]
    SPLIT_K = kernel_config["split_k"]
    assert not paged or (BLOCK_N == pages.PAGE)
    NUM_WARPS = kernel_config["num_warps"]
    NUM_STAGES = kernel_config["num_stages"]
    NUM_CTAS = kernel_config["num_ctas"]
    GROUP_SIZE_M = kernel_config.get("group_size_m", 8)

    # Every M must keep the same K partition for batch invariance.
    if partials is not None:
        BLOCK_K = 256
        SPLIT_K = _BI_SPLIT_K
    EVEN_K = K % (BLOCK_K * SPLIT_K) == 0  # type: ignore

    # TODO (varun): This grid formulation maximizes parallelization at the
    # cost of wasteful thread block launch when only few of the input tokens
    # require LoRA. This might not be the best in all cases.
    blocks = triton.cdiv(M, BLOCK_M)
    num_loras = num_active_loras.item()
    worklist = partials is None
    num_blocks = min(M, blocks + num_loras, blocks * num_loras)
    grid = (
        SPLIT_K * triton.cdiv(N, BLOCK_N) * (1 if worklist else blocks),
        NUM_SLICES,
        num_blocks if worklist else num_loras,
    )

    # PDL only works when dual-stream is being used.
    use_gdc = (
        supports_pdl(inputs.device)
        and envs.VLLM_LORA_ENABLE_DUAL_STREAM
        and partials is None
    )
    first_out = output_tensor if partials is None else partials
    partial_args = {}
    if partials is not None:
        partial_args = dict(
            STORE_PARTIALS=True,
            output_split_stride=partials.stride(1),
            PARTIAL_N=N,
            PARTIAL_K=K,
        )
    _lora_shrink_kernel[grid](
        inputs,
        lora_ptr_tensor,
        first_out,
        M,
        N,
        K,
        token_indices_sorted_by_lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        lora_ids,
        scaling,
        inputs.stride(0),
        inputs.stride(1),
        lora_strides_d0,
        lora_strides_d1,
        lora_strides_d2,
        first_out.stride(0),
        first_out.stride(-2),
        first_out.stride(-1),
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        SPLIT_K,
        GROUP_SIZE_M,
        NUM_SLICES,
        use_gdc,
        num_warps=NUM_WARPS,
        num_ctas=NUM_CTAS,
        num_stages=NUM_STAGES,
        launch_pdl=use_gdc,
        WORKLIST_=worklist,
        RANKAWARE_=True,
        rank_ptr=pages.ranks_of(lora_a_weights),
        rank_stride=pages.ranks.shape[2],
        PAGED_=paged,
        page_ptr=pages.table if paged else None,
        page_stride=pages.table.shape[1] if paged else 0,
        MAX_LORAS=MAX_LORAS if worklist else 0,
        LORA_SLOTS=triton.next_power_of_2(MAX_LORAS) if worklist else 1,
        **partial_args,
    )
    if partials is not None:
        _lora_shrink_reduce_kernel[(grid[0] // SPLIT_K, *grid[1:])](
            partials,
            output_tensor,
            M,
            N,
            token_indices_sorted_by_lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            lora_ids,
            scaling,
            *partials.stride(),
            *output_tensor.stride(),
            BLOCK_M,
            BLOCK_N,
            SPLIT_K,
            GROUP_SIZE_M,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
