# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's lora_expand_op.py (version 0.33, Apache-2.0), changed by livedraft: it starts only as many
programs as there are tokens for, reads adapters through the page table, and skips the ranks an adapter does not have.

Based on:
Chen, L., Ye, Z., Wu, Y., Zhuo, D., Ceze, L., & Krishnamurthy, A. (2023).
Punica: Multi-Tenant LoRA Serving.
https://arxiv.org/abs/2310.18547
"""

import torch

from vllm import envs
from vllm.lora.ops.triton_ops.kernel_utils import do_expand_kernel
from vllm.lora.ops.triton_ops.utils import (
    _get_lora_b_ptr,
    get_lora_op_configs,
    supports_pdl,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from . import pages


# What we tuned on an H100. A page is one block of ranks, so block_k must be pages.PAGE.
CONFIG = dict(block_m=16, block_n=256, block_k=16, num_warps=4, num_ctas=1, num_stages=2)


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
def _do_expand_paged(
    pid_n,
    lora_id,
    slice_id,
    input_ptr,
    lora_ptr,
    out_ptr,
    N,
    K,
    M_LEN,
    ram,
    slice_start_loc,
    input_d0_stride,
    input_d1_stride,
    input_d2_stride,
    output_d0_stride,
    output_d1_stride,
    page_ptr,
    page_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SLICE_NUM: tl.constexpr,
    CAST_TYPE: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """do_expand_kernel for paged weights: ranks BLOCK_K*p.. of B are the [N, BLOCK_K] page PT[slot, p]."""
    if SLICE_NUM == 1:
        cur_input_ptr = input_ptr
        cur_lora_ptr = lora_ptr
        cur_slice_start = slice_start_loc
    else:
        cur_input_ptr = input_ptr + slice_id * input_d0_stride
        cur_lora_ptr = tl.load(lora_ptr + slice_id).to(
            tl.pointer_type(out_ptr.dtype.element_ty)
        )
        cur_slice_start = tl.load(slice_start_loc + slice_id)
    offset_n = tl.arange(0, BLOCK_N) + pid_n * BLOCK_N
    rbn = tl.max_contiguous(tl.multiple_of(offset_n % N, BLOCK_N), BLOCK_N)
    offset_k = tl.arange(0, BLOCK_K)
    a_ptr = (
        cur_input_ptr
        + ram[:, None] * input_d1_stride
        + offset_k[None, :] * input_d2_stride
    )
    pages = page_ptr + lora_id * page_stride
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for p in range(tl.cdiv(K, BLOCK_K)):
        page = tl.load(pages + p).to(tl.int64)
        tiled_b = tl.load(
            cur_lora_ptr
            + page * N * BLOCK_K
            + rbn[None, :] * BLOCK_K
            + offset_k[:, None]
        )
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        tiled_a = tl.load(a_ptr)
        if CAST_TYPE:
            tiled_a = tiled_a.to(cur_lora_ptr.dtype.element_ty)
        accumulator += tl.dot(tiled_a, tiled_b)
        a_ptr += BLOCK_K * input_d2_stride
    tiled_c = accumulator.to(cur_lora_ptr.dtype.element_ty)
    offset_cn = tl.arange(0, BLOCK_N) + pid_n * BLOCK_N + cur_slice_start
    offset_cm = tl.arange(0, BLOCK_M)
    c_ptr = (
        out_ptr
        + ram[:, None].to(tl.int64) * output_d0_stride
        + offset_cn[None, :] * output_d1_stride
    )
    c_mask = (offset_cm[:, None] < M_LEN) & (offset_cn[None, :] < (cur_slice_start + N))
    if ADD_INPUTS:
        tiled_c += tl.load(c_ptr, mask=c_mask)
    tl.store(c_ptr, tiled_c, mask=c_mask)


@triton.jit
def _lora_expand_kernel(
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
    slice_start_loc,
    input_d0_stride,
    input_d1_stride,
    input_d2_stride,  # 1
    ls_d0_ptr,
    ls_d1_ptr,
    ls_d2_ptr,  # 1
    output_d0_stride,
    output_d1_stride,  # 1
    output_hs_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    CAST_TYPE: tl.constexpr,
    SLICE_NUM: tl.constexpr,
    SAME_STRIDE: tl.constexpr,
    USE_GDC: tl.constexpr,
    launch_pdl: tl.constexpr,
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
    cta_n_num = tl.cdiv(N, BLOCK_N)
    cta_m_num = tl.cdiv(M, BLOCK_M)

    pid_mn = tl.program_id(axis=0)
    slice_id = tl.program_id(axis=1)
    if WORKLIST_:
        pid_n = pid_mn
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
        pid_m = pid_mn % cta_m_num
        pid_n = (pid_mn // cta_m_num) % cta_n_num
        lora_idx = tl.program_id(axis=2)

    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        # Early exit for the no-lora case.
        return

    if RANKAWARE_:
        # Columns of B past this adapter's rank are zero: do not read them.
        lora_rank = tl.load(rank_ptr + slice_id * rank_stride + lora_id)
        if lora_rank <= 0:
            return
        K = tl.minimum(K, tl.cdiv(lora_rank, BLOCK_K) * BLOCK_K)

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)

    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        # Early exit CTA.
        return

    # When the output dimensions of each slice are the same,cur_n=N, otherwise
    # cur_n=tl.load(output_hs_ptr + slice_id), this situation exists in GQA's
    # qkv linear.
    curr_N = N if SAME_STRIDE else tl.load(output_hs_ptr + slice_id)
    if pid_n * BLOCK_N >= curr_N:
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

    if PAGED_:
        _do_expand_paged(
            pid_n,
            lora_id,
            slice_id,
            input_ptr,
            lora_ptr,
            out_ptr,
            curr_N,
            K,
            cta_m_len,
            ram,
            slice_start_loc,
            input_d0_stride,
            input_d1_stride,
            input_d2_stride,
            output_d0_stride,
            output_d1_stride,
            page_ptr,
            page_stride,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            SLICE_NUM,
            CAST_TYPE,
            ADD_INPUTS,
            USE_GDC,
        )
    else:
        do_expand_kernel(
            pid_n,
            lora_id,
            slice_id,
            input_ptr,
            lora_ptr,
            out_ptr,
            curr_N,
            K,
            cta_m_len,
            ram,  # array identifying the rows of Input ptr to operate on
            slice_start_loc,
            # input ptr strides
            input_d0_stride,
            input_d1_stride,
            input_d2_stride,
            # lora ptr strides
            ls_d0_ptr,
            ls_d1_ptr,
            ls_d2_ptr,
            # out ptr strides
            output_d0_stride,
            output_d1_stride,
            # constants
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            SAME_STRIDE,
            SLICE_NUM,
            EVEN_K,
            CAST_TYPE,
            ADD_INPUTS,
            USE_GDC,
        )


@torch.inference_mode()
def _lora_expand(
    inputs: torch.Tensor,  # shape [num_slices, num_tokens, lora_rank]
    lora_b_weights: list[torch.Tensor],  # shape [num_lora, hidden_size, lora_rank]
    output_tensor: torch.Tensor,  # shape [num_tokens, hidden_size * num_slices]
    token_lora_mapping: torch.Tensor,  # shape [num_tokens]
    token_indices_sorted_by_lora_ids: torch.Tensor,  # shape [num_tokens]
    num_tokens_per_lora: torch.Tensor,  # shape [max-loras + 1]
    lora_token_start_loc: torch.Tensor,  # shape [max-loras + 2]
    lora_ids: torch.Tensor,  # shape [max-loras + 1]
    no_lora_flag_cpu: torch.Tensor,  # shape [1]
    num_active_loras: torch.Tensor,  # CPU tensor [1], number of active LoRAs
    offset_start: int = 0,
    add_inputs: bool = False,
) -> None:
    """Args:
    inputs (torch.Tensor): input tensor
    lora_b_weights (list[torch.Tensor]): lora'b weight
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
    offset_start (int, optional): Offset start for output_tensor.
        Defaults to 0.
    add_inputs (bool, optional): Whether to add the input tensor to the
        output tensor. Defaults to False.

    """
    assert no_lora_flag_cpu.numel() == 1
    if no_lora_flag_cpu.item():
        # None of the inputs require LoRA.
        return

    assert inputs.dtype in [torch.float16, torch.bfloat16, torch.float32]
    for weight in lora_b_weights:
        assert weight.dtype in [torch.float16, torch.bfloat16]

    assert inputs.size(0) == len(lora_b_weights)
    assert output_tensor.is_contiguous()

    # metadata sanity check.
    M = inputs.size(1)
    assert token_lora_mapping.size(0) == M
    assert token_lora_mapping.size(0) == token_indices_sorted_by_lora_ids.size(0)
    assert lora_ids.size(0) == num_tokens_per_lora.size(0)
    assert lora_token_start_loc.size(0) == lora_ids.size(0) + 1

    paged = pages.is_paged(lora_b_weights)
    if paged:
        (
            slice_start_tensor,
            lora_ptr_tensor,
            hidden_sizes_tensor,
            same_stride,
            MAX_N,
        ) = pages.b_args(lora_b_weights, offset_start)
        lora_strides_d0_tensor = lora_strides_d1_tensor = lora_strides_d2_tensor = 0
    else:
        (
            slice_start_tensor,
            lora_ptr_tensor,
            lora_strides_d0_tensor,
            lora_strides_d1_tensor,
            lora_strides_d2_tensor,
            hidden_sizes_tensor,
            same_stride,
            MAX_N,
        ) = _get_lora_b_ptr(lora_b_weights, offset_start, inputs.device)

    K = lora_b_weights[0].shape[-1]  # K= rank
    ADD_INPUTS = add_inputs
    MAX_LORAS = lora_ids.size(0)
    CAST_TYPE = False
    NUM_SLICES = len(lora_b_weights)

    # Triton kernel configs.
    kernel_config = get_lora_op_configs(
        op_type="expand",
        max_loras=MAX_LORAS,
        batch=M,
        hidden_size=MAX_N,
        rank=K,
        num_slices=NUM_SLICES,
        add_inputs=add_inputs,
    )
    if paged:
        kernel_config = CONFIG
    BLOCK_M = kernel_config["block_m"]
    BLOCK_N = kernel_config["block_n"]
    BLOCK_K = kernel_config["block_k"]
    NUM_WARPS = kernel_config["num_warps"]
    NUM_CTAS = kernel_config["num_ctas"]
    NUM_STAGES = kernel_config["num_stages"]

    EVEN_K = K % BLOCK_K == 0  # type: ignore
    assert not paged or (BLOCK_K == pages.PAGE and EVEN_K)

    if inputs.dtype == torch.float32 and lora_b_weights[0].dtype in [
        torch.float16,
        torch.bfloat16,
    ]:
        CAST_TYPE = True
        # Pipelined wgmma with a register A operand is miscompiled by
        # ptxas < 13.3 on SM90 (triton-lang/triton#9433).
        if current_platform.is_cuda() and current_platform.is_device_capability(90):
            NUM_STAGES = 1

    # TODO (varun): This grid formulation maximizes parallelization at the
    # cost of wasteful thread block launch when only a few input tokens require
    # LoRA. This might not be the best in all cases.
    blocks = triton.cdiv(M, BLOCK_M)
    num_loras = num_active_loras.item()
    worklist = True
    num_blocks = min(M, blocks + num_loras, blocks * num_loras)
    grid = (
        triton.cdiv(MAX_N, BLOCK_N) * (1 if worklist else blocks),
        NUM_SLICES,
        num_blocks if worklist else num_loras,
    )

    # PDL only works when dual-stream is being used.
    use_gdc = supports_pdl(inputs.device) and envs.VLLM_LORA_ENABLE_DUAL_STREAM
    _lora_expand_kernel[grid](
        inputs,
        lora_ptr_tensor,
        output_tensor,
        M,
        MAX_N,
        K,
        token_indices_sorted_by_lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        lora_ids,
        slice_start_tensor,
        inputs.stride(0),
        inputs.stride(1),
        inputs.stride(2),
        lora_strides_d0_tensor,
        lora_strides_d1_tensor,
        lora_strides_d2_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        hidden_sizes_tensor,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        ADD_INPUTS,
        CAST_TYPE,
        NUM_SLICES,
        same_stride,
        use_gdc,
        num_warps=NUM_WARPS,
        num_ctas=NUM_CTAS,
        num_stages=NUM_STAGES,
        launch_pdl=use_gdc,
        WORKLIST_=worklist,
        RANKAWARE_=True,
        rank_ptr=pages.ranks_of(lora_b_weights),
        rank_stride=pages.ranks.shape[2],
        PAGED_=paged,
        page_ptr=pages.table if paged else None,
        page_stride=pages.table.shape[1] if paged else 0,
        MAX_LORAS=MAX_LORAS if worklist else 0,
        LORA_SLOTS=triton.next_power_of_2(MAX_LORAS) if worklist else 1,
    )
