"""Tree verification for DFlash (prototype). LIVEDRAFT_TREE=1 with num_speculative_tokens N (<= 15) and --attention-backend TRITON_ATTN.

DFlash predicts every position of its block in one pass, so one pass already gives a distribution per position. Instead of the chain of
argmax tokens, each request gets the N paths of highest drafter probability over its top-4 tokens at the first 7 positions (at most two
tokens off the argmax), verified together in one target pass. The pieces:

    drafter        sample_draft returns the N tree nodes, parents before children, and keeps each request's depths and ancestor mask
    positions      after prepare_inputs, a node's position is its request's root position plus its depth (its KV slot stays its query slot)
    attention      the target's layers add a per-request bias: -inf between a node and every query token that is not its ancestor
                   (vLLM's Triton kernel takes one bias for all requests; a copy of it here reads one per request)
    acceptance     greedy: a node is accepted if its parent is and the target's argmax at its parent is its token; the deepest accepted
                   node's path, then the target's token after it, are the sampled tokens
    compaction     before the drafter runs, the accepted path's KV entries and hidden states move to the first slots after the root, so
                   vLLM and DFlash carry on as if the path had been a chain

Greedy requests only. Not with adaptive verification, pipeline parallelism or the livedraft trainer.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import logging
import os
import sys
import tempfile

import torch

log = logging.getLogger("vllm.livedraft")


def _kernels():
    """the tree's per-step work as one kernel each, so a step costs a few launches instead of ~80 small torch ops"""
    from vllm.triton_utils import tl, triton

    @triton.jit
    def prepare(qsl, cu, idx, positions, depth_s, bias_slot, bias, rows_out, pos_out, root_out, drafts_out, n,
                N: tl.constexpr, NP: tl.constexpr, Q: tl.constexpr, QP: tl.constexpr):
        """per batch row b: depth positions for its nodes (applied later), its root and draft count, and its attention bias"""
        b = tl.program_id(0)
        ii = tl.arange(0, QP); m2 = (ii[:, None] < Q) & (ii[None, :] < Q); o2 = ii[:, None] * Q + ii[None, :]
        real = b < n
        q0 = tl.load(qsl + b, mask=real, other=0); q1 = tl.load(qsl + b + 1, mask=real, other=0)
        c0 = tl.load(cu + b, mask=real, other=0); c1 = tl.load(cu + b + 1, mask=real, other=1)
        drafts = c1 - c0 - 1; root = q1 - drafts - 1; slot = tl.load(idx + b, mask=real, other=0)
        rp = tl.load(positions + root, mask=real, other=0)
        jj = tl.arange(0, NP); ok = (jj < drafts) & real
        dep = tl.load(depth_s + slot * N + jj, mask=jj < N, other=0)
        tl.store(rows_out + b * N + jj, tl.where(ok, root + 1 + jj, root), mask=(jj < N) & real)
        tl.store(pos_out + b * N + jj, tl.where(ok, rp + dep, rp), mask=(jj < N) & real)
        tl.store(root_out + b, root, mask=real); tl.store(drafts_out + b, drafts, mask=real)
        tree = real & (drafts > 0) & ((q1 - q0) == drafts + 1)
        keep = ii <= drafts
        v = tl.load(bias_slot + slot * Q * Q + o2, mask=m2 & keep[:, None] & keep[None, :] & tree, other=0.0)
        tl.store(bias + b * Q * Q + o2, v, mask=m2)

    @triton.jit
    def accept(am, ds, cu, idx, par_s, depth_s, sampled, sampled_stride, num_sampled, path_s, acc_s, n_ds, N: tl.constexpr, D: tl.constexpr):
        """greedy tree acceptance for request b: nodes in order (parents first), the deepest accepted node, its path and the bonus token"""
        b = tl.program_id(0)
        c0 = tl.load(cu + b); c1 = tl.load(cu + b + 1); drafts = c1 - c0 - 1; slot = tl.load(idx + b)
        bits = tl.zeros((), dtype=tl.int32); a = tl.zeros((), dtype=tl.int64); best = tl.zeros((), dtype=tl.int64) - 1
        for i in range(N):
            live = i < drafts
            tok = tl.load(ds + c0 + 1 + i, mask=live & (c0 + 1 + i < n_ds), other=-2).to(tl.int64)
            p = tl.load(par_s + slot * N + i)
            t = tl.load(am + c0 + 1 + p, mask=live, other=-3)
            pok = (p < 0) | (((bits >> tl.maximum(p, 0).to(tl.int32)) & 1) == 1)
            ok = live & (tok == t) & pok
            bits = bits | (ok.to(tl.int32) << i)
            dep = tl.load(depth_s + slot * N + i)
            better = ok & (dep > a)
            a = tl.where(better, dep, a); best = tl.where(better, i, best)
        node = best
        for k in range(D):
            d = a - k
            on = d >= 1
            tl.store(path_s + slot * D + d - 1, node + 1, mask=on)
            tl.store(sampled + b * sampled_stride + d - 1, tl.load(ds + c0 + 1 + node, mask=on, other=0).to(tl.int64), mask=on)
            node = tl.where(on, tl.load(par_s + slot * N + node, mask=on, other=0), node)
        bonus = tl.where(a > 0, c0 + 1 + best, c0)
        tl.store(sampled + b * sampled_stride + a, tl.load(am + bonus))
        tl.store(num_sampled + b, (a + 1).to(tl.int32)); tl.store(acc_s + slot, a)

    @triton.jit
    def rows(x, stride, width, root_out, drafts_out, idx, path_s, acc_s, D: tl.constexpr, BLOCK: tl.constexpr):
        """move request b's accepted rows of x to the rows after its root, depth 1 first (no read after an overwrite)"""
        b, w = tl.program_id(0), tl.program_id(1)
        slot = tl.load(idx + b); root = tl.load(root_out + b)
        a = tl.where(tl.load(drafts_out + b) > 0, tl.load(acc_s + slot), 0)
        offs = w * BLOCK + tl.arange(0, BLOCK); m = offs < width
        for d in range(1, D + 1):
            src = root + tl.load(path_s + slot * D + d - 1)
            on = (d <= a) & (src != root + d)
            tl.store(x + (root + d) * stride + offs, tl.load(x + src * stride + offs, mask=m & on), mask=m & on)

    @triton.jit
    def kv_move(ptrs, slot_map, root_out, drafts_out, idx, path_s, acc_s, sb, sh, ss, heads: tl.constexpr, bs: tl.constexpr, row: tl.constexpr, D: tl.constexpr):
        """one program per (layer, request): its accepted path's K and V entries, depth 1 first; caches [blocks, heads, bs, row]"""
        layer, b = tl.program_id(0), tl.program_id(1)
        base = tl.load(ptrs + layer).to(tl.pointer_type(tl.bfloat16))
        slot = tl.load(idx + b); root = tl.load(root_out + b)
        a = tl.where(tl.load(drafts_out + b) > 0, tl.load(acc_s + slot), 0)
        offs = tl.arange(0, row)
        for d in range(1, D + 1):
            q = root + tl.load(path_s + slot * D + d - 1)
            if (d <= a) & (q != root + d):
                s = tl.load(slot_map + q).to(tl.int64); t = tl.load(slot_map + root + d).to(tl.int64)
                for h in range(heads):
                    x = (s // bs) * sb + h * sh + (s % bs) * ss
                    y = (t // bs) * sb + h * sh + (t % bs) * ss
                    tl.store(base + y + offs, tl.load(base + x + offs))

    return prepare, accept, rows, kv_move
DEPTH, TOP = 7, 4
STATE = {"target": False}


def candidate_paths(depth: int = DEPTH, top: int = TOP):
    """every path of ranks with at most two off the argmax, prefixes first"""
    paths = sorted({p[:d] for p in itertools.product(range(top), repeat=depth) if sum(r > 0 for r in p) <= 2 for d in range(1, depth + 1)}, key=lambda p: (len(p), p))
    index = {p: i for i, p in enumerate(paths)}
    ranks = torch.tensor([list(p) + [0] * (depth - len(p)) for p in paths])
    lengths = torch.tensor([len(p) for p in paths])
    parent = torch.tensor([index[p[:-1]] if len(p) > 1 else -1 for p in paths])
    prefix = torch.zeros(len(paths), len(paths), dtype=torch.bool)       # prefix[a, b]: path a is b or an ancestor of b
    for b, p in enumerate(paths):
        for d in range(1, len(p) + 1):
            prefix[index[p[:d]], b] = True
    return ranks, lengths, parent, prefix


def patched_attention():
    """vLLM's Triton unified attention, with qq_bias read per request: bias [requests * Q, Q], rows past Q get none"""
    from vllm.v1.attention.ops import triton_unified_attention as ua

    src = open(ua.__file__).read()
    a = "        qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0"
    b = "            S += load_qq_bias_tile(\n                qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0\n            )"
    assert src.count(a) == 1 and src.count(b) == 1, "vLLM's Triton attention changed"
    src = src.replace(a, "        qq_bias_row_ptrs = qq_bias_ptr + seq_idx.to(tl.int64) * qq_bias_stride_0 * qq_bias_stride_0 + tl.minimum(query_pos, qq_bias_stride_0 - 1)[:, None] * qq_bias_stride_0")
    # only tiles that reach the query rows' own keys can carry bias: skip the load for the whole context before them
    src = src.replace(b, "            if (j + 1) * TILE_SIZE > context_len:\n                S += tl.where((query_pos < qq_bias_stride_0)[:, None], load_qq_bias_tile(qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0), 0.0)")
    d = tempfile.mkdtemp(prefix="livedraft_tree_"); path = os.path.join(d, "livedraft_tree_attention.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("livedraft_tree_attention", path); mod = importlib.util.module_from_spec(spec); sys.modules["livedraft_tree_attention"] = mod; spec.loader.exec_module(mod)
    return mod.unified_attention


class Tree:
    def __init__(self, runner):
        spec = runner.speculator
        self.runner, self.spec, self.N = runner, spec, spec.num_speculative_steps
        assert self.N <= 15, "DFlash blocks hold at most 15 drafts"
        self.Q, dev, R = self.N + 1, runner.device, spec.max_num_reqs
        ranks, lengths, parent, prefix = candidate_paths()
        self.ranks, self.lengths, self.parent, self.prefix = ranks.to(dev), lengths.to(dev), parent.to(dev), prefix.to(dev)
        self.cols = torch.arange(DEPTH, device=dev)[None].expand_as(self.ranks); self.on = self.cols < self.lengths[:, None]
        # per request slot: each node's depth and parent node (-1: the root), its ancestor bias, and the last step's accepted path
        R += 1                                   # the last slot catches padding rows of captured batches
        self.depth = torch.ones(R, self.N, dtype=torch.long, device=dev)
        self.par = torch.full((R, self.N), -1, dtype=torch.long, device=dev)
        self.bias_slot = torch.zeros(R, self.Q, self.Q, device=dev)
        self.path = torch.zeros(R, DEPTH, dtype=torch.long, device=dev)   # query index of the accepted node at depth 1..
        self.acc = torch.zeros(R, dtype=torch.long, device=dev)
        # what the target's attention reads, in batch order (one extra row: CUDA graphs pad the batch)
        self.bias = torch.zeros(R + 8, self.Q, self.Q, device=dev); self.bias2d = self.bias.view(-1, self.Q)
        self.kv = None
        self.rows_out = torch.zeros((R + 8) * self.N, dtype=torch.long, device=dev); self.pos_out = torch.zeros_like(self.rows_out)
        self.root_out = torch.zeros(R + 8, dtype=torch.long, device=dev); self.drafts_out = torch.zeros_like(self.root_out)
        self.k_prepare, self.k_accept, self.k_rows, self.k_kv = _kernels()

    # ---- drafter: the tree ----
    def draft(self, hidden, idx_mapping, compute):
        n = hidden.shape[0] // self.N
        h = hidden.view(n, self.N, -1)[:, :DEPTH].reshape(n * DEPTH, -1)
        lp = compute(h, 0).float().log_softmax(-1).view(n, DEPTH, -1)
        v, t = lp.topk(TOP, -1)                                                       # [n, DEPTH, TOP]
        score = (v[:, self.cols, self.ranks] * self.on).sum(-1) - 1e-4 * self.lengths   # a prefix always outranks its extensions
        sel = score.topk(self.N, -1).indices                                           # [n, N] candidate paths
        dep = self.lengths[sel]
        order = (dep * 4096 + torch.arange(self.N, device=sel.device)).argsort(-1); sel = sel.gather(1, order); dep = dep.gather(1, order)
        last = self.ranks[sel].gather(2, (dep - 1)[..., None])[..., 0]
        tok = t.view(n, DEPTH * TOP).gather(1, (dep - 1) * TOP + last)
        where = torch.full((n, self.ranks.shape[0]), -1, dtype=torch.long, device=sel.device); where.scatter_(1, sel, torch.arange(self.N, device=sel.device).expand(n, -1))
        pp = self.parent[sel]; par = torch.where(pp >= 0, where.gather(1, pp.clamp(min=0)), -1)
        anc = self.prefix[sel[:, None, :], sel[:, :, None]]                            # [n, i, j]: node j is node i or one of its ancestors
        bias = torch.full((n, self.Q, self.Q), float("-inf"), device=sel.device); bias[:, :, 0] = 0
        bias[:, 1:, 1:] = torch.where(anc, 0.0, float("-inf"))
        slots = idx_mapping.view(n, self.N)[:, 0].long(); slots = torch.where((slots < 0) | (slots >= self.depth.shape[0] - 1), self.depth.shape[0] - 1, slots)
        self.depth[slots] = dep; self.par[slots] = par; self.bias_slot[slots] = bias
        return tok.reshape(-1)

    # ---- target: positions and attention bias ----
    def prepare(self, ib):
        n = ib.num_reqs; self.n = n; self.has = ib.num_draft_tokens > 0
        if not self.has:
            self.bias.zero_()
            return
        self.k_prepare[(self.bias.shape[0],)](ib.query_start_loc, ib.cu_num_logits, ib.idx_mapping, ib.positions, self.depth, self.bias_slot, self.bias,
                                              self.rows_out, self.pos_out, self.root_out, self.drafts_out, n, N=self.N, NP=16, Q=self.Q, QP=16)

    def depth_positions(self, ib):
        """after the KV slots are worked out from query order: a node's position (for RoPE) is its root's plus its depth"""
        if self.has:
            k = self.n * self.N
            ib.positions[self.rows_out[:k]] = self.pos_out[:k].to(ib.positions.dtype)

    # ---- acceptance ----
    def accept(self, target_logits, draft_sampled, cu_num_logits, idx_mapping):
        n = cu_num_logits.shape[0] - 1
        am = target_logits.argmax(-1)
        sampled = torch.full((n, self.N + 1), -1, dtype=torch.int64, device=am.device); num = torch.empty(n, dtype=torch.int32, device=am.device)
        self.k_accept[(n,)](am, draft_sampled, cu_num_logits, idx_mapping, self.par, self.depth, sampled, sampled.stride(0), num, self.path, self.acc,
                            draft_sampled.shape[0], N=self.N, D=DEPTH)
        return sampled, num

    # ---- compaction before the drafter runs ----
    def caches(self):
        if self.kv is None:
            from vllm.config.vllm import get_layers_from_vllm_config
            from vllm.model_executor.layers.attention.attention import Attention
            draft = self.spec.draft_attn_layer_names
            layers = get_layers_from_vllm_config(self.runner.vllm_config, Attention)
            self.kv = [l.kv_cache if isinstance(l.kv_cache, torch.Tensor) else l.kv_cache[0] for name, l in layers.items() if name not in draft]
            groups = self.runner.kv_cache_config.kv_cache_groups
            self.gid = next(i for i, g in enumerate(groups) if any(nm not in draft for nm in g.layer_names))
            assert all(c.stride(-1) == 1 and c.dtype == torch.bfloat16 and c.shape == self.kv[0].shape and c.stride() == self.kv[0].stride() for c in self.kv)
            self.ptrs = torch.tensor([c.data_ptr() for c in self.kv], dtype=torch.int64, device=self.kv[0].device)
            log.info("livedraft tree: %d target KV caches, shape %s, group %d", len(self.kv), tuple(self.kv[0].shape), self.gid)
        return self.kv

    def compact(self, ib, hidden_arrays):
        n = ib.num_reqs
        if ib.num_draft_tokens == 0:
            return
        for x in hidden_arrays:
            w = x[0].numel(); blk = min(1024, triton_next_pow2(w))
            self.k_rows[(n, (w + blk - 1) // blk)](x, x.stride(0), w, self.root_out, self.drafts_out, ib.idx_mapping, self.path, self.acc, D=DEPTH, BLOCK=blk)
        kv = self.caches(); slots = self.runner.block_tables.slot_mappings[self.gid]
        _, heads, bs, row = kv[0].shape     # Triton backend: [blocks, KV heads, block size, K and V]
        sb, sh, ss, _ = kv[0].stride()
        self.k_kv[(len(kv), n)](self.ptrs, slots, self.root_out, self.drafts_out, ib.idx_mapping, self.path, self.acc, sb, sh, ss, heads=heads, bs=bs, row=row, D=DEPTH)


def triton_next_pow2(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


def timed(name, spent, fn):
    """LIVEDRAFT_TREE_TIMING=1: host time of the tree's own steps, logged every 2000 verification steps"""
    import time

    @functools.wraps(fn)
    def run(*a, **k):
        t = time.perf_counter(); out = fn(*a, **k); x = spent[name]; x[0] += time.perf_counter() - t; x[1] += 1
        if name == "accept" and x[1] % 500 == 0:
            log.info("livedraft tree: host time per call %s", ", ".join(f"{n} {1e6 * v[0] / max(v[1], 1):.0f} us" for n, v in spent.items()))
        return out

    return run


def attach(runner) -> Tree:
    import vllm.v1.attention.backends.triton_attn as ta
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler as rs

    tree = Tree(runner); spec = runner.speculator
    if os.environ.get("LIVEDRAFT_TREE_TIMING") == "1":
        spent = {n: [0.0, 0] for n in ("prepare", "positions", "accept", "compact")}
        tree.prepare, tree.depth_positions, tree.accept, tree.compact = (timed(n, spent, f) for n, f in
                                                                         zip(spent, (tree.prepare, tree.depth_positions, tree.accept, tree.compact)))
    if spec.speculative_config.enable_adaptive_verification:
        raise RuntimeError("LIVEDRAFT_TREE does not work with adaptive verification")
    draft_names = spec.draft_attn_layer_names
    ua = patched_attention()

    def attention(*args, **kwargs):
        if STATE["target"]:
            kwargs["qq_bias"] = tree.bias2d
        return ua(*args, **kwargs)

    ta.unified_attention = attention
    forward = ta.TritonAttentionImpl.forward

    @functools.wraps(forward)
    def impl_forward(self, layer, *args, **kwargs):
        STATE["target"] = getattr(layer, "layer_name", "") not in draft_names
        try:
            return forward(self, layer, *args, **kwargs)
        finally:
            STATE["target"] = False

    ta.TritonAttentionImpl.forward = impl_forward

    compute = spec.compute_draft_logits

    def sample_draft(hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, draft_logits, spec_step_idx=0, num_steps=1):
        return tree.draft(hidden_states, idx_mapping, compute)

    spec.sample_draft = sample_draft
    original_reject = rs.rejection_sample

    @functools.wraps(original_reject)
    def reject(target_logits, draft_logits, draft_sampled, cu_num_logits, pos, idx_mapping, *args, **kwargs):
        return tree.accept(target_logits, draft_sampled, cu_num_logits, idx_mapping)

    rs.rejection_sample = reject
    prepare = runner.prepare_inputs

    @functools.wraps(prepare)
    def prepare_inputs(*args, **kwargs):
        ib = prepare(*args, **kwargs)
        tree.prepare(ib)
        return ib

    runner.prepare_inputs = prepare_inputs
    prepare_attn = runner.prepare_attn

    @functools.wraps(prepare_attn)
    def tree_prepare_attn(ib, *args, **kwargs):
        out = prepare_attn(ib, *args, **kwargs)
        tree.depth_positions(ib)
        return out

    runner.prepare_attn = tree_prepare_attn
    propose = spec.propose

    @functools.wraps(propose)
    def tree_propose(*args, **kwargs):
        if len(args) >= 5 and not kwargs.get("dummy_run"):
            ib = args[0]
            tree.compact(ib, [args[3], *(args[4] or []), ib.positions, ib.input_ids])
        return propose(*args, **kwargs)

    spec.propose = tree_propose
    log.info("livedraft tree: %d nodes per request from DFlash's top %d at %d positions (%d candidate paths)", tree.N, TOP, DEPTH, tree.ranks.shape[0])
    return tree
