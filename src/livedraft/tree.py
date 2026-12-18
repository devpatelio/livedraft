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


def _kv_move_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def kv_move(ptrs, src, dst, sb, sh, ss, heads: tl.constexpr, bs: tl.constexpr, row: tl.constexpr, depth: tl.constexpr):
        """one program per (layer, request): its accepted path's K and V entries, depth 1 first (a move at depth d reads a slot at depth >= d,
        so going up in depth never reads a slot an earlier move wrote); caches [blocks, heads, bs, row] with strides sb, sh, ss, 1"""
        layer, r = tl.program_id(0), tl.program_id(1)
        base = tl.load(ptrs + layer).to(tl.pointer_type(tl.bfloat16))
        offs = tl.arange(0, row)
        for d in range(depth):
            s, t = tl.load(src + r * depth + d), tl.load(dst + r * depth + d)
            if s != t:
                for h in range(heads):
                    a = (s // bs) * sb + h * sh + (s % bs) * ss
                    b = (t // bs) * sb + h * sh + (t % bs) * ss
                    tl.store(base + b + offs, tl.load(base + a + offs))

    return kv_move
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
        n = ib.num_reqs
        self.bias.zero_()
        if ib.num_draft_tokens == 0:
            return
        qsl, idx = ib.query_start_loc[: n + 1].long(), ib.idx_mapping[:n].long()
        drafts = (ib.cu_num_logits[1 : n + 1] - ib.cu_num_logits[:n]).long() - 1        # trees may come cut short: their first nodes
        ar = torch.arange(self.N, device=qsl.device)[None]; ok = ar < drafts[:, None]
        root = qsl[1:] - drafts - 1                                                     # the root is the request's last query row before its drafts
        # fixed shapes, no host sync: entries past a request's drafts rewrite its root's position with itself
        rp = ib.positions[root]
        self.step_rows = torch.where(ok, root[:, None] + 1 + ar, root[:, None]).reshape(-1)
        self.step_pos = torch.where(ok, rp[:, None] + self.depth[idx], rp[:, None]).reshape(-1)
        has = (drafts > 0)[:, None, None]
        keep = torch.arange(self.Q, device=qsl.device) <= drafts[:, None]               # [n, Q]: nodes this step verifies
        b = self.bias_slot[idx].masked_fill(~(keep[:, :, None] & keep[:, None, :]), 0.0)
        # a request's tree rows sit at its last Q query rows; a request with no drafts gets no bias. The kernel indexes rows by query
        # position within the request, so a tree's rows must start at query position 0: true for decode steps (query = root + drafts).
        self.bias[:n] = torch.where(has & ((qsl[1:] - qsl[:-1]) == drafts + 1)[:, None, None], b, 0.0)
        self.step_drafts, self.step_root = drafts, root

    def depth_positions(self, ib):
        """after the KV slots are worked out from query order: a node's position (for RoPE) is its root's plus its depth"""
        if ib.num_draft_tokens:
            ib.positions[self.step_rows] = self.step_pos.to(ib.positions.dtype)

    # ---- acceptance ----
    def accept(self, target_logits, draft_sampled, cu_num_logits, idx_mapping):
        n = cu_num_logits.shape[0] - 1; cu = cu_num_logits.long(); dev = target_logits.device
        am = target_logits.argmax(-1)
        drafts = cu[1:] - cu[:-1] - 1
        ar = torch.arange(self.N, device=dev)[None]; ok = ar < drafts[:, None]
        idx = idx_mapping.long()
        par, dep = self.par[idx], self.depth[idx]
        tok = draft_sampled.long()[(cu[:-1, None] + 1 + ar).clamp(max=draft_sampled.shape[0] - 1)]
        prow = cu[:-1, None] + 1 + par                                                   # parent's logits row (root: row 0)
        match = ok & (tok == am[prow.clamp(max=am.shape[0] - 1)])
        acc = match.clone()
        for _ in range(DEPTH):
            acc = match & ((par < 0) | acc.gather(1, par.clamp(min=0)))
        d = torch.where(acc, dep, 0); a, best = d.max(1)
        anc = self.bias_slot[idx][:, 1:, 1:].gather(1, best[:, None, None].expand(-1, 1, self.N))[:, 0] == 0      # ancestors of the best node
        anc &= (a > 0)[:, None]
        # the accepted node at each depth: one ancestor per depth
        dd = torch.arange(1, DEPTH + 1, device=dev)[None, :, None]
        at = (anc[:, None, :] & (dep[:, None, :] == dd)).float().argmax(-1)              # [n, DEPTH] node index
        sampled = torch.full((n, self.N + 1), -1, dtype=torch.int64, device=dev)
        path_tok = tok.gather(1, at)
        sampled[:, :DEPTH] = torch.where(torch.arange(DEPTH, device=dev)[None] < a[:, None], path_tok, -1)
        bonus_row = torch.where(a > 0, cu[:-1] + 1 + best, cu[:-1])
        sampled.scatter_(1, a[:, None], am[bonus_row][:, None])
        self.path[idx] = at + 1; self.acc[idx] = a
        return sampled, (a + 1).to(torch.int32)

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
            self.ptrs = torch.tensor([c.data_ptr() for c in self.kv], dtype=torch.int64, device=self.kv[0].device); self.move = _kv_move_kernel()
            log.info("livedraft tree: %d target KV caches, shape %s, group %d", len(self.kv), tuple(self.kv[0].shape), self.gid)
        return self.kv

    def compact(self, ib, hidden_arrays):
        n = ib.num_reqs
        if ib.num_draft_tokens == 0:
            return
        idx = ib.idx_mapping[:n].long(); a = self.acc[idx]; drafts = self.step_drafts
        a = torch.where(drafts > 0, a, 0)
        d = torch.arange(1, DEPTH + 1, device=a.device)[None]; ok = d <= a[:, None]
        root = self.step_root[:, None]
        # fixed shapes, no host sync: entries past the accepted depth copy the root onto itself
        src = torch.where(ok, root + self.path[idx], root).reshape(-1); dst = torch.where(ok, root + d, root).reshape(-1)
        for x in hidden_arrays:
            x[dst] = x[src]
        kv = self.caches(); slots = self.runner.block_tables.slot_mappings[self.gid]
        s, t = slots[src].long(), slots[dst].long()
        _, heads, bs, row = kv[0].shape     # Triton backend: [blocks, KV heads, block size, K and V]
        sb, sh, ss, _ = kv[0].stride()
        self.move[(len(kv), s.shape[0] // DEPTH)](self.ptrs, s, t, sb, sh, ss, heads=heads, bs=bs, row=row, depth=DEPTH)


def timed(name, spent, fn):
    """LIVEDRAFT_TREE_TIMING=1: host time of the tree's own steps, logged every 2000 verification steps"""
    import time

    @functools.wraps(fn)
    def run(*a, **k):
        t = time.perf_counter(); out = fn(*a, **k); x = spent[name]; x[0] += time.perf_counter() - t; x[1] += 1
        if name == "accept" and x[1] % 2000 == 0:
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
