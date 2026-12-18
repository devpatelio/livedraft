"""Recall: before each draft, look up where the same adapter was in a similar state in an earlier answer, and let a small learned pointer raise the
drafter's probability of the tokens that followed there. The drafter itself is not changed or trained.

Everything happens on the GPU. vLLM's engine runs ahead of the GPU and does not know how many drafted tokens were accepted, so nothing here may wait
for a value. While a request runs, the key of each of its positions (the target's last auxiliary state, projected to a few dimensions) and its tokens
are written to the request's slot; rejected positions are overwritten by the next step. When it finishes, they are appended to its adapter's store, a
ring of the latest `rows` positions. A row costs 2 x dims + 4 x (k + 1) bytes: 160 with 64 dimensions and 7 drafted tokens.

The file given to load() holds the key map (mean, basis) and the pointer's weights; both are fitted once, on other traffic."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

NF = 12  # features per recalled token


def features(lp1, t1, lpc, score, tok, depth: int | None = None):
    """What the pointer sees. lp1, t1 [n, k]: the drafter's best log-probability and token; lpc [n, m, k]: its log-probabilities of the recalled
    tokens tok [n, m, k] (-1: none); score [n, m]: cosine similarity (-1: none).
    depth: the draft length that the pointer was fitted with, if it is not k."""
    n, m, k = tok.shape
    wide = lambda x: x[:, None].expand(n, m, k)
    ok = tok >= 0
    agree = (tok == t1[:, None]) & ok
    before = F.pad(agree.long().cumprod(2), (1, 0))[..., :-1]
    conf = F.pad(lp1.cumsum(1), (1, 0))[:, :-1]
    floor = lpc.clamp(min=-12)
    own = F.pad(floor.cumsum(2), (1, 0))[..., :-1]
    pos = torch.arange(k, device=tok.device).expand(n, m, k)
    votes = (tok[:, :, None] == tok[:, None]).float().sum(2) / m
    s = score[..., None].expand(n, m, k)
    zero = torch.zeros_like(s)
    x = torch.stack([wide(lp1), floor / 4, s, zero, zero, s - score.max(1).values[:, None, None], pos / (depth or k), agree.float(), before.float(),
                     wide(conf) / 4, own / 8, votes], -1)
    return x * ok[..., None], ok


class Recall:
    def __init__(self, mean, basis, pointer: dict, *, k: int, slots: int, length: int, adapters: int, rows: int, m: int = 4, depth: int | None = None, device="cuda"):
        self.k, self.m, self.rows, self.length, self.depth = k, m, rows, length, depth or k
        self.mean, self.basis = mean.to(device).float(), basis.to(device).float()
        self.p = {name: w.to(device).float() for name, w in pointer.items()}
        d = self.basis.shape[1]
        new = lambda *shape, fill=0, dtype=torch.int32: torch.full(shape, fill, dtype=dtype, device=device)
        self.live_key, self.live_tok = new(slots, length, d, dtype=torch.bfloat16), new(slots, length, fill=-1)
        self.live_len = new(slots, dtype=torch.long)
        self.key = new(adapters, rows + 1, d, dtype=torch.bfloat16)  # the extra row takes writes that must not count
        self.tok = new(adapters, rows + 1, k + 1, fill=-1)
        self.head = new(adapters, dtype=torch.long)
        self.hit_tok, self.hit_score = new(slots, m, k, fill=-1), new(slots, m, fill=-1, dtype=torch.float32)
        self.ids: dict[str | None, int] = {}
        self.device = device

    @classmethod
    def load(cls, path, **kw) -> "Recall":
        f = torch.load(path, map_location="cpu", weights_only=True)
        return cls(f["mean"], f["basis"], f["pointer"], m=f.get("m", 4), depth=f.get("k"), **kw)

    def bytes(self) -> int:
        return sum(x.numel() * x.element_size() for x in (self.live_key, self.live_tok, self.key, self.tok))

    def adapter(self, name) -> int:
        """The store of an adapter; when all are taken, it shares the last one (recall needs the same state, so strangers do little harm)."""
        return self.ids.setdefault(name, min(len(self.ids), len(self.head) - 1))

    def encode(self, states):
        return F.normalize((states.float() - self.mean) @ self.basis, dim=-1).bfloat16()

    @torch.no_grad()
    def step(self, stores, slots, starts, tokens, positions, states, rejected, sampled) -> None:
        """Record one target step and look up the next draft. Per request: stores (its adapter's, on the GPU), slots, starts [n + 1] into the step's
        rows, rejected, sampled (the token the target just produced). Per row: tokens, positions, states."""
        n, total = len(slots), len(tokens)
        row = torch.arange(total, device=self.device)
        who = torch.searchsorted(starts[1:].contiguous(), row, right=True).clamp(max=n - 1)
        key = self.encode(states)
        self.live_key[slots[who], positions] = key
        self.live_tok[slots[who], positions] = tokens.int()
        last = starts[1:] - 1 - rejected
        end = positions[last] + 1
        self.live_tok[slots, end.clamp(max=self.length - 1)] = sampled.int()
        self.live_len[slots] = end + 1
        self.hit_tok.fill_(-1)
        self.hit_score.fill_(-1)
        match = self.tok[stores, :-1, 0] == sampled.int()[:, None]
        score = torch.bmm(self.key[stores, :-1], key[last][:, :, None])[..., 0].float().masked_fill(~match, -1.0)
        best, at = score.topk(self.m, 1)
        self.hit_score[:n] = best
        self.hit_tok[:n] = torch.where((best > -1)[..., None], self.tok[stores[:, None], at, 1:], -1)

    @torch.no_grad()
    def finish(self, slot: int, store: int, prompt_len: int) -> None:
        """Append a finished answer, from the last but one prompt token on: the keys that a draft in it would have used."""
        pos = torch.arange(max(prompt_len - 2, 0), self.length, device=self.device)
        end = self.live_len[slot]
        text = torch.where(torch.arange(self.length + self.k + 1, device=self.device) < end, F.pad(self.live_tok[slot], (0, self.k + 1), value=-1), -1)
        keep = pos < end - 1
        # the latest rows only, if one answer is longer than the store
        keep &= pos >= end - 1 - self.rows
        at = torch.where(keep, (self.head[store] + keep.cumsum(0) - 1) % self.rows, self.rows)
        self.key[store, at] = self.live_key[slot, pos]
        self.tok[store, at] = text[pos[:, None] + 1 + torch.arange(self.k + 1, device=self.device)]
        self.head[store] += keep.sum()
        self.live_len[slot] = 0

    def raise_logits(self, logits):
        """The drafter's logits [n * k, vocabulary] with the pointer's bonus. Reads buffers at fixed addresses, so it can be part of a CUDA graph."""
        n, m, k = len(logits) // self.k, self.m, self.k
        tok, score = self.hit_tok[:n].long(), self.hit_score[:n]
        x = logits.float()
        norm = x.logsumexp(-1)
        top, t1 = x.max(-1)
        mine = tok.transpose(1, 2).reshape(n * k, m)  # [n * k, m]
        lpc = (x.gather(1, mine.clamp(min=0)) - norm[:, None]).view(n, k, m).transpose(1, 2)
        f, ok = features((top - norm).view(n, k), t1.view(n, k), lpc, score, tok, self.depth)
        h = (f - self.p["mu"]) / self.p["sd"]
        for i in (0, 2, 4):
            h = F.linear(h, self.p[f"f.{i}.weight"], self.p[f"f.{i}.bias"])
            h = F.silu(h) if i < 4 else h
        bonus = F.softplus(h[..., 0]) * 4 * ok
        same = (tok[:, :, None] == tok[:, None]) & ok[:, None]
        total = (bonus[:, None] * same).sum(2).clamp(max=20.0)
        earlier = torch.ones(m, m, device=tok.device, dtype=torch.bool).tril(-1)[None, :, :, None]
        first = ~(same & earlier).any(2) & ok
        add = (total * first).transpose(1, 2).reshape(n * k, m)
        return x.scatter_add(1, mine.clamp(min=0), add)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_stats(X, stride, V, TOP, ARG, LSE, BLOCK: tl.constexpr):
        """One pass over a row of logits: its maximum, the first index of it, and its log-sum-exp (float32)."""
        row = tl.program_id(0)
        m = tl.full((), -1e30, tl.float32)
        s = tl.full((), 0.0, tl.float32)
        arg = tl.full((), 0, tl.int64)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(X + row.to(tl.int64) * stride + offs, mask=offs < V, other=-float("inf")).to(tl.float32)
            bm = tl.max(x, 0)
            ba = tl.argmax(x, 0)
            new = tl.maximum(m, bm)
            s = s * tl.exp(m - new) + tl.sum(tl.exp(x - new), 0)
            arg = tl.where(bm > m, start + ba.to(tl.int64), arg)
            m = new
        tl.store(TOP + row, m)
        tl.store(ARG + row, arg)
        tl.store(LSE + row, m + tl.log(s))
except ImportError:  # pragma: no cover
    _row_stats = None


def row_stats(logits):
    """(max, argmax, logsumexp) of each row in one read of the logits; what vLLM's argmax alone costs."""
    n, V = logits.shape
    top = torch.empty(n, dtype=torch.float32, device=logits.device)
    lse = torch.empty_like(top)
    arg = torch.empty(n, dtype=torch.int64, device=logits.device)
    if _row_stats is None or not logits.is_cuda:
        x = logits.float()
        top, arg = x.max(-1)
        return top, arg, x.logsumexp(-1)
    _row_stats[(n,)](logits, logits.stride(0), V, top, arg, lse, BLOCK=4096, num_warps=8)
    return top, arg, lse


class FastRecall(Recall):
    """Recall at O(1) cost per step. The store of an adapter is a hash table on the token a stored row continues with: `buckets` buckets of `ways`
    rows each, every bucket keeping its latest rows, so a lookup reads `ways` rows instead of scanning the store. The pointer then needs only the
    drafter's logits of its own best token and of the recalled ones, and the log-normaliser, which one pass over the logits gives together with the
    argmax that vLLM would compute anyway; the logits are never cast, copied or written."""

    def __init__(self, mean, basis, pointer: dict, *, k: int, slots: int, length: int, adapters: int, ways: int = 32, buckets: int = 4093,
                 m: int = 4, depth: int | None = None, device="cuda"):
        self.k, self.m, self.length, self.depth, self.ways, self.buckets = k, m, length, depth or k, ways, buckets
        self.rows = ways * buckets
        self.mean, self.basis = mean.to(device).float(), basis.to(device).float()
        self.basis16, self.shift = self.basis.bfloat16(), (self.mean @ self.basis)  # keys in one bf16 product: (x - mean) B = x B - mean B
        self.p = {name: w.to(device).float() for name, w in pointer.items()}
        d = self.basis.shape[1]
        new = lambda *shape, fill=0, dtype=torch.int32: torch.full(shape, fill, dtype=dtype, device=device)
        self.live_key, self.live_tok = new(slots, length, d, dtype=torch.bfloat16), new(slots, length, fill=-1)
        self.live_len = new(slots, dtype=torch.long)
        self.key = new(adapters, self.rows + 1, d, dtype=torch.bfloat16)  # the extra row takes writes that must not count
        self.tok = new(adapters, self.rows + 1, k + 1, fill=-1)
        self.head = new(adapters, buckets + 1, dtype=torch.long)  # next way to write in each bucket
        self.stored = new(adapters, dtype=torch.long)
        self.hit_tok, self.hit_score = new(slots, m, k, fill=-1), new(slots, m, fill=-1, dtype=torch.float32)
        self.ways_ix = torch.arange(ways, device=device)
        self.slot_store = new(slots, dtype=torch.long)  # each slot's store, written once when its request arrives
        self.ar = torch.arange(max(slots, adapters), device=device)  # 0-d views of these index without a copy from the host
        self.ids: dict[str | None, int] = {}
        self.device = device

    @classmethod
    def load(cls, path, **kw) -> "FastRecall":
        f = torch.load(path, map_location="cpu", weights_only=True)
        return cls(f["mean"], f["basis"], f["pointer"], m=f.get("m", 4), depth=f.get("k"), **kw)

    @torch.no_grad()
    def step(self, stores, slots, starts, tokens, positions, states, rejected, sampled) -> None:
        if stores is None:
            stores = self.slot_store[slots]
        self._lookup(stores, slots, starts, tokens, positions, states, rejected, sampled, self.live_key, self.live_tok, self.live_len, self.key, self.tok,
                     self.hit_tok, self.hit_score, self.shift, self.basis16)

    def _lookup_eager(self, stores, slots, starts, tokens, positions, states, rejected, sampled, live_key, live_tok, live_len, skey, stok, hit_tok, hit_score, shift, basis16):
        n, total = len(slots), len(tokens)
        row = torch.arange(total, device=tokens.device)
        who = torch.searchsorted(starts[1:].contiguous(), row, right=True).clamp(max=n - 1)
        last = starts[1:] - 1 - rejected
        keys = F.normalize((states.bfloat16() @ basis16).float() - shift, dim=-1).bfloat16()
        key = keys[last]
        live_key[slots[who], positions] = keys
        live_tok[slots[who], positions] = tokens.int()
        end = positions[last] + 1
        live_tok[slots, end.clamp(max=self.length - 1)] = sampled.int()
        live_len[slots] = end + 1
        s = sampled.int()
        at = (s.long() % self.buckets)[:, None] * self.ways + torch.arange(self.ways, device=tokens.device)  # [n, ways]
        st = stores[:, None]
        score = (skey[st, at].float() * key[:, None].float()).sum(-1).masked_fill(stok[st, at, 0] != s[:, None], -1.0)
        best, i = score.topk(self.m, 1)
        hit_score[:n] = best
        hit_tok[:n] = torch.where((best > -1)[..., None], stok[st, at.gather(1, i), 1:], -1)

    _lookup = _lookup_eager

    @torch.no_grad()
    def finish(self, slot: int, store: int, prompt_len: int, upto: int | None = None) -> None:
        """upto: an upper bound of the request's length that the host knows, so that only those positions are processed."""
        stop = self.length if upto is None else max(min(self.length, upto), prompt_len)
        self._finish(torch.arange(max(prompt_len - 2, 0), stop, device=self.device), slot, store, self.live_tok, self.live_key, self.live_len, self.key, self.tok, self.head, self.stored)

    def _finish_eager(self, pos, slot, store, live_tok, live_key, live_len, skey, stok, shead, stored) -> None:
        end = live_len[slot]
        text = torch.where(torch.arange(self.length + self.k + 1, device=pos.device) < end, F.pad(live_tok[slot], (0, self.k + 1), value=-1), -1)
        tok = text[pos[:, None] + 1 + torch.arange(self.k + 1, device=pos.device)]
        keep = (pos < end - 1) & (tok[:, 0] >= 0)
        b = torch.where(keep, tok[:, 0].long() % self.buckets, self.buckets)  # dropped rows go to a bucket of their own
        order = torch.sort(b * self.length + pos).indices  # by bucket, then position
        sb = b[order]
        rank = torch.arange(len(sb), device=pos.device) - torch.searchsorted(sb, sb)
        count = torch.zeros(self.buckets + 1, dtype=torch.long, device=pos.device).index_add_(0, sb, torch.ones_like(sb))  # bincount would wait for the GPU
        head = shead[store]
        live = (sb < self.buckets) & (rank >= count[sb] - self.ways)  # the latest `ways` rows of each bucket
        at = torch.where(live, sb * self.ways + (head[sb] + rank) % self.ways, self.rows)
        skey[store, at] = live_key[slot, pos[order]]
        stok[store, at] = tok[order]
        shead[store] = (head + count) % self.ways
        stored[store] += keep.sum()
        live_len[slot : slot + 1].zero_()  # live_len[slot] = 0 would copy from the host and wait for the GPU

    _finish = _finish_eager

    def select(self, logits):
        """Draft tokens [n * k] from the drafter's logits [n * k, vocabulary]: the drafter's argmax, or a recalled token where the pointer says so.
        Equals argmax(raise_logits(logits)). Reads buffers at fixed addresses, so it can be part of a CUDA graph."""
        n, m = len(logits) // self.k, self.m
        top, t1, norm = row_stats(logits)
        mine = self.hit_tok[:n].long().transpose(1, 2).reshape(n * self.k, m)
        picked = logits.gather(1, mine.clamp(min=0))
        return self._choose(picked, top, t1, norm, self.hit_tok[:n], self.hit_score[:n], self.p)

    def _choose_eager(self, picked, top, t1, norm, hit_tok, hit_score, p):
        n, m, k = len(hit_tok), self.m, self.k
        tok, score = hit_tok.long(), hit_score
        lpc = (picked.float() - norm[:, None]).view(n, k, m).transpose(1, 2)
        lp1 = (top - norm).view(n, k)
        f, ok = features(lp1, t1.view(n, k), lpc, score, tok, self.depth)
        h = (f - p["mu"]) / p["sd"]
        for i in (0, 2, 4):
            h = F.linear(h, p[f"f.{i}.weight"], p[f"f.{i}.bias"])
            h = F.silu(h) if i < 4 else h
        bonus = F.softplus(h[..., 0]) * 4 * ok
        same = (tok[:, :, None] == tok[:, None]) & ok[:, None]
        total = (bonus[:, None] * same).sum(2).clamp(max=20.0)
        v, i = (lpc + total).masked_fill(~ok, -1e9).max(1)  # [n, k]
        pick = torch.where(v > lp1, tok.gather(1, i[:, None])[:, 0], t1.view(n, k))
        return pick.reshape(n * k)

    def compile(self) -> None:
        """Fuse the many small operations of a step into a few kernels (the CUDA graph alone leaves ~300 us of tiny kernels)."""
        self._choose = torch.compile(self._choose_eager, dynamic=True, fullgraph=True)
        self._lookup = torch.compile(self._lookup_eager, dynamic=True, fullgraph=True)

    _choose = _choose_eager


def attach(runner, path: str, rows: int, adapters: int, ways: int = 0) -> Recall:
    """Hook recall into vLLM's runner. Must run before CUDA graphs are captured. An error turns recall off; the server goes on without it."""
    import functools
    import logging

    log = logging.getLogger("vllm.livedraft")
    spec = runner.speculator
    common = dict(k=spec.num_speculative_steps, slots=spec.max_num_reqs, length=spec.max_model_len, adapters=adapters, device=runner.device)
    if ways:
        r = FastRecall.load(path, ways=ways, buckets=max(1, rows // ways), **common)
        if os.environ.get("LIVEDRAFT_RECALL_COMPILE", "1") == "1":
            r.compile()
    else:
        r = Recall.load(path, rows=rows, **common)
        spec.use_local_argmax_reduction = False  # it never builds the logits
    state = {"on": True}
    info: dict[str, tuple[int, int]] = {}  # request: (store, prompt length)
    timing = os.environ.get("LIVEDRAFT_RECALL_TIMING") == "1"
    spent = {"look_up": [0.0, 0], "step": [0.0, 0], "finish": [0.0, 0], "propose": [0.0, 0]}

    def timed(name, call):
        if not timing:
            return call()
        import time
        t = time.perf_counter()
        out = call()
        spent[name][0] += time.perf_counter() - t
        spent[name][1] += 1
        if name == "propose" and spent[name][1] % 2000 == 0:
            log.info("recall host time per call: " + ", ".join(f"{k} {1e6 * v / max(c, 1):.0f} us x {c}" for k, (v, c) in spent.items()))
        return out

    def guarded(call):
        if not state["on"]:
            return
        try:
            call()
        except Exception:
            log.exception("recall failed and is now off; the server goes on without it")
            state["on"] = False
            r.hit_tok.fill_(-1)

    compute, propose, add_requests, remove_request = spec.compute_draft_logits, spec.propose, runner.add_requests, runner._remove_request
    if ways:
        sample_draft = spec.sample_draft

        @functools.wraps(sample_draft)
        def sample(hidden_states, *args, **kw):
            draft_logits = args[5] if len(args) > 5 else kw.get("draft_logits")
            if draft_logits is not None:  # sampled drafts: recall does not apply
                return sample_draft(hidden_states, *args, **kw)
            return r.select(compute(hidden_states, kw.get("spec_step_idx", 0)))

        spec.sample_draft = sample
    else:
        spec.compute_draft_logits = functools.wraps(compute)(lambda *a, **kw: r.raise_logits(compute(*a, **kw)))

    def add(scheduler_output):
        add_requests(scheduler_output)
        for q in scheduler_output.scheduled_new_reqs:
            if not q.mm_features and q.prompt_embeds is None:
                info[q.req_id] = (r.adapter(q.lora_request and q.lora_request.lora_name), q.prompt_len)
                if ways:
                    slot = runner.req_states.req_id_to_index.get(q.req_id)
                    if slot is not None:
                        r.slot_store[slot : slot + 1].fill_(info[q.req_id][0])

    def remove(req_id):
        slot, known = runner.req_states.req_id_to_index.get(req_id), info.pop(req_id, None)
        if slot is not None and known is not None:
            if ways:  # the host's count of the request's tokens, with room for a step it has not been told about
                upto = int(runner.req_states.num_computed_tokens_np[slot]) + 4 * (spec.num_speculative_steps + 1)
                guarded(lambda: timed("finish", lambda: r.finish(slot, *known, upto=upto)))
            else:
                guarded(lambda: r.finish(slot, *known))
        return remove_request(req_id)

    def look_up(batch, aux, rejected, sampled):
        n, total = batch.num_reqs, batch.num_tokens
        stores = None if ways else torch.tensor([info[q][0] for q in batch.req_ids], dtype=torch.long, pin_memory=True).to(r.device, non_blocking=True)
        slots = batch.idx_mapping[:n].long()
        timed("step", lambda: r.step(stores, slots, batch.query_start_loc[: n + 1].long(), batch.input_ids[:total], batch.positions[:total].long(), aux[-1][:total], rejected[:n].long(), sampled[slots].reshape(n)))

    @functools.wraps(propose)
    def recalling(*args, **kw):
        if len(args) >= 8 and args[4] and not kw.get("dummy_run"):
            guarded(lambda: timed("look_up", lambda: look_up(args[0], args[4], args[6], args[7])))
        return timed("propose", lambda: propose(*args, **kw))

    runner.add_requests, runner._remove_request, spec.propose = add, remove, recalling
    log.info("livedraft: recall on (%s), %d adapters x %d rows, %.2f GiB", f"fast, {ways} ways" if ways else "scan", adapters, r.rows, r.bytes() / 2**30)
    return r
