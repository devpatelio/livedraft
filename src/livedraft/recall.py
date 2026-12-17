"""Recall: before each draft, look up where the same adapter was in a similar state in an earlier answer, and let a small learned pointer raise the
drafter's probability of the tokens that followed there. The drafter itself is not changed or trained.

Everything happens on the GPU. vLLM's engine runs ahead of the GPU and does not know how many drafted tokens were accepted, so nothing here may wait
for a value. While a request runs, the key of each of its positions (the target's last auxiliary state, projected to a few dimensions) and its tokens
are written to the request's slot; rejected positions are overwritten by the next step. When it finishes, they are appended to its adapter's store, a
ring of the latest `rows` positions. A row costs 2 x dims + 4 x (k + 1) bytes: 160 with 64 dimensions and 7 drafted tokens.

The file given to load() holds the key map (mean, basis) and the pointer's weights; both are fitted once, on other traffic."""

from __future__ import annotations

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


def attach(runner, path: str, rows: int, adapters: int) -> Recall:
    """Hook recall into vLLM's runner. Must run before CUDA graphs are captured. An error turns recall off; the server goes on without it."""
    import functools
    import logging

    log = logging.getLogger("vllm.livedraft")
    spec = runner.speculator
    r = Recall.load(path, k=spec.num_speculative_steps, slots=spec.max_num_reqs, length=spec.max_model_len, adapters=adapters, rows=rows, device=runner.device)
    spec.use_local_argmax_reduction = False  # it never builds the logits
    state = {"on": True}
    info: dict[str, tuple[int, int]] = {}  # request: (store, prompt length)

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
    spec.compute_draft_logits = functools.wraps(compute)(lambda *a, **kw: r.raise_logits(compute(*a, **kw)))

    def add(scheduler_output):
        add_requests(scheduler_output)
        for q in scheduler_output.scheduled_new_reqs:
            if not q.mm_features and q.prompt_embeds is None:
                info[q.req_id] = (r.adapter(q.lora_request and q.lora_request.lora_name), q.prompt_len)

    def remove(req_id):
        slot, known = runner.req_states.req_id_to_index.get(req_id), info.pop(req_id, None)
        if slot is not None and known is not None:
            guarded(lambda: r.finish(slot, *known))
        return remove_request(req_id)

    def look_up(batch, aux, rejected, sampled):
        n, total = batch.num_reqs, batch.num_tokens
        stores = torch.tensor([info[q][0] for q in batch.req_ids], dtype=torch.long, pin_memory=True).to(r.device, non_blocking=True)
        slots = batch.idx_mapping[:n].long()
        r.step(stores, slots, batch.query_start_loc[: n + 1].long(), batch.input_ids[:total], batch.positions[:total].long(), aux[-1][:total], rejected[:n].long(), sampled[slots].reshape(n))

    @functools.wraps(propose)
    def recalling(*args, **kw):
        if len(args) >= 8 and args[4] and not kw.get("dummy_run"):
            guarded(lambda: look_up(args[0], args[4], args[6], args[7]))
        return propose(*args, **kw)

    runner.add_requests, runner._remove_request, spec.propose = add, remove, recalling
    log.info("livedraft: recall on, %d adapters x %d rows, %.1f GiB", adapters, rows, r.bytes() / 2**30)
    return r
