"""Trainer side: reads what the servers capture, trains the drafter on it, publishes the result."""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cuda import as_bfloat16, pin
from .drafters.common import Example, collate
from .requests import Assembler, Piece, Pool, Replay
from .ring import FINISH, ROWS, START, Ring
from .server import ready_servers
from .vocab import Vocabulary, predictor
from .weights import WeightSlots

log = logging.getLogger("livedraft")

_YIELD = os.environ.get("LIVEDRAFT_YIELD_URL")
_YIELD_RUNNING = int(os.environ.get("LIVEDRAFT_YIELD_RUNNING", "0"))
_yield_cache = [0.0, False]


def _server_busy() -> bool:
    """Optional co-located serving yield hook: pause microbatches while vLLM has queued/peak requests."""
    if not _YIELD:
        return False
    now = time.monotonic()
    if now - _yield_cache[0] < 0.05:
        return _yield_cache[1]
    try:
        text = urllib.request.urlopen(_YIELD + "/metrics", timeout=1).read().decode()
    except Exception:
        return False
    num = lambda name: sum(float(n) for n in re.findall(r"^vllm:" + name + r"(?:\{.*\})? (\S+)$", text, re.M))
    busy = num("num_requests_waiting") > 0 or (_YIELD_RUNNING > 0 and num("num_requests_running") > _YIELD_RUNNING)
    _yield_cache[0], _yield_cache[1] = time.monotonic(), busy
    return busy


@dataclass
class Options:
    fresh: int = 16  # pieces of new traffic per training step
    replay: int = 16  # pieces of older traffic per training step, equally from every adapter seen
    every: int = 16  # take a step for every so many new pieces
    publish: int = 8  # publish new weights every so many steps
    piece: int = 128  # output tokens per piece
    lr: float = 3e-5
    words: int = 8192  # EAGLE-3: words to swap into its vocabulary per update, at most; 0 leaves it as it is
    memory_gb: float = 32.0  # CPU memory for captured traffic
    max_rows: int = 20000  # context tokens per backward pass; lower it if the trainer runs out of GPU memory
    seed: int = 0
    protospec: bool = False  # enable ProtoSpec (SubspaceProtoRouter + SharedPlusRoutedLoRA + DFlashMaskAnchor)


class Trainer:
    def __init__(self, root, model, slots: WeightSlots, opts: Options, device: str = "cuda"):
        self.root, self.model, self.slots, self.opts, self.device = Path(root), model, slots, opts, device
        self.params = model.trainable()
        if hasattr(model, "load_base_weights"):
            model.load_base_weights(slots.read())
        else:
            for name, w in slots.read().items():
                self.params[name].data.copy_(w)
        self.vocab = self._predict = None
        if slots.words is not None:
            model.set_vocab_map(slots.read_words())
            if opts.words and model.target_head is not None:
                self.vocab = Vocabulary(model.words.tolist(), len(model.target_to_draft))
        self.width = model.fc.in_features
        self.lookahead = model.lookahead
        self.replay, self.rng, self.np_rng = Replay(opts.seed), random.Random(opts.seed), np.random.default_rng(opts.seed)
        self.readers: dict[Path, tuple[Ring, Assembler]] = {}
        self.inbox: deque[Piece] = deque()
        self.waiting: list[Piece] = []
        self.steps = self.pieces = self.lost = 0
        opt_params = model.param_groups(opts.lr) if hasattr(model, "param_groups") else self.params.values()
        self.opt = torch.optim.AdamW(opt_params, lr=opts.lr, betas=(0.9, 0.95), weight_decay=0, fused=device != "cpu")
        block = 256
        blocks = max(4, int(opts.memory_gb * 2**30) // (block * self.width * 2))
        array = np.zeros((blocks * block, self.width), dtype=np.uint16)
        pin(array)
        self.pool, self._features = Pool(blocks, self.width, block, array), as_bfloat16(array)
        self._next_scan = 0.0
        for s in slots.slots:
            pin(s)

    # reading ------------------------------------------------------------------------------------------------------
    def read(self) -> bool:
        """Take in everything the servers have captured since last time. True if there was anything."""
        self._find_servers()
        busy = False
        for path, (ring, asm) in self.readers.items():
            records = ring.poll()
            if records is None:
                self.lost += 1
                log.warning("%s produced traffic faster than it could be read; dropped its requests in progress", path.name)
                asm.reset()
                continue
            for kind, uid, b, c in records:
                busy = True
                if kind == START:
                    asm.start(uid, b, c)
                elif kind == FINISH:
                    asm.finish(uid)
                elif kind == ROWS:
                    at = ring.slot(b)
                    toks = np.array(ring.toks[at : at + c])
                    if ring.intact(b):
                        asm.rows(uid, int(toks[0, 1]), toks[:, 0], ring.feats[at : at + c])
                    if not ring.intact(b):  # overwritten before or while we copied it
                        self.lost += 1
                        asm.drop(uid)
            self.inbox.extend(asm.take())
        return busy

    def _find_servers(self) -> None:
        now = time.monotonic()
        if now < self._next_scan:
            return
        self._next_scan = now + 1
        alive = set(ready_servers(self.root))
        for path in alive - self.readers.keys():
            ring = Ring.open(path)
            if ring.width != self.width:
                raise ValueError(f"{path.name} serves a drafter of another shape")
            ring.seen = 0
            self.readers[path] = (ring, Assembler(self.pool, self.opts.piece, self.lookahead))
            log.info("reading from server %s", path.name)
        for path in self.readers.keys() - alive:
            self.readers.pop(path)[1].reset()
            log.info("server %s is gone", path.name)

    # training -----------------------------------------------------------------------------------------------------
    def step(self) -> float | None:
        """One training step if enough new traffic has come in. Returns the loss per token."""
        while self.inbox:
            p = self.inbox.popleft()
            self.pieces += 1
            self.replay.add([p])
            self.waiting.append(p)
            if self.vocab is not None:
                self.vocab.see(p.req.tokens(p.req.prompt + p.end)[p.req.prompt + p.start :])
        if len(self.waiting) < self.opts.every:
            return None
        fresh = self.rng.sample(self.waiting, min(self.opts.fresh, len(self.waiting)))
        self.waiting = []
        loss = self.train(fresh + self.replay.sample(self.opts.replay))
        if loss is not None and self.steps % self.opts.publish == 0:
            pub = self.model.publish_state() if hasattr(self.model, "publish_state") else self.params
            self.slots.publish(pub, None if self.vocab is None else self.vocab.words)
            self._swap_words()  # after publishing, so that new rows are trained before anyone drafts with them
        elif loss is None:
            self._swap_words()  # there may be nothing to learn because the drafter has none of these words
        return loss

    def _swap_words(self) -> None:
        pairs = self.vocab.update(self.opts.words) if self.vocab is not None else []
        if pairs:
            if self._predict is None:
                self._predict = predictor(self.model.target_head, self.model.lm_head.weight, self.model.words)
            self.model.swap(pairs, self._predict(torch.tensor([w for _, w in pairs])), self.opt)
            log.info("%d words joined the drafter's vocabulary", len(pairs))

    def train(self, pieces: list[Piece]) -> float | None:
        self.opt.zero_grad(set_to_none=True)
        total, count = 0.0, 0.0
        with self.pool.using(pieces) as pieces:
            for group in self._groups([(p, *self._example(p)) for p in pieces]):
                if _YIELD and os.environ.get("LIVEDRAFT_YIELD_FINE") == "1":
                    while _server_busy():
                        time.sleep(0.02)
                batch = self._batch(group)
                if hasattr(self.model, "observe_batch"):
                    self.model.observe_batch(batch)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device != "cpu"):
                    loss, n = self.model.loss(batch)
                if n:
                    loss.backward()
                    total, count = total + loss.detach(), count + n
            if not count:
                return None
            grads = [p.grad for p in self.params.values() if p.grad is not None]
            torch._foreach_div_(grads, count)
            torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0)
            self.opt.step()
            loss = float(total) / count  # also waits for the copies out of the pool
        self.steps += 1
        return loss

    def _example(self, p: Piece):
        r = p.req
        ex = Example(r.tokens(min(r.confirmed, r.prompt + p.end + self.lookahead)).copy(), r.prompt, p.start, p.end)
        return ex, self.model.plan(ex, self.np_rng)

    def _groups(self, items):
        """Batches of similar length, so that little is wasted on padding."""
        group = []
        for it in sorted(items, key=lambda it: it[2].rows):
            if group and ((len(group) + 1) * it[2].rows > self.opts.max_rows or len(group) == 16):
                yield group
                group = []
            group.append(it)
        if group:
            yield group

    def _batch(self, group):
        dtype = torch.bfloat16 if self.device != "cpu" else torch.float32
        feats = torch.empty(sum(plan.rows for _, _, plan in group), self.width, dtype=dtype, device=self.device)
        at = 0
        for p, _, plan in group:
            for start, n in self.pool.spans(p.req, plan.rows):
                feats[at : at + n].copy_(self._features[start : start + n], non_blocking=True)
                at += n
        return collate([ex for _, ex, _ in group], [plan for _, _, plan in group], self.device, feats)

    # running ------------------------------------------------------------------------------------------------------
    def run(self) -> None:
        failed: list[BaseException] = []

        def reader():
            try:
                while True:
                    if not self.read():
                        time.sleep(0.01)
            except BaseException as e:
                log.exception("reading captured traffic failed")
                failed.append(e)

        threading.Thread(target=reader, daemon=True, name="livedraft-reader").start()
        busy, seen, recent = 0.0, -1, deque(maxlen=16)
        while not failed:
            t = time.perf_counter()
            loss = self.step()
            if loss is None:
                time.sleep(0.02)
                continue
            busy += time.perf_counter() - t
            recent.append(loss)
            if self.steps // 16 != seen:
                seen = self.steps // 16
                log.info(
                    "step %d, version %d, loss %.3f, %d pieces from %d adapters, %.2f s/step",
                    self.steps, self.slots.latest, sum(recent) / len(recent), self.pieces, len(self.replay.by), busy / self.steps,
                )
        raise failed[0]
