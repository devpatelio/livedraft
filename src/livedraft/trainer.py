"""Trainer side: reads what the servers capture, trains the drafter on it, publishes the result."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .capture import PAUSED
from .cuda import as_bfloat16, pin
from .drafters.common import Example, collate
from .drafters.low_rank import add_low_rank
from .practice import Server
from .requests import Assembler, Piece, Pool, Replay
from .ring import FINISH, ROWS, START, Ring
from .server import ready_servers
from .vocab import Vocabulary, predictor
from .weights import WeightSlots

log = logging.getLogger("livedraft")


def option(default, help: str):
    return field(default=default, metadata={"help": help})


@dataclass
class Options:
    fresh: int = option(16, "pieces of new traffic per training step")
    replay: int = option(16, "pieces of older traffic per training step, equally from every adapter seen")
    every: int = option(16, "take a step for every so many new pieces")
    publish: int = option(8, "publish new weights every so many steps")
    piece: int = option(128, "output tokens per piece")
    lr: float = option(3e-5, "learning rate")
    lora_rank: int = option(0, "train low-rank changes of this rank instead of the whole drafter, which takes less GPU memory; 0 trains it all")
    lora_lr: float = option(1e-3, "learning rate of the low-rank changes")
    words: int = option(8192, "EAGLE-3: words to swap into its vocabulary per update, at most; 0 leaves it as it is")
    memory_gb: float = option(32.0, "CPU memory for captured traffic")
    max_rows: int = option(20000, "context tokens per backward pass; lower it if the trainer runs out of GPU memory")
    share: str = option("", "address of the server whose GPU the trainer shares; it then trains only while that server has room")
    seed: int = option(0, "random seed")
    stop_after: int = option(0, "adapt, then freeze: after this many steps publish, stop capturing and quit; 0 never stops")
    period: float = option(0.0, "train in bursts that start every so many seconds, and publish once at the end of each; 0 trains all the time")
    burst: int = option(32, "steps per burst, if period is set")
    words_only: int = option(0, "EAGLE-3: 1 swaps words into the vocabulary at the usual pace but trains nothing")
    focus: str = option("uniform", "DFlash: where training blocks start; uniform, or rejected: at the drafts the target rejected, weighted by the tokens lost")
    bank: int = option(0, "1: a LoRA per adapter instead of one shared, each trained on its own adapter's pieces and published as a file that servers with LIVEDRAFT_DRAFT_LORA_LIVE copy into batched per-adapter LoRAs (DFlash, with --lora-rank)")


class Trainer:
    def __init__(self, root, model, slots: WeightSlots, opts: Options, device: str = "cuda"):
        self.root, self.model, self.slots, self.opts, self.device = Path(root), model, slots, opts, device
        self.params = model.trainable()
        for name, w in slots.read().items():
            self.params[name].data.copy_(w)
        self.published = self.params
        if opts.lora_rank:
            self.params, self.published = add_low_rank(model, opts.lora_rank)
        self.banks, self.bank_opts, self.bank_version = {}, {}, 0
        if opts.bank:
            assert opts.lora_rank, "--bank needs --lora-rank"
            from .drafters.low_rank import LowRankLinear

            self.low_rank = {n: m for n, m in model.named_modules() if isinstance(m, LowRankLinear)}
        self.vocab = self._predict = None
        if slots.words is not None:
            model.set_vocab_map(slots.read_words())
            if opts.words and model.target_head is not None:
                self.vocab = Vocabulary(model.words.tolist(), len(model.target_to_draft))
        self.width = model.fc.in_features
        model.focus = opts.focus
        self.lookahead = model.lookahead
        self.replay, self.rng, self.np_rng = Replay(opts.seed), random.Random(opts.seed), np.random.default_rng(opts.seed)
        self.readers: dict[Path, tuple[Ring, Assembler]] = {}
        self.inbox: deque[Piece] = deque()
        self.waiting: list[Piece] = []
        self.steps = self.pieces = self.lost = 0
        self._left, self._next_burst = 0, None
        low_rank = [p for n, p in self.params.items() if "lora_" in n]
        whole = [p for n, p in self.params.items() if "lora_" not in n]
        groups = [dict(params=ps, lr=lr) for ps, lr in ((whole, opts.lr), (low_rank, opts.lora_lr)) if ps]
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0, fused=device != "cpu")
        block = 256
        blocks = max(4, int(opts.memory_gb * 2**30) // (block * self.width * 2))
        array = np.zeros((blocks * block, self.width), dtype=np.uint16)
        pin(array)
        self.pool, self._features = Pool(blocks, self.width, block, array), as_bfloat16(array)
        self.shared = Server(opts.share) if opts.share else None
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
        if self.opts.period:
            return self._burst_step()
        if len(self.waiting) < self.opts.every:
            return None
        if self.opts.words_only:
            self.waiting = []
            self.steps += 1
            if self.steps % self.opts.publish == 0:
                self._swap_words()  # nothing will train these rows, so publish them as predicted
                self._publish()
            return 0.0
        fresh = self.rng.sample(self.waiting, min(self.opts.fresh, len(self.waiting)))
        self.waiting = []
        loss = self.train(fresh + self.replay.sample(self.opts.replay))
        if loss is not None and self.steps % self.opts.publish == 0:
            self._publish()
            self._swap_words()  # after publishing, so that new rows are trained before anyone drafts with them
        elif loss is None:
            self._swap_words()  # there may be nothing to learn because the drafter has none of these words
        return loss

    def _publish(self) -> None:
        if self.opts.bank:
            return self._publish_bank()
        self.slots.publish(self.published, None if self.vocab is None else self.vocab.words)

    def _burst_step(self) -> float | None:
        """One step of a burst: its fresh pieces come from all traffic since the last burst that is still in memory."""
        now = time.monotonic()
        if self._next_burst is None:
            self._next_burst = now + self.opts.period
        self.waiting = [p for p in self.waiting if not p.req.dead]
        if not self._left:
            if now < self._next_burst or len(self.waiting) < self.opts.fresh:
                return None
            self._left = self.opts.burst
            self._next_burst = max(self._next_burst + self.opts.period, now)
            self._swap_words()
        loss = self.train(self.rng.sample(self.waiting, min(self.opts.fresh, len(self.waiting))) + self.replay.sample(self.opts.replay))
        self._left -= 1
        if not self._left:
            self.waiting = []
            self._publish()
        return loss

    def done(self) -> bool:
        """Whether an adapt-then-freeze trainer has finished. Publishes its last steps and tells the servers to stop capturing."""
        if not self.opts.stop_after or self.steps < self.opts.stop_after:
            return False
        if self.steps % self.opts.publish:
            self._publish()
        (self.root / PAUSED).touch()
        return True

    def _swap_words(self) -> None:
        pairs = self.vocab.update(self.opts.words) if self.vocab is not None else []
        if pairs:
            if self._predict is None:
                self._predict = predictor(self.model.target_head, self.model.lm_head.weight, self.model.words)
            self.model.swap(pairs, self._predict(torch.tensor([w for _, w in pairs])), self.opt)
            log.info("%d words joined the drafter's vocabulary", len(pairs))

    def _wait_for_room(self) -> None:
        while self.shared is not None and self.shared.crowded():
            time.sleep(0.05)

    def _use(self, adapter: int) -> list:
        """Put this adapter's LoRAs into the drafter, creating them (A random, B zero) the first time."""
        import math

        if adapter not in self.banks:
            P = {}
            for n, m in self.low_rank.items():
                a = torch.empty_like(m.lora_A)
                torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                P[n] = (torch.nn.Parameter(a), torch.nn.Parameter(torch.zeros_like(m.lora_B)))
            self.banks[adapter] = P
            self.bank_opts[adapter] = torch.optim.AdamW([p for ab in P.values() for p in ab], lr=self.opts.lora_lr, betas=(0.9, 0.95), weight_decay=0, fused=self.device != "cpu")
        for n, m in self.low_rank.items():
            m.lora_A, m.lora_B = self.banks[adapter][n]
        return [p for ab in self.banks[adapter].values() for p in ab]

    def _train_bank(self, pieces: list[Piece]) -> float | None:
        """Each adapter's pieces train only that adapter's LoRAs; gradients are averaged and clipped per adapter."""
        total, count = 0.0, 0.0
        with self.pool.using(pieces) as pieces:  # group what the pool still holds: it drops pieces whose rows are gone
            by: dict[int, list] = {}
            for p in pieces:
                by.setdefault(p.req.adapter, []).append(p)
            items = {a: [(p, *self._example(p)) for p in ps] for a, ps in by.items()}
            for a, its in items.items():
                params = self._use(a)
                for q in params:
                    q.grad = None
                n_a = 0.0
                for group in self._groups(its):
                    self._wait_for_room()
                    with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device != "cpu"):
                        loss, n = self.model.loss(self._batch(group))
                    if n:
                        loss.backward()
                        total, count, n_a = total + loss.detach(), count + n, n_a + n
                if n_a:
                    grads = [q.grad for q in params if q.grad is not None]
                    torch._foreach_div_(grads, n_a)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    self.bank_opts[a].step()
            if not count:
                return None
            loss = float(total) / count
        self.steps += 1
        return loss

    def _publish_bank(self) -> None:
        """Every adapter's LoRAs, in bf16, to a numbered file in the shared directory; servers read the newest."""
        import os

        self.bank_version += 1
        data = {a: {n: (A.detach().to(torch.bfloat16).cpu(), B.detach().to(torch.bfloat16).cpu()) for n, (A, B) in P.items()} for a, P in self.banks.items()}
        tmp = self.root / f"bank_{self.bank_version}.tmp"
        torch.save(data, tmp)
        os.replace(tmp, self.root / f"bank_{self.bank_version}.pt")
        (self.root / "bank.version.tmp").write_text(str(self.bank_version))
        os.replace(self.root / "bank.version.tmp", self.root / "bank.version")
        old = self.root / f"bank_{self.bank_version - 3}.pt"
        if old.exists():
            old.unlink()

    def train(self, pieces: list[Piece]) -> float | None:
        if self.opts.bank:
            return self._train_bank(pieces)
        self.opt.zero_grad(set_to_none=True)
        total, count = 0.0, 0.0
        with self.pool.using(pieces) as pieces:
            for group in self._groups([(p, *self._example(p)) for p in pieces]):
                self._wait_for_room()
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device != "cpu"):
                    loss, n = self.model.loss(self._batch(group))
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
        ex = Example(r.tokens(min(r.confirmed, r.prompt + p.end + self.lookahead)).copy(), r.prompt, p.start, p.end,
                     drafts=(np.array(r.drafted[: len(r.accepted)]), np.array(r.accepted)) if r.accepted else None)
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
        while not failed and not self.done():
            self._wait_for_room()  # before choosing what to train on, so that it is the newest traffic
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
                    "step %d, version %d, loss %.3f, %d pieces from %d adapters, %.2f s/step, peak %.2f GiB allocated, %.2f GiB reserved",
                    self.steps, self.slots.latest, sum(recent) / len(recent), self.pieces, len(self.replay.by), busy / self.steps,
                    torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0., torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.,
                )
        if failed:
            raise failed[0]
        log.info("stopped after %d steps; version %d stays", self.steps, self.slots.latest)
