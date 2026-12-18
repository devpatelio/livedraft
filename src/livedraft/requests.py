"""Turns captured rows back into requests, and requests into training pieces.

While a request is being served, each step captures the tokens it ran, including drafts that are then rejected. The next
step of the same request starts right after the last accepted token and overwrites the rejected ones, so everything
before the start of the newest step is final ("confirmed").
"""

from __future__ import annotations

import contextlib
import random
import threading
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

MIN_PIECE = 8  # shorter leftovers are not worth a training slot


@dataclass(eq=False)
class Request:
    adapter: int
    prompt: int  # prompt length; counted from `origin` once the first rows arrive
    origin: int | None = None  # position of the first captured token (> 0 when the prefix cache skipped some)
    captured: int = 0  # rows captured so far, including unconfirmed ones
    confirmed: int = 0
    next: int = 0  # first output token that is not in a piece yet
    blocks: list[int] = field(default_factory=list)
    ids: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.int64))
    using: int = 0
    dead: bool = False
    last: tuple[int, int] | None = None  # (first row, rows) of the latest step
    drafted: list[int] = field(default_factory=list)  # served drafts: position of the known token ...
    accepted: list[int] = field(default_factory=list)  # ... and how many of its drafted tokens the target accepted

    def tokens(self, n: int) -> np.ndarray:
        return self.ids[:n]


@dataclass(eq=False, slots=True)
class Piece:
    """Output tokens start..end of a request: what one training example learns to draft."""

    req: Request
    start: int
    end: int


class Pool:
    """Fixed amount of CPU memory for hidden states, in blocks of rows. `array` may be pinned by the caller."""

    def __init__(self, blocks: int, width: int, block_rows: int = 256, array: np.ndarray | None = None):
        self.block_rows, self.width = block_rows, width
        self.array = np.zeros((blocks * block_rows, width), dtype=np.uint16) if array is None else array
        self.free = list(range(blocks))
        self.held: dict[int, list[Request]] = defaultdict(list)  # adapter -> its requests, oldest first
        self.lock = threading.RLock()
        self.evicted = 0

    def ensure(self, req: Request, rows: int) -> bool:
        """Give req room for `rows` rows, evicting others if needed. False if that is impossible."""
        need = -(-rows // self.block_rows)
        with self.lock:
            if req.dead:
                return False
            if not req.blocks and need:
                self.held[req.adapter].append(req)
            while len(req.blocks) < need:
                if not self.free and not self._evict(req):
                    return False
                req.blocks.append(self.free.pop())
        return True

    def _evict(self, keep: Request) -> bool:
        size = lambda a: sum(len(r.blocks) for r in self.held[a])
        for a in sorted(self.held, key=size, reverse=True):
            for r in self.held[a]:
                if r is not keep and not r.using and r.blocks:
                    self.release(r)
                    self.evicted += 1
                    return True
        return False

    def release(self, req: Request) -> None:
        with self.lock:
            req.dead = True
            self.free += req.blocks
            req.blocks = []
            if req in self.held[req.adapter]:
                self.held[req.adapter].remove(req)

    @contextlib.contextmanager
    def using(self, pieces):
        """Keep these pieces' requests from being evicted. Yields the ones that have not been already."""
        with self.lock:
            pieces = [p for p in pieces if not p.req.dead]
            reqs = [p.req for p in pieces]
            for r in reqs:
                r.using += 1
        try:
            yield pieces
        finally:
            with self.lock:
                for r in reqs:
                    r.using -= 1

    def spans(self, req: Request, rows: int, first: int = 0):
        """(index in self.array, count) runs that make up rows first..rows of a request."""
        i = first
        while i < rows:
            n = min(self.block_rows - i % self.block_rows, rows - i)
            yield req.blocks[i // self.block_rows] * self.block_rows + i % self.block_rows, n
            i += n


class Assembler:
    def __init__(self, pool: Pool, piece: int = 128, lookahead: int = 8):
        self.pool, self.piece, self.lookahead = pool, piece, lookahead
        self.requests: dict[object, Request] = {}
        self._ready: list[Piece] = []

    def start(self, uid, prompt_len: int, adapter: int) -> None:
        self.requests[uid] = Request(adapter=adapter, prompt=prompt_len)

    def rows(self, uid, pos: int, ids: np.ndarray, feats: np.ndarray) -> None:
        r = self.requests.get(uid)
        if r is None:
            return
        if r.origin is None:
            r.origin = pos
            r.prompt -= pos
        i, n = pos - r.origin, len(ids)
        if i < r.confirmed or r.prompt < 2 or i > r.captured or not self.pool.ensure(r, i + n):
            return self.drop(uid)
        if i + n > len(r.ids):
            r.ids = np.concatenate([r.ids, np.zeros(max(len(r.ids), i + n - len(r.ids)), dtype=np.int64)])
        r.ids[i : i + n] = ids
        if r.last is not None:  # the previous step was [known token, drafts]; this one starts right after what was accepted of it
            li, ln = r.last
            if ln >= 2 and li >= r.prompt and i > li:
                r.drafted.append(li)
                r.accepted.append(min(i - li - 1, ln - 1))
        r.last = (i, n)
        done = 0
        for at, k in self.pool.spans(r, i + n, i):
            self.pool.array[at : at + k] = feats[done : done + k]
            done += k
        r.captured, r.confirmed = i + n, i
        while r.next + self.piece + self.lookahead <= r.confirmed - r.prompt:
            self._emit(r, r.next + self.piece)

    def finish(self, uid) -> None:
        r = self.requests.pop(uid, None)
        if r is None or r.dead:
            return
        total = r.confirmed - r.prompt
        while total - r.next >= MIN_PIECE:
            self._emit(r, min(total, r.next + self.piece))

    def drop(self, uid) -> None:
        r = self.requests.pop(uid, None)
        if r is not None:
            self.pool.release(r)

    def reset(self) -> None:
        for uid in list(self.requests):
            self.drop(uid)

    def take(self) -> list[Piece]:
        out, self._ready = self._ready, []
        return out

    def _emit(self, r: Request, end: int) -> None:
        self._ready.append(Piece(r, r.next, end))
        r.next = end


class Replay:
    """Past pieces, drawn by picking an adapter uniformly and then one of its pieces, so quiet adapters are kept."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.by: dict[int, list[Piece]] = {}

    def add(self, pieces) -> None:
        for p in pieces:
            self.by.setdefault(p.req.adapter, []).append(p)

    def sample(self, k: int) -> list[Piece]:
        out = []
        while len(out) < k and self.by:
            a = self.rng.choice(list(self.by))
            ps = self.by[a]
            i = self.rng.randrange(len(ps))
            if not ps[i].req.dead:
                out.append(ps[i])
                continue
            ps[:] = [p for p in ps if not p.req.dead]
            if not ps:
                del self.by[a]
        return out
