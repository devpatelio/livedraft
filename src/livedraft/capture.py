"""Server side: copies what the drafter is about to read (the target's hidden states) into the capture ring.

Called from vLLM's engine loop, so nothing here waits for the GPU. Copies are queued on the GPU's own stream; a side
thread announces them in the ring once they have landed.
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .cuda import as_bfloat16
from .ring import FINISH, ROWS, START, Ring


def adapter_key(name: str | None) -> int:
    """A number for an adapter name that is the same on every server. 0 is the base model."""
    return 0 if name is None else int.from_bytes(hashlib.blake2b(name.encode(), digest_size=7).digest(), "big")


PAUSED = "paused"  # while the trainer keeps a file of this name in LIVEDRAFT_DIR, servers capture no new requests


class Capture:
    def __init__(self, ring: Ring, every: int = 1, root=None):
        self.ring, self.every = ring, every
        self.paused = None if root is None else Path(root) / PAUSED
        self.feats = as_bfloat16(ring.feats)
        self.toks = torch.from_numpy(ring.toks)
        self.uids: dict[str, int] = {}
        self._next_uid = 0
        self._stream = None
        self._error: Exception | None = None
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._announce, daemon=True, name="livedraft-capture").start()

    def start(self, req_id: str, prompt_len: int, adapter: str | None) -> None:
        if req_id.startswith("_"):  # vLLM's own warmup requests
            return
        if self.paused is not None and self.paused.exists():
            return
        uid = self._next_uid
        self._next_uid += 1
        if uid % self.every == 0:
            self.uids[req_id] = uid
            self._queue.put((None, [(START, uid, prompt_len, adapter_key(adapter))]))

    def rows(self, req_ids, starts: np.ndarray, input_ids, positions, aux) -> None:
        """One step's batch: request i ran tokens starts[i]..starts[i+1]; aux holds one [tokens, hidden] per layer."""
        self._check()
        mine = [(self.uids[r], int(starts[i]), int(starts[i + 1])) for i, r in enumerate(req_ids) if r in self.uids]
        mine = [m for m in mine if m[2] > m[1]]
        if not mine:
            return
        spans: list[list[int]] = []  # neighbouring requests become one slice
        for _, a, b in mine:
            if spans and spans[-1][1] == a:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        take = lambda x: torch.cat([x[a:b] for a, b in spans]) if len(spans) > 1 else x[spans[0][0] : spans[0][1]]
        n = sum(b - a for a, b in spans)
        row = self.ring.reserve(n)
        at = self.ring.slot(row)
        feats, toks = torch.cat([take(x) for x in aux], -1), torch.stack([take(input_ids).int(), take(positions).int()], -1)
        landed = self._copy((self.feats[at : at + n], feats), (self.toks[at : at + n], toks))
        records = []
        for uid, a, b in mine:
            records.append((ROWS, uid, row, b - a))
            row += b - a
        self._queue.put((landed, records))

    def trimmed_rows(self, req_ids, starts: torch.Tensor, n: int, input_ids, positions, aux) -> None:
        """Like rows, for adaptive verification: vLLM shortens drafts on the GPU, so only the GPU knows `starts`. Copies the
        whole batch of n tokens and the boundaries with it; the side thread works out whose rows are whose."""
        self._check()
        mine = [(i, self.uids[r]) for i, r in enumerate(req_ids) if r in self.uids]
        if not mine:
            return
        row = self.ring.reserve(n)
        at = self.ring.slot(row)
        feats, toks = torch.cat([x[:n] for x in aux], -1), torch.stack([input_ids[:n].int(), positions[:n].int()], -1)
        starts = starts.clone()  # vLLM reuses this buffer in the next step
        bounds = torch.empty(starts.shape, dtype=starts.dtype, pin_memory=starts.is_cuda)
        landed = self._copy((self.feats[at : at + n], feats), (self.toks[at : at + n], toks), (bounds, starts))

        def records():
            s = bounds.tolist()
            if s[0] != 0 or s[-1] != n:
                raise RuntimeError(f"the requests' tokens, {s[0]} to {s[-1]}, are not the {n} tokens captured")
            return [(ROWS, uid, row + s[i], s[i + 1] - s[i]) for i, uid in mine if s[i + 1] > s[i]]

        self._queue.put((landed, records))

    def _copy(self, *pairs):
        """Copy each (destination in CPU memory, source). Returns an event to wait for, if the sources are on a GPU."""
        source = pairs[0][1]
        if not source.is_cuda:
            for to, x in pairs:
                to.copy_(x)
            return None
        # on a stream of its own, so that the engine does not wait for the bus
        if self._stream is None:
            self._stream = torch.cuda.Stream(source.device)
        self._stream.wait_stream(torch.cuda.current_stream(source.device))
        with torch.cuda.stream(self._stream):
            for to, x in pairs:
                to.copy_(x, non_blocking=True)
        for _, x in pairs:
            x.record_stream(self._stream)
        return self._stream.record_event()

    def _check(self) -> None:
        """An error in the side thread is raised here, where the plugin can turn capturing off."""
        if self._error is not None:
            raise self._error

    def finish(self, req_id: str) -> None:
        uid = self.uids.pop(req_id, None)
        if uid is not None:
            self._queue.put((None, [(FINISH, uid)]))

    def flush(self) -> None:
        """Wait until everything captured so far can be read."""
        done = threading.Event()
        self._queue.put((None, done))
        done.wait()

    def _announce(self) -> None:
        while True:
            landed, records = self._queue.get()
            if isinstance(records, threading.Event):
                records.set()
                continue
            if self._error is not None:
                continue
            try:
                while landed is not None and not landed.query():
                    time.sleep(0.001)
                self.ring.extend(records() if callable(records) else records)
            except Exception as e:
                self._error = e
