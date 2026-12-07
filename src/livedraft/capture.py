"""Server side: copies what the drafter is about to read (the target's hidden states) into the capture ring.

Called from vLLM's engine loop, so nothing here waits for the GPU. Copies are queued on the GPU's own stream; a side
thread announces them in the ring once they have landed.
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time

import numpy as np
import torch

from .cuda import as_bfloat16
from .ring import FINISH, ROWS, START, Ring


def adapter_key(name: str | None) -> int:
    """A number for an adapter name that is the same on every server. 0 is the base model."""
    return 0 if name is None else int.from_bytes(hashlib.blake2b(name.encode(), digest_size=7).digest(), "big")


class Capture:
    def __init__(self, ring: Ring, every: int = 1):
        self.ring, self.every = ring, every
        self.feats = as_bfloat16(ring.feats)
        self.toks = torch.from_numpy(ring.toks)
        self.uids: dict[str, int] = {}
        self._next_uid = 0
        self._stream = None
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._announce, daemon=True, name="livedraft-capture").start()

    def start(self, req_id: str, prompt_len: int, adapter: str | None) -> None:
        if req_id.startswith("_"):  # vLLM's own warmup requests
            return
        uid = self._next_uid
        self._next_uid += 1
        if uid % self.every == 0:
            self.uids[req_id] = uid
            self._queue.put((None, [(START, uid, prompt_len, adapter_key(adapter))]))

    def rows(self, req_ids, starts: np.ndarray, input_ids, positions, aux) -> None:
        """One step's batch: request i ran tokens starts[i]..starts[i+1]; aux holds one [tokens, hidden] per layer."""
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
        landed = None
        if input_ids.is_cuda:
            # on a stream of its own, so that the engine does not wait for the bus
            if self._stream is None:
                self._stream = torch.cuda.Stream(input_ids.device)
            self._stream.wait_stream(torch.cuda.current_stream(input_ids.device))
            with torch.cuda.stream(self._stream):
                self.feats[at : at + n].copy_(feats, non_blocking=True)
                self.toks[at : at + n].copy_(toks, non_blocking=True)
            feats.record_stream(self._stream)
            toks.record_stream(self._stream)
            landed = self._stream.record_event()
        else:
            self.feats[at : at + n].copy_(feats)
            self.toks[at : at + n].copy_(toks)
        records = []
        for uid, a, b in mine:
            records.append((ROWS, uid, row, b - a))
            row += b - a
        self._queue.put((landed, records))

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
            while landed is not None and not landed.query():
                time.sleep(0.001)
            self.ring.extend(records)
