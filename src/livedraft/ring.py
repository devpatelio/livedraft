"""Shared-memory capture ring. One vLLM worker writes it, one trainer reads it.

Two parts: a ring of rows (the target's hidden states plus token id and position for each captured token), and a ring
of small records that says what those rows are. A record is (kind, a, b, c):

    START   uid, prompt length, adapter key      a request we are going to capture
    ROWS    uid, row, number of rows             one step's tokens of that request
    FINISH  uid                                  it finished or was preempted

The writer never waits. A reader that falls behind finds out from `poll` (records lost) or `intact` (rows overwritten).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

START, ROWS, FINISH = 1, 2, 3
_FIELDS = 5  # sequence number, kind, a, b, c


class Ring:
    def __init__(self, path: Path, meta: dict, mode: str):
        self.path, self.meta = Path(path), meta
        self.rows, self.width, self.log_len = meta["rows"], meta["width"], meta["log"]
        # plain arrays: indexing a memmap object is slow
        mm = lambda name, dtype, shape: np.asarray(np.memmap(self.path / name, dtype=dtype, mode=mode, shape=shape))
        self.feats = mm("feats.bin", np.uint16, (self.rows, self.width))  # bfloat16 bits
        self.toks = mm("toks.bin", np.int32, (self.rows, 2))  # token id, position
        self.log = mm("log.bin", np.int64, (self.log_len, _FIELDS))
        self.head = mm("head.bin", np.int64, (2,))  # records written, rows reserved
        self.seen = int(self.head[0])

    @classmethod
    def create(cls, path, rows: int, width: int, log: int = 1 << 18, **extra) -> "Ring":
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = dict(rows=rows, width=width, log=log, **extra)
        sizes = {"feats.bin": rows * width * 2, "toks.bin": rows * 8, "log.bin": log * _FIELDS * 8, "head.bin": 16}
        for name, size in sizes.items():
            with open(path / name, "wb") as f:
                os.posix_fallocate(f.fileno(), 0, size)  # fails cleanly when shared memory is full
        ring = cls(path, meta, "r+")
        (path / "meta.json").write_text(json.dumps(meta))
        return ring

    @classmethod
    def open(cls, path) -> "Ring":
        return cls(Path(path), json.loads((Path(path) / "meta.json").read_text()), "r")

    # writer ---------------------------------------------------------------------------------------------------------
    def reserve(self, n: int) -> int:
        """Claim n consecutive rows. Returns an ever-increasing row number; `slot` turns it into an index."""
        if n > self.rows:
            raise ValueError(f"{n} rows do not fit in a ring of {self.rows}")
        start = int(self.head[1])
        left = self.rows - start % self.rows
        if n > left:
            start += left
        self.head[1] = start + n
        return start

    def append(self, kind: int, a: int, b: int = 0, c: int = 0) -> None:
        self.extend([(kind, a, b, c)])

    def extend(self, records: list[tuple]) -> None:
        if not records:
            return
        seq = int(self.head[0])
        at = np.arange(seq, seq + len(records))
        self.log[at % self.log_len, 1:] = [tuple(r) + (0,) * (_FIELDS - 1 - len(r)) for r in records]
        self.log[at % self.log_len, 0] = at + 1
        self.head[0] = seq + len(records)

    # reader ---------------------------------------------------------------------------------------------------------
    def poll(self):
        """Records since the last call, or None if some were lost (the reader then continues from now)."""
        end = int(self.head[0])
        if end == self.seen:
            return []
        if end - self.seen <= self.log_len:
            ix = np.arange(self.seen, end)
            recs = np.array(self.log[ix % self.log_len])
            if (recs[:, 0] == ix + 1).all():
                self.seen = end
                return [tuple(r) for r in recs[:, 1:].tolist()]
        self.seen = int(self.head[0])
        return None

    def slot(self, row: int) -> int:
        return row % self.rows

    def intact(self, row: int) -> bool:
        return int(self.head[1]) - self.rows <= row
