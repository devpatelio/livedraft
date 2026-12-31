"""The directory servers and trainer share. Each server owns one subdirectory and holds a lock in it while it lives, so
that a crashed server's gigabytes of shared memory are cleaned up by whoever starts next."""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import uuid
from pathlib import Path

from .ring import Ring


@contextlib.contextmanager
def _exclusive(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _alive(path: Path) -> bool:
    try:
        with open(path / "alive") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False


def live_servers(root) -> list[Path]:
    return [p for p in sorted((Path(root) / "servers").glob("*")) if _alive(p)]


def ready_servers(root) -> list[Path]:
    """Live servers that have finished starting up."""
    return [p for p in live_servers(root) if (p / "ready").exists()]


class ServerDir:
    def __init__(self, path: Path, lock, ring: Ring):
        self.path, self._lock, self.ring = path, lock, ring

    @classmethod
    def create(cls, root, rows: int, width: int, **meta) -> "ServerDir":
        root = Path(root)
        with _exclusive(root):
            for p in (root / "servers").glob("*"):
                if not _alive(p):
                    shutil.rmtree(p, ignore_errors=True)
            path = root / "servers" / f"{os.getpid()}-{uuid.uuid4().hex[:6]}"
            path.mkdir(parents=True)
            lock = open(path / "alive", "w")
            fcntl.flock(lock, fcntl.LOCK_EX)
        return cls(path, lock, Ring.create(path, rows=rows, width=width, **meta))

    def announce(self) -> None:
        """Let the trainer know. Not before vLLM has measured free GPU memory, which a trainer on this GPU would upset."""
        (self.path / "ready").touch()

    def close(self) -> None:
        self._lock.close()
