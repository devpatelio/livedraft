from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import time
from pathlib import Path

from . import practice
from .server import ready_servers
from .trainer import Options, Trainer
from .weights import WeightSlots

log = logging.getLogger("livedraft")


def find_server(root) -> dict | None:
    for p in ready_servers(root):
        return json.loads((p / "meta.json").read_text())
    return None


def train(root: Path, opts: Options, device: str) -> None:
    import torch

    from .drafters import from_checkpoint

    log.info("waiting for a vLLM server with LIVEDRAFT_DIR=%s", root)
    while (meta := find_server(root)) is None:
        time.sleep(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)  # it compiles a kernel for every new batch shape, and ours are all new
    model = from_checkpoint(meta["method"], meta["drafter_dir"], meta["target_dir"], meta["k"], device, protospec=opts.protospec)
    log.info("training the %s%s drafter in %s", "ProtoSpec-" if opts.protospec else "", meta["method"], meta["drafter_dir"])
    Trainer(root, model, WeightSlots.open(root / "weights"), opts, device).run()


def export(root, out, drafter_dir=None) -> int:
    """Save the newest weights as an ordinary drafter checkpoint. Returns their version."""
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    if drafter_dir is None:
        meta = find_server(root)
        if meta is None:
            raise SystemExit("no server is running; say which drafter it served with --drafter-dir")
        drafter_dir = meta["drafter_dir"]
    slots = WeightSlots.open(root / "weights")
    while True:
        version = slots.latest
        new, words = slots.read(), slots.read_words()
        if slots.latest == version:  # else a trainer published in between, and they may not belong together
            break
    out.mkdir(parents=True)
    for f in Path(drafter_dir).iterdir():
        if f.suffix == ".safetensors":
            tensors = {k: new.get(k, v).contiguous().clone() for k, v in load_file(str(f)).items()}
            if words is not None and "d2t" in tensors:
                tensors["d2t"][:] = torch.from_numpy(words - np.arange(len(words)))
            if words is not None and "t2d" in tensors:
                tensors["t2d"][:] = False
                tensors["t2d"][words] = True
            save_file(tensors, out / f.name, metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy(f, out / f.name)
    return version


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s livedraft: %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(prog="livedraft", description="Keep a vLLM drafter learning from the traffic it serves.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the drafter of the running servers until stopped", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    e = sub.add_parser("export", help="save the newest drafter as a checkpoint")
    r = sub.add_parser("practice", help="let new adapters answer questions in a server's spare time, so that the drafter knows them before their first request", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    r.add_argument("--url", default="http://localhost:8000", help="the server")
    r.add_argument("--answers", type=int, default=100, help="answers per adapter")
    r.add_argument("--workers", type=int, default=8, help="answers at a time")
    r.add_argument("--only-new", action="store_true", help="leave out the adapters the server has now")
    r.add_argument("--body", type=json.loads, default={}, help="more fields for the requests, as JSON")
    for p in (t, e):
        p.add_argument("--dir", type=Path, default=Path("/dev/shm/livedraft"), help="the servers' LIVEDRAFT_DIR")
    t.add_argument("--device", default="cuda")
    for f in dataclasses.fields(Options):
        if f.type is bool or f.default is False or f.default is True:
            t.add_argument("--" + f.name.replace("_", "-"), action="store_true", default=f.default)
        else:
            t.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    e.add_argument("out", type=Path)
    e.add_argument("--drafter-dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.dir, Options(**{f.name: getattr(a, f.name) for f in dataclasses.fields(Options)}), a.device)
    elif a.cmd == "practice":
        practice.run(practice.Server(a.url, a.body), answers=a.answers, workers=a.workers, skip=a.only_new)
    else:
        log.info("saved version %d to %s", export(a.dir, a.out, a.drafter_dir), a.out)
