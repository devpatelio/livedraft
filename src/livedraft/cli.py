from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import time
from pathlib import Path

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
    model = from_checkpoint(meta["method"], meta["drafter_dir"], meta["target_dir"], meta["k"], device)
    log.info("training the %s drafter in %s", meta["method"], meta["drafter_dir"])
    Trainer(root, model, WeightSlots.open(root / "weights"), opts, device).run()


def export(root, out, drafter_dir=None) -> int:
    """Save the newest weights as an ordinary drafter checkpoint. Returns their version."""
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
    version = slots.latest
    new = slots.read()
    out.mkdir(parents=True)
    for f in Path(drafter_dir).iterdir():
        if f.suffix == ".safetensors":
            save_file({k: new.get(k, v).contiguous().clone() for k, v in load_file(str(f)).items()}, out / f.name, metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy(f, out / f.name)
    return version


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s livedraft: %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(prog="livedraft", description="Keep a vLLM drafter learning from the traffic it serves.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the drafter of the running servers until stopped", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    e = sub.add_parser("export", help="save the newest drafter as a checkpoint")
    for p in (t, e):
        p.add_argument("--dir", type=Path, default=Path("/dev/shm/livedraft"), help="the servers' LIVEDRAFT_DIR")
    t.add_argument("--device", default="cuda")
    for f in dataclasses.fields(Options):
        t.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    e.add_argument("out", type=Path)
    e.add_argument("--drafter-dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.dir, Options(**{f.name: getattr(a, f.name) for f in dataclasses.fields(Options)}), a.device)
    else:
        log.info("saved version %d to %s", export(a.dir, a.out, a.drafter_dir), a.out)
