from .dflash import DFlash
from .eagle3 import Eagle3

__all__ = ["DFlash", "Eagle3", "from_checkpoint"]


def from_checkpoint(method: str, drafter_dir: str, target_dir: str, k: int, device: str):
    """The trainable twin of the drafter vLLM is serving. Parameter names equal the checkpoint's."""
    if method == "eagle3":
        return Eagle3.from_checkpoint(drafter_dir, target_dir, device)
    if method == "dflash":
        return DFlash.from_checkpoint(drafter_dir, target_dir, k, device)
    raise ValueError(f"cannot train a {method!r} drafter; eagle3 and dflash are supported")
