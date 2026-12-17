from .dflash import DFlash
from .eagle3 import Eagle3
from .protospec import (
    DFlashMaskAnchorInjector,
    ProtoSpecConfig,
    ProtoSpecDFlash,
    ProtoSpecEagle3,
    SharedPlusRoutedLoRALinear,
    SubspaceProtoRouter,
)

__all__ = [
    "DFlash",
    "DFlashMaskAnchorInjector",
    "Eagle3",
    "ProtoSpecConfig",
    "ProtoSpecDFlash",
    "ProtoSpecEagle3",
    "SharedPlusRoutedLoRALinear",
    "SubspaceProtoRouter",
    "from_checkpoint",
]


def from_checkpoint(method: str, drafter_dir: str, target_dir: str, k: int, device: str, protospec: bool = False, ps_cfg: ProtoSpecConfig | None = None):
    """The trainable twin of the drafter vLLM is serving. Parameter names equal the checkpoint's."""
    if method == "eagle3":
        m = Eagle3.from_checkpoint(drafter_dir, target_dir, device)
        return ProtoSpecEagle3(m, ps_cfg).to(device) if protospec else m
    if method == "dflash":
        m = DFlash.from_checkpoint(drafter_dir, target_dir, k, device)
        if protospec:
            ps = ProtoSpecDFlash(m, ps_cfg).to(device)
            if ps.cfg.freeze_trunk and device != "cpu":
                for p in ps.parameters():
                    p.data = p.data.bfloat16() if not p.requires_grad else p.data.float()
            return ps
        return m
    raise ValueError(f"cannot train a {method!r} drafter; eagle3 and dflash are supported")
