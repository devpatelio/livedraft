from __future__ import annotations

import logging

import numpy as np
import torch

log = logging.getLogger("livedraft")


def pin(x) -> bool:
    """Page-lock existing memory (a tensor or array, possibly shared) so that copies to and from the GPU are fast and
    asynchronous. Without it everything still works, only slower."""
    if not torch.cuda.is_available():
        return False
    t = torch.from_numpy(x) if isinstance(x, np.ndarray) else x
    err = int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0))
    if err:
        log.warning("could not page-lock %.1f GB (CUDA error %d); copies will be slower", t.numel() * t.element_size() / 2**30, err)
    return not err


def as_bfloat16(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).view(torch.bfloat16)
