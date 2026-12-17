"""The lighter optimizers of the paper's trainer comparison (Table "Trainers for the DFlash drafter"): AdamW without weight decay
that takes less GPU memory than PyTorch's.

They are not options of the plugin, which trains a LoRA instead. To repeat those runs, train the whole DFlash drafter at learning
rate 1e-4 and set `self.opt = make("bf16" or "cpu", self.params.values(), opts.lr, device)` in livedraft.trainer.Trainer.
"""

from __future__ import annotations

import torch


class AdamBf16:
    """Both moments are stored in bfloat16; the update is computed in float32 on float32 weights."""

    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        (b1, b2), t = self.betas, self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            m32 = m.float().mul_(b1).add_(p.grad, alpha=1 - b1)
            v32 = v.float().mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            m.copy_(m32), v.copy_(v32)
            p.addcdiv_(m32, v32.div_(1 - b2**t).sqrt_().add_(self.eps), value=-self.lr / (1 - b1**t))


class AdamCPU:
    """Float32 weights and moments live in CPU memory, and the update is computed there. The GPU keeps bfloat16 weights and gradients."""

    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        cuda = self.params[0].device.type != "cpu"
        buffer = lambda p, dtype: torch.empty(p.shape, dtype=dtype, pin_memory=cuda)
        self.w = [p.detach().float().cpu().clone() for p in self.params]
        self.m, self.v = ([torch.zeros_like(w) for w in self.w] for _ in range(2))
        self.grads, self.out = ([buffer(p, torch.bfloat16) for p in self.params] for _ in range(2))
        if cuda:
            for p in self.params:
                p.data = p.data.bfloat16()

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        (b1, b2), t = self.betas, self.t
        live = [i for i, p in enumerate(self.params) if p.grad is not None]
        for i in live:
            self.grads[i].copy_(self.params[i].grad, non_blocking=True)
        if self.params[0].device.type != "cpu":
            torch.cuda.synchronize()
        g = [self.grads[i].float() for i in live]
        w, m, v = ([x[i] for i in live] for x in (self.w, self.m, self.v))
        torch._foreach_mul_(m, b1), torch._foreach_add_(m, g, alpha=1 - b1)
        torch._foreach_mul_(v, b2), torch._foreach_addcmul_(v, g, g, value=1 - b2)
        d = torch._foreach_div(v, 1 - b2**t)
        torch._foreach_sqrt_(d), torch._foreach_add_(d, self.eps)
        torch._foreach_addcdiv_(w, m, d, value=-self.lr / (1 - b1**t))
        for i in live:
            self.out[i].copy_(self.w[i])
            self.params[i].data.copy_(self.out[i], non_blocking=True)
        if self.params[0].device.type != "cpu":
            torch.cuda.synchronize()  # `out` is rewritten by the next step


def make(name: str, params, lr: float, device: str):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0, fused=device != "cpu")
    return {"bf16": AdamBf16, "cpu": AdamCPU}[name](params, lr)
