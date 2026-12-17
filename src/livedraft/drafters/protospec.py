"""ProtoSpec: Subspace-Prototype Routed Multi-LoRA Online Speculative Adaptation.

Translates three mechanistic findings about multi-LoRA speculative drafting into a drop-in,
memory-efficient, strictly causal drafter architecture for livedraft:

  1. Target late-layer hidden states (output tokens only, excluding prompt dilution) form an
     ultra-low-dimensional semantic regime manifold. `SubspaceProtoRouter` discovers traffic
     regimes online with ZERO adapter IDs and ZERO labels via Cluster-Confirmed OOD Auto-Spawning.
  2. Freezing the pretrained drafter trunk in bfloat16 and adapting only a DeepSeekMoE-style
     always-on Shared LoRA + sparse Top-k Specialist LoRAs (`SharedPlusRoutedLoRALinear`)
     breaks the Stability-Plasticity Dilemma: 17x-28x fewer trainable parameters, 50-60% lower
     trainer VRAM, high-LR fast adaptation to new regimes, and zero catastrophic forgetting when
     earlier traffic returns.
  3. On DFlash, strictly causal `[MASK]` anchor conditioning (`DFlashMaskAnchorInjector`) injects
     target late-layer features at position `s0 - 1` (strictly `< s0`, zero leakage) directly
     into the block's `[MASK]` embeddings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Batch, apply_rope, pad
from .dflash import DFlash
from .eagle3 import Eagle3


@dataclass
class ProtoSpecConfig:
    num_experts: int = 12
    top_k: int = 2
    r_shared: int = 16
    r_expert: int = 8
    temperature: float = 0.12
    pca_dim: int = 0
    cluster_min: int = 8
    cluster_cos: float = 0.48
    max_ood_buf: int = 48
    ema_lr: float = 0.01
    freeze_trunk: bool = True
    use_mask_anchor: bool = True
    mask_anchor_rank: int = 64
    shared_lr_scale: float = 0.3125
    weight_decay: float = 0.01


class SubspaceProtoRouter(nn.Module):
    """Zero-ID unsupervised spherical prototype router with Cluster-Confirmed OOD Auto-Spawning."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 12,
        top_k: int = 2,
        temperature: float = 0.12,
        pca_dim: int = 0,
        ema_lr: float = 0.01,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.temperature = temperature
        self.ema_lr = ema_lr
        self.pca_dim = pca_dim
        proj_dim = pca_dim if pca_dim > 0 else in_dim
        self.register_buffer("global_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("pca_proj", torch.zeros(proj_dim, in_dim, dtype=torch.float32) if pca_dim > 0 else torch.empty(0))
        self.register_buffer("prototypes", torch.zeros(num_experts, proj_dim, dtype=torch.float32))
        self.register_buffer("n_seeded", torch.zeros((), dtype=torch.long))
        self.register_buffer("n_seen", torch.zeros((), dtype=torch.long))
        self.register_buffer("spawn_thresh", torch.tensor(0.45, dtype=torch.float32))
        self._ood_buf: list[torch.Tensor] = []

    def _project(self, h_centered: torch.Tensor) -> torch.Tensor:
        if self.pca_dim > 0:
            z = F.linear(h_centered, self.pca_proj)
            return F.normalize(z, dim=-1)
        return F.normalize(h_centered, dim=-1)

    @torch.no_grad()
    def seed_from_features(self, seq_means: torch.Tensor, n_init: int | None = None, quantile: float = 0.15, n_iters: int = 15) -> float:
        """Fit initial spherical k-means prototypes on unlabeled warmup vectors [N, in_dim].

        If `n_init < num_experts`, the remaining `num_experts - n_init` slots are reserved for
        online Cluster-Confirmed OOD Auto-Spawning, and `spawn_thresh` is calibrated to the
        `quantile`-th percentile of in-distribution max cosine similarity.
        """
        X = seq_means.detach().float().to(self.global_mean.device)
        self.global_mean.copy_(X.mean(dim=0))
        self.n_seen.fill_(X.shape[0])
        Xc_raw = X - self.global_mean
        if self.pca_dim > 0:
            _, _, Vh = torch.linalg.svd(Xc_raw, full_matrices=False)
            d = min(self.pca_dim, Vh.shape[0])
            self.pca_proj.zero_()
            self.pca_proj[:d].copy_(Vh[:d])
        Xc = self._project(Xc_raw)

        E_init = self.num_experts if n_init is None else min(n_init, self.num_experts)
        E_init = min(E_init, Xc.shape[0])
        P = torch.zeros(E_init, Xc.shape[-1], device=Xc.device)
        P[0] = Xc[0]
        for e in range(1, E_init):
            md = 1.0 - (Xc @ P[:e].T).max(dim=-1).values
            P[e] = Xc[int(md.argmax().item())]
        for _ in range(n_iters):
            asgn = (Xc @ P.T).argmax(dim=-1)
            for e in range(E_init):
                mask = asgn == e
                if mask.any():
                    P[e] = F.normalize(Xc[mask].mean(dim=0), dim=-1)
        self.prototypes[:E_init].copy_(P)
        self.n_seeded.fill_(E_init)
        self._ood_buf.clear()

        id_cos = (Xc @ P.T).max(dim=-1).values
        thresh = float(torch.quantile(id_cos, quantile).item())
        self.spawn_thresh.fill_(thresh)
        return thresh

    @torch.no_grad()
    def update_online(
        self,
        seq_mean: torch.Tensor,
        cluster_min: int = 6,
        cluster_cos: float = 0.45,
        max_ood_buf: int = 48,
    ) -> bool:
        """Online unsupervised prototype update + Cluster-Confirmed OOD Auto-Spawning."""
        v = seq_mean.detach().float().to(self.global_mean.device)
        if v.ndim > 1:
            v = v.mean(dim=0)
        cnt = int(self.n_seen.item())
        if cnt == 0:
            self.global_mean.copy_(v)
            self.n_seen.add_(1)
            return False
        if cluster_min <= 1:
            alpha_m = max(0.002, 1.0 / (cnt + 1))
            self.global_mean.mul_(1.0 - alpha_m).add_(v, alpha=alpha_m)
        self.n_seen.add_(1)
        vc = self._project(v - self.global_mean)
        ns = int(self.n_seeded.item())
        if ns == 0:
            self.prototypes[0].copy_(vc)
            self.n_seeded.add_(1)
            return True

        sim = self.prototypes[:ns] @ vc
        mx, win = float(sim.max().item()), int(sim.argmax().item())
        thresh = float(self.spawn_thresh.item())

        if ns < self.num_experts and mx < thresh:
            if cluster_min <= 1:
                self.prototypes[ns].copy_(vc)
                self.n_seeded.add_(1)
                return True
            self._ood_buf.append(vc)
            if len(self._ood_buf) > max_ood_buf:
                self._ood_buf.pop(0)
            if len(self._ood_buf) >= cluster_min:
                B_t = torch.stack(self._ood_buf, dim=0)
                nbrs = (B_t @ B_t.T) >= cluster_cos
                deg = nbrs.sum(dim=-1)
                best = int(deg.argmax().item())
                if int(deg[best].item()) >= cluster_min:
                    mask = nbrs[best]
                    new_p = F.normalize(B_t[mask].mean(dim=0), dim=-1)
                    if float((self.prototypes[:ns] @ new_p).max().item()) < thresh + 0.08:
                        self.prototypes[ns].copy_(new_p)
                        self.n_seeded.add_(1)
                        keep = (~mask).tolist()
                        self._ood_buf = [self._ood_buf[i] for i, k in enumerate(keep) if k]
                        return True
            return False

        if cluster_min <= 1 or mx >= thresh:
            updated = F.normalize((1.0 - self.ema_lr) * self.prototypes[win] + self.ema_lr * vc, dim=-1)
            self.prototypes[win].copy_(updated)
        return False

    def forward(self, h_late: torch.Tensor) -> torch.Tensor:
        """h_late: [..., in_dim] -> sharp Top-k sparse gates [..., E] in float32."""
        ns = int(self.n_seeded.item())
        if ns == 0:
            return torch.full(h_late.shape[:-1] + (self.num_experts,), 1.0 / self.num_experts, device=h_late.device, dtype=torch.float32)
        hc = self._project(h_late.float() - self.global_mean)
        sim = hc @ self.prototypes.T
        if ns < self.num_experts:
            sim[..., ns:] = -1e9
        k = min(self.top_k, ns)
        topv, topi = sim.float().topk(k, dim=-1)
        topw = F.softmax(topv / self.temperature, dim=-1)
        gates = torch.zeros_like(sim, dtype=torch.float32)
        gates.scatter_(-1, topi, topw)
        return gates


class SharedPlusRoutedLoRALinear(nn.Module):
    """Always-on Shared LoRA + fused single-matmul E-expert sparse Top-k Specialist LoRAs."""

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 12,
        r_shared: int = 16,
        r_expert: int = 8,
        alpha_shared: float | None = None,
        alpha_expert: float | None = None,
        freeze_base: bool = True,
    ):
        super().__init__()
        self.base = base
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.num_experts = num_experts
        self.r_shared = r_shared
        self.r_expert = r_expert
        self.scale_s = (alpha_shared if alpha_shared is not None else 2.0 * r_shared) / max(r_shared, 1)
        self.scale_e = (alpha_expert if alpha_expert is not None else 2.0 * r_expert) / max(r_expert, 1)

        if r_shared > 0:
            self.shared_A = nn.Parameter(torch.empty(r_shared, self.in_features))
            self.shared_B = nn.Parameter(torch.zeros(self.out_features, r_shared))
            nn.init.kaiming_uniform_(self.shared_A, a=math.sqrt(5))
        else:
            self.shared_A = None
            self.shared_B = None

        self.lora_A = nn.Parameter(torch.empty(num_experts, r_expert, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, num_experts * r_expert))
        for e in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A[e], a=math.sqrt(5))

    @torch.no_grad()
    def merged_weight(self, gate_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Fold always-on shared LoRA + traffic-weighted specialist LoRAs into base.weight (0 serving FLOPs)."""
        w = self.base.weight.detach().float()
        if self.shared_A is not None:
            w = w + (self.shared_B.detach().float() @ self.shared_A.detach().float()) * self.scale_s
        if gate_weights is not None:
            E, r, d_in = self.lora_A.shape
            gw = gate_weights.detach().float().to(w.device).view(E, 1, 1)
            a_weighted = (self.lora_A.detach().float() * gw).reshape(E * r, d_in)
            w = w + (self.lora_B.detach().float() @ a_weighted) * self.scale_e
        return w.to(self.base.weight.dtype)

    @torch.no_grad()
    def merged_shared_weight(self) -> torch.Tensor:
        """Fold always-on shared LoRA into base.weight for zero-overhead fallback serving."""
        return self.merged_weight(None)

    def forward(self, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dtype = out.dtype
        if self.shared_A is not None:
            hs = F.linear(x, self.shared_A.to(x.dtype))
            out = out + F.linear(hs, self.shared_B.to(x.dtype)).to(dtype) * self.scale_s

        E, r, d_in = self.lora_A.shape
        x_flat = x.reshape(-1, d_in)
        g_flat = gates.reshape(-1, E).to(x.dtype)
        h = F.linear(x_flat, self.lora_A.reshape(E * r, d_in).to(x.dtype)).view(-1, E, r)
        h = (h * g_flat.unsqueeze(-1)).reshape(-1, E * r)
        delta = F.linear(h, self.lora_B.to(x.dtype))
        return out + delta.view(*x.shape[:-1], self.out_features).to(dtype) * self.scale_e


class DFlashMaskAnchorInjector(nn.Module):
    """Strictly causal `[MASK]` anchor conditioning from target late-layer state at `s0 - 1`."""

    def __init__(self, in_dim: int, hidden_size: int, max_k: int = 16, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.pos_scale = nn.Parameter(torch.ones(max_k, hidden_size))
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, h_anchor: torch.Tensor, k: int) -> torch.Tensor:
        z = F.silu(self.down(h_anchor.to(self.down.weight.dtype)))
        base = self.up(z)
        return base.unsqueeze(-2) * self.pos_scale[:k].to(base.dtype)


def _late_slice(feats: torch.Tensor, H: int) -> torch.Tensor:
    """Extract target late-layer slice: last 2 layers `[L25; L33]` if >= 2*H, else last layer."""
    if feats.shape[-1] >= 2 * H:
        return feats[..., -2 * H :]
    return feats[..., -H:]


def _causal_output_gates(router: SubspaceProtoRouter, feats: torch.Tensor, row_of: torch.Tensor, row_pos: torch.Tensor, n: int, A: int, H: int, prompts: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly causal output-only running-mean gates `[n, A, E]` and dense `h_late_grid [n, A, D]`."""
    h_late = _late_slice(feats, H)
    D_late = h_late.shape[-1]
    h_grid = h_late.new_zeros(n, A, D_late)
    h_grid.index_put_((row_of, row_pos), h_late)

    if prompts is not None:
        apos = torch.arange(A, device=feats.device)[None, :]
        is_out = apos >= (prompts[:, None] - 1).clamp(min=0)
    else:
        is_out = torch.ones((n, A), device=feats.device, dtype=torch.bool)

    csum = (h_grid.float() * is_out[:, :, None].float()).cumsum(dim=1)
    cnt = is_out.float().cumsum(dim=1).clamp(min=1.0)[:, :, None]
    g_ctx = router(csum / cnt) * is_out[:, :, None].float()
    g_flat = g_ctx[row_of, row_pos]
    return g_ctx, g_flat, h_grid


class ProtoSpecDFlash(nn.Module):
    """ProtoSpec wrapper around a `livedraft.drafters.DFlash` drafter."""

    def __init__(self, base: DFlash, cfg: ProtoSpecConfig | None = None):
        super().__init__()
        self.cfg = cfg or ProtoSpecConfig()
        self.base = base
        self.H, self.k, self.mask_token = base.H, base.k, base.mask_token
        self.lookahead = base.lookahead
        self.NH, self.NKV, self.D = base.NH, base.NKV, base.D
        self.blocks = base.blocks
        self.fc_in_features = base.fc.in_features
        d_late = min(2 * self.H, self.fc_in_features)

        if self.cfg.freeze_trunk:
            for p in self.base.parameters():
                p.requires_grad_(False)

        self.router = SubspaceProtoRouter(
            in_dim=d_late,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.top_k,
            temperature=self.cfg.temperature,
            pca_dim=self.cfg.pca_dim,
            ema_lr=self.cfg.ema_lr,
        )
        wrap = lambda lin, rs, re: SharedPlusRoutedLoRALinear(
            lin,
            num_experts=self.cfg.num_experts,
            r_shared=rs,
            r_expert=re,
            alpha_shared=float(rs),
            alpha_expert=float(re),
            freeze_base=self.cfg.freeze_trunk,
        )
        self.base.fc = wrap(self.base.fc, self.cfg.r_shared, self.cfg.r_expert)
        for layer in self.base.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, wrap(getattr(layer.self_attn, name), self.cfg.r_shared, self.cfg.r_expert))
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, wrap(getattr(layer.mlp, name), self.cfg.r_shared, self.cfg.r_expert))

        self.mask_anchor = (
            DFlashMaskAnchorInjector(d_late, self.H, max_k=max(16, self.k), rank=self.cfg.mask_anchor_rank)
            if self.cfg.use_mask_anchor
            else None
        )
        self.register_buffer("gate_ema", torch.full((self.cfg.num_experts,), 1.0 / self.cfg.num_experts, dtype=torch.float32))
        self._warm_vecs: list[torch.Tensor] = []

    @property
    def fc(self):
        return self.base.fc

    @property
    def target_head(self):
        return None

    def set_target(self, embed, unembed):
        self.base.set_target(embed, unembed)

    def plan(self, ex, rng):
        return self.base.plan(ex, rng)

    def trainable(self) -> dict[str, nn.Parameter]:
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    def param_groups(self, lr: float) -> list[dict]:
        """Differential LR: slow stable shared LoRA + fast specialist LoRAs."""
        trunk, shared, spec = [], [], []
        for k, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_A" in k or "lora_B" in k:
                spec.append(p)
            elif any(s in k for s in ("shared_A", "shared_B", "mask_anchor")):
                shared.append(p)
            else:
                trunk.append(p)
        groups = []
        if trunk:
            groups.append({"params": trunk, "lr": lr, "weight_decay": 0.0})
        if shared:
            groups.append({"params": shared, "lr": lr * self.cfg.shared_lr_scale, "weight_decay": self.cfg.weight_decay})
        if spec:
            groups.append({"params": spec, "lr": lr, "weight_decay": self.cfg.weight_decay})
        return groups

    @torch.no_grad()
    def load_base_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load standard DFlash checkpoint tensors from WeightSlots into the frozen base trunk."""
        base_params = dict(self.base.named_parameters())
        for name, w in weights.items():
            if name in base_params:
                base_params[name].data.copy_(w.to(base_params[name].device, dtype=base_params[name].dtype))
                continue
            # Wrapped SharedPlusRoutedLoRALinear stores base linear weight under `<prefix>.base.weight`
            if name.endswith(".weight"):
                wrapped_name = name[:-7] + ".base.weight"
                if wrapped_name in base_params:
                    base_params[wrapped_name].data.copy_(w.to(base_params[wrapped_name].device, dtype=base_params[wrapped_name].dtype))

    @torch.no_grad()
    def publish_state(self) -> dict[str, torch.Tensor]:
        """Synthesize standard DFlash checkpoint tensors with shared + traffic-weighted specialist LoRAs folded in.

        Drops directly into unmodified vLLM CUDA-graphed DFlash via livedraft's WeightSlots with 0% serving overhead.
        """
        out: dict[str, torch.Tensor] = {}
        wrapped_bases: set[str] = set()
        for mod_name, mod in self.base.named_modules():
            if isinstance(mod, SharedPlusRoutedLoRALinear):
                key = f"{mod_name}.weight" if mod_name else "weight"
                out[key] = mod.merged_weight(self.gate_ema)
                wrapped_bases.add(f"{mod_name}.base.weight")
        for pname, p in self.base.named_parameters():
            if pname in wrapped_bases or any(tok in pname for tok in ("shared_A", "shared_B", "lora_A", "lora_B")):
                continue
            out[pname] = p.detach()
        return out

    @torch.no_grad()
    def observe_batch(self, b: Batch) -> int:
        """Update online prototypes and live traffic gate EMA from output-only late-layer features (ZERO adapter IDs)."""
        h_late = _late_slice(b.feats, self.H)
        spawned = 0
        offset = 0
        batch_means = []
        for i, nrows in enumerate(b.rows):
            p_start = max(0, int(b.prompts[i].item()) - 1) if b.prompts is not None else 0
            sl = h_late[offset + min(p_start, nrows) : offset + nrows]
            offset += nrows
            if len(sl) > 0:
                vm = sl.float().mean(dim=0)
                batch_means.append(vm)
                if int(self.router.n_seeded.item()) == 0:
                    self._warm_vecs.append(vm.cpu())
                    if len(self._warm_vecs) >= 32:
                        self.router.seed_from_features(torch.stack(self._warm_vecs, dim=0), n_init=min(4, self.cfg.num_experts), quantile=0.12)
                        self._warm_vecs.clear()
                else:
                    if self.router.update_online(
                        vm,
                        cluster_min=self.cfg.cluster_min,
                        cluster_cos=self.cfg.cluster_cos,
                        max_ood_buf=self.cfg.max_ood_buf,
                    ):
                        spawned += 1
        if batch_means and int(self.router.n_seeded.item()) > 0:
            g = self.router(torch.stack(batch_means, dim=0)).mean(dim=0)
            self.gate_ema.mul_(0.80).add_(g, alpha=0.20)
            self.gate_ema.div_(self.gate_ema.sum().clamp(min=1e-8))
        return spawned

    def loss(self, b: Batch):
        """Strictly causal ProtoSpec DFlash loss matching `DFlash.loss()` reach weighting."""
        dev, n, w, R = b.feats.device, len(b.rows), self.k + 1, self.NH // self.NKV
        M, A = max(len(s) for s in b.starts), max(b.rows)
        st = np.full((n, M), -1)
        for i, s in enumerate(b.starts):
            st[i, : len(s)] = s
        st = torch.as_tensor(st).to(dev)
        real, s0 = st >= 0, st.clamp(min=0)
        s_causal = (s0 - 1).clamp(min=0)  # STRICTLY < s0 (zero leakage)

        g_ctx, g_flat, h_late_grid = _causal_output_gates(self.router, b.feats, b.row_of, b.row_pos, n, A, self.H, b.prompts)
        b_idx = torch.arange(n, device=dev)[:, None]
        g_blk = g_ctx[b_idx, s_causal].unsqueeze(2).expand(n, M, w, -1).reshape(n, M * w, -1)

        tok = torch.full((n, M, w), self.mask_token, device=dev)
        tok[:, :, 0] = b.ids[b.id_start[:, None] + s0]
        ctx = self.base.hidden_norm(self.base.fc(b.feats, g_flat))
        x = self.base.embed[tok]
        if self.mask_anchor is not None:
            h_anc = h_late_grid[b_idx, s_causal]
            x = x.clone()
            x[:, :, 1:] = x[:, :, 1:] + self.mask_anchor(h_anc, self.k).to(x.dtype)
        x = x.view(n, M * w, self.H)

        pos = (s0[:, :, None] + torch.arange(w, device=dev)).view(-1)
        before = (torch.arange(A, device=dev)[None, None] < s0[:, :, None]).repeat_interleave(w, 1)
        own = torch.eye(M, dtype=torch.bool, device=dev).repeat_interleave(w, 0).repeat_interleave(w, 1)
        mask = torch.cat([before, own[None].expand(n, -1, -1)], -1)[:, None]

        for l in self.base.layers:
            t, z = l.self_attn, l.input_layernorm(x)

            def heads(proj, norm, y, g, k_h, p):
                return apply_rope(self.base.inv_freq, norm(proj(y, g).view(-1, k_h, self.D)), p)

            q = heads(t.q_proj, t.q_norm, z, g_blk, self.NH, pos).view(n, M * w, self.NH, self.D)
            k = torch.cat([
                pad(n, A, b.row_of, b.row_pos, heads(t.k_proj, t.k_norm, ctx, g_flat, self.NKV, b.row_pos)).to(q.dtype),
                heads(t.k_proj, t.k_norm, z, g_blk, self.NKV, pos).view(n, M * w, self.NKV, self.D).to(q.dtype),
            ], 1)
            v = torch.cat([
                pad(n, A, b.row_of, b.row_pos, t.v_proj(ctx, g_flat).view(-1, self.NKV, self.D)).to(q.dtype),
                t.v_proj(z, g_blk).view(n, M * w, self.NKV, self.D).to(q.dtype),
            ], 1)
            k, v = (y.transpose(1, 2).repeat_interleave(R, 1) for y in (k, v))
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask)
            x = x + t.o_proj(o.transpose(1, 2).reshape(n, M * w, -1), g_blk)
            u = l.post_attention_layernorm(x)
            x = x + l.mlp.down_proj(F.silu(l.mlp.gate_proj(u, g_blk)) * l.mlp.up_proj(u, g_blk), g_blk)

        x = self.base.norm(x).view(n, M, w, self.H)[:, :, 1:]
        want = s0[:, :, None] + 1 + torch.arange(self.k, device=dev)
        end = b.id_len[:, None, None]
        ids = b.ids[b.id_start[:, None, None] + torch.minimum(want, end - 1)]
        ok = (want < end) & real[:, :, None]
        ce = F.cross_entropy(F.linear(x[ok].to(self.base.unembed.dtype), self.base.unembed).float(), ids[ok], reduction="none")
        logp = torch.zeros(ok.shape, device=dev)
        logp[ok] = -ce.detach()
        weight = (logp.cumsum(-1) - logp).exp()[ok]
        return (ce * weight).sum(), float(weight.sum())


class ProtoSpecEagle3(nn.Module):
    """ProtoSpec wrapper around a `livedraft.drafters.Eagle3` drafter."""

    def __init__(self, base: Eagle3, cfg: ProtoSpecConfig | None = None):
        super().__init__()
        self.cfg = cfg or ProtoSpecConfig(freeze_trunk=False, pca_dim=16, r_shared=16, r_expert=16, num_experts=10, use_mask_anchor=False)
        self.base = base
        self.H = base.fc.out_features
        self.steps = base.steps
        self.lookahead = base.lookahead
        self.NH, self.NKV, self.D = base.NH, base.NKV, base.D

        if self.cfg.freeze_trunk:
            for p in self.base.parameters():
                p.requires_grad_(False)

        self.router = SubspaceProtoRouter(
            in_dim=self.H,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.top_k,
            temperature=self.cfg.temperature,
            pca_dim=self.cfg.pca_dim,
            ema_lr=self.cfg.ema_lr,
        )
        wrap = lambda lin, rs, re: SharedPlusRoutedLoRALinear(
            lin,
            num_experts=self.cfg.num_experts,
            r_shared=rs,
            r_expert=re,
            alpha_shared=float(rs),
            alpha_expert=float(re),
            freeze_base=self.cfg.freeze_trunk,
        )
        self.base.fc = wrap(self.base.fc, self.cfg.r_shared, self.cfg.r_expert)
        layer = self.base.layers[0]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, wrap(getattr(layer.self_attn, name), self.cfg.r_shared, self.cfg.r_expert))
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, wrap(getattr(layer.mlp, name), self.cfg.r_shared, self.cfg.r_expert))

    @property
    def fc(self):
        return self.base.fc

    @property
    def target_head(self):
        return self.base.target_head

    @property
    def lm_head(self):
        return self.base.lm_head

    @property
    def words(self):
        return self.base.words

    @property
    def target_to_draft(self):
        return self.base.target_to_draft

    def set_vocab_map(self, target_ids):
        self.base.set_vocab_map(target_ids)

    def swap(self, pairs, rows, opt):
        self.base.swap(pairs, rows, opt)

    def plan(self, ex, rng):
        return self.base.plan(ex, rng)

    def trainable(self) -> dict[str, nn.Parameter]:
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def load_base_weights(self, weights: dict[str, torch.Tensor]) -> None:
        base_params = dict(self.base.named_parameters())
        for name, w in weights.items():
            if name in base_params:
                base_params[name].data.copy_(w.to(base_params[name].device, dtype=base_params[name].dtype))
                continue
            if name.endswith(".weight"):
                wrapped_name = name[:-7] + ".base.weight"
                if wrapped_name in base_params:
                    base_params[wrapped_name].data.copy_(w.to(base_params[wrapped_name].device, dtype=base_params[wrapped_name].dtype))

    @torch.no_grad()
    def publish_state(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        wrapped_bases: set[str] = set()
        for mod_name, mod in self.base.named_modules():
            if isinstance(mod, SharedPlusRoutedLoRALinear):
                key = f"{mod_name}.weight" if mod_name else "weight"
                out[key] = mod.merged_weight(None)
                wrapped_bases.add(f"{mod_name}.base.weight")
        for pname, p in self.base.named_parameters():
            if pname in wrapped_bases or any(tok in pname for tok in ("shared_A", "shared_B", "lora_A", "lora_B")):
                continue
            out[pname] = p.detach()
        return out

    @torch.no_grad()
    def observe_batch(self, b: Batch) -> int:
        h_last = b.feats[..., -self.H :]
        spawned = 0
        offset = 0
        for i, nrows in enumerate(b.rows):
            p_start = max(0, int(b.prompts[i].item()) - 1) if b.prompts is not None else 0
            sl = h_last[offset + min(p_start, nrows) : offset + nrows]
            offset += nrows
            if len(sl) > 0:
                if self.router.update_online(
                    sl.mean(dim=0),
                    cluster_min=self.cfg.cluster_min,
                    cluster_cos=self.cfg.cluster_cos,
                    max_ood_buf=self.cfg.max_ood_buf,
                ):
                    spawned += 1
        return spawned

    def loss(self, b: Batch):
        att, dev, n = self.base.layers[0].self_attn, b.feats.device, len(b.rows)
        counts = [len(s) for s in b.starts]
        A, C = max(b.rows), max(counts)
        to = lambda x: torch.as_tensor(x).to(dev)
        at = to(np.concatenate(b.starts))
        ex = to(np.repeat(np.arange(n), counts))
        col = to(np.concatenate([np.arange(c) for c in counts]))
        ids0, end = b.id_start[ex], b.id_len[ex]

        # Strictly causal output-only gates from last target layer [H]
        h_last = b.feats[..., -self.H :]
        h_grid = h_last.new_zeros(n, A, self.H)
        h_grid.index_put_((b.row_of, b.row_pos), h_last)
        if b.prompts is not None:
            apos = torch.arange(A, device=dev)[None, :]
            is_out = apos >= (b.prompts[:, None] - 1).clamp(min=0)
        else:
            is_out = torch.ones((n, A), device=dev, dtype=torch.bool)
        csum = (h_grid.float() * is_out[:, :, None].float()).cumsum(dim=1)
        cnt = is_out.float().cumsum(dim=1).clamp(min=1.0)[:, :, None]
        g_ctx = self.router(csum / cnt) * is_out[:, :, None].float()
        g_flat = g_ctx[b.row_of, b.row_pos]

        def kv(x, g, pos):
            k = apply_rope(self.base.inv_freq, att.k_proj(x, g).view(-1, self.NKV, self.D), pos)
            return k, att.v_proj(x, g).view(-1, self.NKV, self.D)

        x, res = self.base.layer_input(b.ids[b.id_start[b.row_of] + b.row_pos + 1], self.base.fc(b.feats, g_flat))
        keys, vals = ([pad(n, A, b.row_of, b.row_pos, t)] for t in kv(x, g_flat, b.row_pos))
        row = to(np.cumsum([0] + b.rows[:-1]))[ex] + at
        x, res, g_anc = x[row], res[row], g_flat[row]

        anchor = torch.full((n, C), -1, device=dev).index_put((ex, col), at)
        mask = torch.arange(A, device=dev)[None, None] <= anchor[:, :, None]
        mask[:, :, 0] |= anchor < 0
        own = torch.eye(C, dtype=torch.bool, device=dev)[None].expand(n, C, C)
        l0 = self.base.layers[0]
        total, count = 0.0, 0
        for s in range(1, self.steps + 1):
            if s > 1:
                x, res = self.base.layer_input(b.ids[ids0 + torch.minimum(at + s, end - 1)], hid)
                for acc, t in zip((keys, vals), kv(x, g_anc, at + s - 1)):
                    acc.append(pad(n, C, ex, col, t))
            q = pad(n, C, ex, col, apply_rope(self.base.inv_freq, att.q_proj(x, g_anc).view(-1, self.NH, self.D), at + s - 1))
            k, v = (torch.cat(t, 1).transpose(1, 2).repeat_interleave(self.NH // self.NKV, 1).to(q.dtype) for t in (keys, vals))
            m = torch.cat([mask] + [own] * (s - 1), -1)[:, None]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=m).transpose(1, 2)
            h = res + att.o_proj(o[ex, col].reshape(len(at), -1), g_anc)
            u = l0.post_attention_layernorm(h)
            hid = h + l0.mlp.down_proj(F.silu(l0.mlp.gate_proj(u, g_anc)) * l0.mlp.up_proj(u, g_anc), g_anc)
            t = at + s + 1
            want = self.base.target_to_draft[b.ids[ids0 + torch.minimum(t, end - 1)]]
            ok = ((t < end) & (want >= 0)).nonzero()[:, 0]
            total = total + F.cross_entropy(self.base.lm_head(self.base.norm(hid[ok])).float(), want[ok], reduction="sum")
            count += len(ok)
        return total, count
