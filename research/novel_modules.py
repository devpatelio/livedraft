"""Novel Multi-LoRA Drafter Modules & Training Algorithms (Tracks 2, 3, 4).

Mechanistically grounded in Track 1 findings:
- Target late layers (L33 in EAGLE-3; L25+L33 in DFlash) carry ~100% of tenant identity
  (96.5% seq probe accuracy; 8 dims capture 78.5% of 24-adapter centroid variance).
- Standard multi-LoRA CE training collapses EAGLE-3 internal tenant Fisher ratio by 58%
  (0.616 -> 0.257), worsens under own-draft exposure bias (0.306 -> 0.257), and puts 82%
  of its 131M-param lm_head update into rank-1 common-mode negative drift.
- DFlash attention heads exhibit 7x tenant specialization (r=+0.58 with ctx attention mass),
  and freezing the 1.05B trunk with feature-routed low-rank experts cuts trainable params 20-50x.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureRouter(nn.Module):
    """Zero-ID router mapping target late-layer hidden states -> soft expert weights [..., E]."""

    def __init__(self, in_dim: int, num_experts: int, temp: float = 1.0, hidden_dim: int = 128):
        super().__init__()
        self.num_experts = num_experts
        self.temp = temp
        self.norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim, bias=True),
                nn.SiLU(),
                nn.Linear(hidden_dim, num_experts, bias=True),
            )
            nn.init.normal_(self.net[0].weight, std=0.02)
            nn.init.zeros_(self.net[0].bias)
            nn.init.normal_(self.net[2].weight, std=0.02)
            nn.init.zeros_(self.net[2].bias)
        else:
            self.net = nn.Linear(in_dim, num_experts, bias=True)
            nn.init.normal_(self.net.weight, std=0.02)
            nn.init.zeros_(self.net.bias)

    def forward(self, h_late: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (gates [..., E], load_balance_loss scalar)."""
        logits = self.net(self.norm(h_late.float())) / self.temp
        gates = F.softmax(logits, dim=-1)
        # Mild Switch-style load balancing: encourage mean gate across tokens/batch to stay near 1/E
        mean_g = gates.reshape(-1, self.num_experts).mean(0)
        bal_loss = self.num_experts * (mean_g * mean_g).sum() - 1.0
        return gates, bal_loss


class FeatureRoutedLoRALinear(nn.Module):
    """Wraps a frozen (or slow-moving) nn.Linear with E feature-routed low-rank experts.

    Computed in ONE fused down-projection + elementwise gate + ONE fused up-projection:
    zero scatter/gather, 100% CUDA-graph compatible, exact zero-init at step 0.
    """

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 8,
        rank: int = 16,
        alpha: float = 32.0,
        freeze_base: bool = True,
        head_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        self.base = base
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.num_experts = num_experts
        self.rank = rank
        self.scale = alpha / rank

        # Stacked A: [E * r, in_features], B: [out_features, E * r]
        self.lora_A = nn.Parameter(torch.empty(num_experts * rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, num_experts * rank))
        # Distinct random orthogonal-ish init per expert so experts specialize immediately
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if head_mask is not None:
            self.register_buffer("head_mask", head_mask)
        else:
            self.head_mask = None

    def forward(self, x: torch.Tensor, gates: torch.Tensor | None = None) -> torch.Tensor:
        """x: [..., in_features]; gates: [..., E] (broadcastable to x.shape[:-1])."""
        y = self.base(x)
        if gates is None:
            return y
        # Cast A/B to x.dtype under autocast for speed
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        u = F.linear(x, a)  # [..., E * r]
        u = u.view(*x.shape[:-1], self.num_experts, self.rank)
        g = gates.to(x.dtype).unsqueeze(-1)
        u = (u * g).reshape(*x.shape[:-1], self.num_experts * self.rank)
        dy = F.linear(u, b) * self.scale
        if self.head_mask is not None:
            dy = dy * self.head_mask.to(dy.dtype)
        return y + dy


class EagleAnchorInjector(nn.Module):
    """Zero-init gated projection of anchor layer-33 state injected into EAGLE-3 rollout steps s>=2."""

    def __init__(self, hidden_size: int = 4096, rank: int = 64, max_steps: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.step_scale = nn.Parameter(torch.ones(max_steps))
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def project(self, h33_anchor: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.down(self.norm(h33_anchor.float()).to(self.down.weight.dtype)))
        return self.up(z)

    def inject(self, hid: torch.Tensor, z_anchor: torch.Tensor, step_idx: int) -> torch.Tensor:
        s = self.step_scale[min(step_idx, len(self.step_scale) - 1)]
        return hid + (s * z_anchor).to(hid.dtype)


class DFlashMaskAnchorInjector(nn.Module):
    """Zero-init per-mask-position conditioning from anchor late layers [L25; L33] for DFlash."""

    def __init__(self, late_dim: int = 8192, hidden_size: int = 4096, rank: int = 128, max_k: int = 15):
        super().__init__()
        self.norm = nn.LayerNorm(late_dim, elementwise_affine=False)
        self.down = nn.Linear(late_dim, rank, bias=False)
        # Position-specific up-projections for offsets 1..max_k
        self.up = nn.Parameter(torch.zeros(max_k, rank, hidden_size))
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))

    def forward(self, h_late_anchor: torch.Tensor, k: int) -> torch.Tensor:
        """h_late_anchor: [B, M, late_dim] -> returns [B, M, k, H] residual for mask tokens 1..k."""
        z = F.silu(self.down(self.norm(h_late_anchor.float()).to(self.down.weight.dtype)))  # [B, M, r]
        return torch.einsum("bmr,krh->bmkh", z, self.up[:k].to(z.dtype))


def debias_lm_head_grad(lm_head_weight: nn.Parameter) -> None:
    """Project out the rank-1 row-mean shift from EAGLE-3 lm_head gradients.

    Track 1b found 82% of lm_head delta energy (55% pure col-mean) is common-mode negative
    repulsion on inactive tokens; softmax is shift-invariant across rows, so removing the
    row-mean eliminates catastrophic drift on rare/unseen-language rows at zero logit cost.
    """
    g = lm_head_weight.grad
    if g is not None and g.ndim == 2:
        g.sub_(g.mean(dim=0, keepdim=True))


def top1_margin_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float = 1.0, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable greedy-acceptance boundary loss: push target logit above best rival logit.

    Focuses gradient on positions where the drafter is actually wrong or near-tie (directly
    targeting 0-1 greedy speculative acceptance rather than already-confident CE calibration).
    """
    # logits: [N, V] float32, targets: [N] long
    n = logits.shape[0]
    if n == 0:
        return logits.new_tensor(0.0)
    idx = torch.arange(n, device=logits.device)
    y_logit = logits[idx, targets]
    # Top-2 logits to find best rival without modifying logits in-place
    top2_val, top2_idx = logits.topk(2, dim=-1)
    rival = torch.where(top2_idx[:, 0] == targets, top2_val[:, 1], top2_val[:, 0])
    # Softplus margin loss, active mainly on mistakes / narrow margins
    ml = F.softplus(rival - y_logit + margin)
    if weight is not None:
        return (ml * weight).sum() / (weight.sum() + 1e-8)
    return ml.mean()


def apply_agem_projection(
    g_fresh: list[torch.Tensor | None],
    g_replay: list[torch.Tensor | None],
    fresh_weight: float = 0.5,
) -> tuple[list[torch.Tensor | None], float]:
    """A-GEM / PCGrad conflict projection between fresh-traffic and fleet-replay gradients.

    Whenever <g_fresh, g_replay> < 0, projects out the component of g_fresh that increases
    loss on the fleet replay anchor. Returns (combined_grads, cosine_similarity).
    """
    dot = 0.0
    n_f = 0.0
    n_r = 0.0
    for gf, gr in zip(g_fresh, g_replay):
        if gf is not None and gr is not None:
            dot += float((gf.float() * gr.float()).sum().item())
            n_f += float((gf.float() * gf.float()).sum().item())
            n_r += float((gr.float() * gr.float()).sum().item())
    cos = dot / (math.sqrt(n_f * n_r) + 1e-12)
    proj_coeff = (dot / (n_r + 1e-12)) if dot < 0.0 else 0.0

    out = []
    rw = 1.0 - fresh_weight
    for gf, gr in zip(g_fresh, g_replay):
        if gf is None and gr is None:
            out.append(None)
        elif gf is None:
            out.append(gr * rw)
        elif gr is None:
            out.append(gf * fresh_weight)
        else:
            gf_eff = gf - proj_coeff * gr if proj_coeff < 0.0 else gf
            out.append(fresh_weight * gf_eff + rw * gr)
    return out, cos


class BanditReplay:
    """Multi-LoRA replay sampler balancing rare-adapter protection with learning-progress focus.

    Maintains an EMA of per-adapter loss and recent loss-improvement velocity. Half of replay
    probability mass is uniform across all seen adapters (protecting rare adapters like Remora);
    the other half prioritizes adapters with high active loss / learnable headroom.
    """

    def __init__(self, seed: int = 0, uniform_floor: float = 0.5, ema_decay: float = 0.85):
        self.rng = random.Random(seed)
        self.uniform_floor = uniform_floor
        self.ema_decay = ema_decay
        self.by: dict[object, list] = defaultdict(list)
        self.loss_ema: dict[object, float] = {}
        self.loss_prev: dict[object, float] = {}

    def add(self, adapter, item) -> None:
        self.by[adapter].append(item)

    def observe(self, adapter, loss_val: float) -> None:
        if adapter not in self.loss_ema:
            self.loss_ema[adapter] = loss_val
            self.loss_prev[adapter] = loss_val
        else:
            self.loss_prev[adapter] = self.loss_ema[adapter]
            self.loss_ema[adapter] = self.ema_decay * self.loss_ema[adapter] + (1.0 - self.ema_decay) * loss_val

    def sample(self, k: int) -> list:
        keys = [a for a, v in self.by.items() if v]
        if not keys:
            return []
        n = len(keys)
        # Score = positive loss level + 2x positive improvement velocity (learnable headroom)
        raw = []
        for a in keys:
            cur = self.loss_ema.get(a, 1.5)
            imp = max(0.0, self.loss_prev.get(a, cur) - cur)
            raw.append(max(0.05, cur + 3.0 * imp))
        tot = sum(raw)
        probs = [self.uniform_floor / n + (1.0 - self.uniform_floor) * (r / tot) for r in raw]
        chosen = self.rng.choices(keys, weights=probs, k=k)
        return [self.rng.choice(self.by[a]) for a in chosen]


class SubspaceProtoRouter(nn.Module):
    """Zero-ID Unsupervised Online Spherical Prototype Router in Target Late-Layer Space.

    Translates Track 1's mechanistic finding directly into routing:
      - At Layer 33 (EAGLE-3) / Layers 25+33 (DFlash), adapter & regime centroids already
        live in a clean 8-dim low-rank manifold (96.5% unsupervised separability) BEFORE
        any drafter training begins.
      - Instead of a randomly-initialized softmax router (which suffers chicken-and-egg
        deadlock with zero-init LoRA and blurs all experts together), we discover and track
        E unit-normalized prototypes online via farthest-point seeding + spherical EMA
        on centered causal prefix means, and apply sharp Top-k gating (zero cross-talk!).
    """

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 10,
        top_k: int = 2,
        temperature: float = 0.05,
        ema_lr: float = 0.01,
        pca_dim: int = 0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.temperature = temperature
        self.ema_lr = ema_lr
        self.pca_dim = pca_dim
        proj_dim = pca_dim if pca_dim > 0 else in_dim
        self.register_buffer("global_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("pca_proj", torch.zeros(proj_dim, in_dim, dtype=torch.float32) if pca_dim > 0 else torch.empty(0))
        self.register_buffer("prototypes", torch.zeros(num_experts, proj_dim, dtype=torch.float32))
        self.register_buffer("n_seeded", torch.zeros((), dtype=torch.long))
        self.register_buffer("n_seen", torch.zeros((), dtype=torch.long))
        self._ood_buf: list[torch.Tensor] = []

    def _project(self, h_centered: torch.Tensor) -> torch.Tensor:
        if self.pca_dim > 0:
            return F.normalize(h_centered @ self.pca_proj.T, dim=-1)
        return F.normalize(h_centered, dim=-1)

    @torch.no_grad()
    def seed_from_features(self, seq_means: torch.Tensor) -> None:
        """One-shot unsupervised PCA-subspace + farthest-point + spherical k-means seeding on raw
        unlabeled sequence output means [N, D] (zero adapter IDs!)."""
        x = seq_means.float().to(self.global_mean.device)
        mu = x.mean(dim=0)
        self.global_mean.copy_(mu)
        xc_raw = x - mu
        if self.pca_dim > 0:
            _, _, Vh = torch.linalg.svd(xc_raw, full_matrices=False)
            self.pca_proj.copy_(Vh[: self.pca_dim])
            xc = F.normalize(xc_raw @ self.pca_proj.T, dim=-1)
        else:
            xc = F.normalize(xc_raw, dim=-1)
        n, pd = xc.shape
        protos = torch.zeros(self.num_experts, pd, device=xc.device, dtype=torch.float32)
        first = int(xc_raw.norm(dim=-1).argmax().item())
        protos[0] = xc[first]
        min_dist = 1.0 - (xc @ protos[0])
        for e in range(1, self.num_experts):
            idx = int(min_dist.argmax().item())
            protos[e] = xc[idx]
            min_dist = torch.minimum(min_dist, 1.0 - (xc @ protos[e]))
        for _ in range(20):
            assign = (xc @ protos.T).argmax(dim=-1)
            for e in range(self.num_experts):
                mask = assign == e
                if mask.any():
                    protos[e] = F.normalize(xc[mask].mean(dim=0), dim=-1)
        self.prototypes.copy_(protos)
        self.n_seeded.fill_(self.num_experts)
        self.n_seen.fill_(n)

    @torch.no_grad()
    def update_online(
        self,
        seq_mean: torch.Tensor,
        spawn_thresh: float = 0.68,
        cluster_min: int = 1,
        cluster_cos: float = 0.45,
        max_ood_buf: int = 48,
    ) -> bool:
        """Online unsupervised prototype update + Cluster-Confirmed OOD Auto-Spawning.

        When `cluster_min > 1` (recommended: 6), out-of-distribution vectors (`max_cos < spawn_thresh`)
        accumulate in a small ring buffer and only spawn a new specialist prototype once a coherent
        cluster of `>= cluster_min` OOD vectors (pairwise cos >= `cluster_cos`) forms — completely
        eliminating noisy outlier spawns while auto-discovering new traffic regimes in ~5 requests!
        Returns True if a new prototype slot was spawned.
        """
        v = seq_mean.detach().float().to(self.global_mean.device)
        if v.ndim > 1:
            v = v.mean(dim=0)
        cnt = int(self.n_seen.item())
        if cnt == 0:
            self.global_mean.copy_(v)
            self.n_seen.add_(1)
            return False
        # Gentle global_mean EMA only when cluster_min == 1; freeze global_mean anchor once initialized in OOD mode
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

        if ns < self.num_experts and mx < spawn_thresh:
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
                    if float((self.prototypes[:ns] @ new_p).max().item()) < spawn_thresh + 0.08:
                        self.prototypes[ns].copy_(new_p)
                        self.n_seeded.add_(1)
                        keep = (~mask).tolist()
                        self._ood_buf = [self._ood_buf[i] for i, k in enumerate(keep) if k]
                        return True
            return False

        # Gentle EMA update of winning prototype ONLY on confident in-distribution matches
        if cluster_min <= 1 or mx >= spawn_thresh:
            lr_ema = 0.01 if cluster_min > 1 else self.ema_lr
            updated = F.normalize((1.0 - lr_ema) * self.prototypes[win] + lr_ema * vc, dim=-1)
            self.prototypes[win].copy_(updated)
        return False

    def forward(self, h_late: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h_late: [..., in_dim] -> sharp Top-k sparse gates [..., E], zero aux loss."""
        ns = int(self.n_seeded.item())
        if ns == 0:
            gates = torch.full(h_late.shape[:-1] + (self.num_experts,), 1.0 / self.num_experts, device=h_late.device, dtype=torch.float32)
            return gates, h_late.new_tensor(0.0, dtype=torch.float32)
        hc = self._project(h_late.float() - self.global_mean)
        sim = hc @ self.prototypes.T  # [..., E]
        if ns < self.num_experts:
            sim[..., ns:] = -1e9
        k = min(self.top_k, ns)
        topv, topi = sim.float().topk(k, dim=-1)
        topw = F.softmax(topv / self.temperature, dim=-1)
        gates = torch.zeros_like(sim, dtype=torch.float32)
        gates.scatter_(-1, topi, topw)
        return gates, h_late.new_tensor(0.0, dtype=torch.float32)


class SharedPlusRoutedLoRALinear(nn.Module):
    """DeepSeek-MoE-style Always-On Shared LoRA + Sparse Feature-Routed Specialist LoRA Experts.

    - Shared LoRA (rank r_shared) captures universal cross-adapter speculative adaptation (and
      can be folded into base.weight at serving time for 0 FLOPs!).
    - E Routed Specialist LoRAs (rank r_expert) receive sparse Top-k gates from SubspaceProtoRouter
      so incompatible adapters (Chinese, French, Pirate, Remora, Math, Code) NEVER overwrite
      each other's specialist weights.
    - Exact zero-init: both shared_B and lora_B start at 0 -> bit-for-bit identical at step 0.
    """

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 10,
        r_shared: int = 16,
        r_expert: int = 32,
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

    def forward(self, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dtype = out.dtype
        if self.shared_A is not None:
            hs = F.linear(x, self.shared_A.to(x.dtype))
            out = out + F.linear(hs, self.shared_B.to(x.dtype)).to(dtype) * self.scale_s

        E, r, d_in = self.lora_A.shape
        x_flat = x.reshape(-1, d_in)
        g_flat = gates.reshape(-1, E).to(x.dtype)
        # Single fused down-projection: [N, E*r] -> [N, E, r]
        h = F.linear(x_flat, self.lora_A.reshape(E * r, d_in).to(x.dtype)).view(-1, E, r)
        h = (h * g_flat.unsqueeze(-1)).reshape(-1, E * r)
        # Single fused up-projection: [N, d_out] (zero-copy view of lora_B!)
        delta = F.linear(h, self.lora_B.to(x.dtype))
        return out + delta.view(*x.shape[:-1], self.out_features).to(dtype) * self.scale_e

