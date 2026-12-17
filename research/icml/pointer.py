"""pointer.py: a small learned pointer from a frozen drafter's output distribution to recalled continuations.

For draft position i the drafter gives log-probabilities; M stored continuations (recall_lib.Store.top) each name a token. An MLP on ~12 tenant-free
numbers (drafter confidence, probability of the recalled token, match score and kind, rank, position, agreement so far) gives each recalled token a
non-negative bonus on its log-probability; equal tokens add up. Only p(target) and p(recalled) are needed, so training never touches the vocabulary."""
import torch, torch.nn as nn, torch.nn.functional as F
NF = 12


def feats(lp1, t1, lpc, sc, kind, tk):
    """lp1, t1 [n, K]: drafter's best log-prob and token; lpc [n, M, K]: its log-prob of each recalled token; sc, kind [n, M]; tk [n, M, K]."""
    n, M, K = tk.shape; e = lambda x: x[:, None].expand(n, M, K); ok = tk >= 0; agree = (tk == t1[:, None]) & ok; run = agree.long().cumprod(2); before = F.pad(run, (1, 0))[..., :-1]
    conf = F.pad(lp1.cumsum(1), (1, 0))[:, :-1]; recp = F.pad(lpc.clamp(min=-12).cumsum(2), (1, 0))[..., :-1]; pos = torch.arange(K, device=tk.device).expand(n, M, K); votes = (tk[:, :, None] == tk[:, None]).float().sum(2) / M
    s = sc[..., None].expand(n, M, K); k = kind[..., None].expand(n, M, K).float(); x = torch.stack([e(lp1), lpc.clamp(min=-12) / 4, s * (1 - k), s * k, k, (s - sc.max(1).values[:, None, None]) * (1 - k), pos / K, agree.float(), before.float(), e(conf) / 4, recp / 8, votes], -1); return x * ok[..., None], ok


class Pointer(nn.Module):
    def __init__(s, h=64): super().__init__(); s.mu = nn.Parameter(torch.zeros(NF), False); s.sd = nn.Parameter(torch.ones(NF), False); s.f = nn.Sequential(nn.Linear(NF, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)); s.f[-1].bias.data.fill_(-2.)
    def bonus(s, x, ok, tk):
        """summed bonus of each recalled token [n, M, K] and whether it is the first recalled copy of that token"""
        b = F.softplus(s.f((x - s.mu) / s.sd)[..., 0]) * 4 * ok; M = tk.shape[1]; eq = (tk[:, :, None] == tk[:, None]) & ok[:, None]; tot = (b[:, None] * eq).sum(2).clamp(max=20.)      # capped here, so that the loss and the normaliser see the same bonus
        first = ~(eq & torch.ones(M, M, device=tk.device, dtype=torch.bool).tril(-1)[None, :, :, None]).any(2) & ok; return tot, first
    def logp(s, x, ok, tk, lpc, lpt, tg):
        """log-probability of the targets tg [n, K] after the bonus; lpt: the drafter's"""
        tot, first = s.bonus(x, ok, tk); z = torch.log1p((torch.expm1(tot) * lpc.exp() * first).sum(1)); hit = ((tk == tg[:, None]) & first) * tot; return lpt + hit.sum(1) - z
    @torch.no_grad()
    def choose(s, x, ok, tk, lp1, t1, lpc):
        tot, first = s.bonus(x, ok, tk); v, i = (lpc + tot).masked_fill(~ok, -1e9).max(1); return torch.where(v > lp1, tk.gather(1, i[:, None])[:, 0], t1)


def fit(data, steps=3000, bs=4096, lr=2e-3, seed=0, gamma=4., clip=None):
    """data: dict of tensors x, ok, tk, lpc, lpt, tg (rows are block anchors, kept on the GPU)"""
    torch.manual_seed(seed); m = Pointer().cuda(); f = data["x"][data["ok"]]; m.mu.data, m.sd.data = f.mean(0), f.std(0) + 1e-3; opt = torch.optim.AdamW(m.f.parameters(), lr=lr, weight_decay=1e-3); n = len(data["tg"]); K = data["tg"].shape[1]; w = torch.exp(-torch.arange(K, device="cuda") / gamma)
    for i in range(steps):
        for g in opt.param_groups: g["lr"] = lr * (1 - i / steps)
        q = torch.randint(n, (bs,), device="cuda"); d = {k: v[q] for k, v in data.items()}; ok = d["tg"] >= 0
        # weight each position by the chance that the drafter's own block is still alive there, so later positions count only when reachable
        l = -(m.logp(d["x"], d["ok"], d["tk"], d["lpc"], d["lpt"], d["tg"]) * ok * w).sum() / (ok * w).sum(); opt.zero_grad(); l.backward(); clip and torch.nn.utils.clip_grad_norm_(m.f.parameters(), clip); opt.step()
    return m, float(l.detach())


@torch.no_grad()
def alen(m, d, t1, lp1):
    """mean accepted draft length on held-out rows; m None: the drafter alone"""
    p = t1 if m is None else m.choose(d["x"], d["ok"], d["tk"], lp1, t1, d["lpc"]); return float(((p == d["tg"]) & (d["tg"] >= 0)).long().cumprod(1).sum(1).float().mean())
