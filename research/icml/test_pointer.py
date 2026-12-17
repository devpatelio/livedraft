"""Run on a GPU: python test_pointer.py [badfit.pt ...]. The pointer's log-probabilities must be those of a distribution, however large the bonus."""
import sys, torch, pointer as PT
torch.manual_seed(0); n, M, K, V = 32, 4, 7, 50


def case(bias):
    lp = torch.randn(n, K, V, device="cuda").mul(3).log_softmax(-1); tk = torch.randint(-1, V, (n, M, K), device="cuda"); sc = torch.rand(n, M, device="cuda"); kind = torch.arange(M, device="cuda")[None].expand(n, -1) >= 2
    l1, t1 = lp.max(-1); lpc = lp.gather(2, tk.clamp(min=0).transpose(1, 2)).transpose(1, 2); x, ok = PT.feats(l1, t1, lpc, sc, kind, tk); m = PT.Pointer().cuda(); m.f[-1].bias.data.fill_(bias)
    with torch.no_grad(): full = torch.stack([m.logp(x, ok, tk, lpc, lp[..., v], torch.full((n, K), v, device="cuda")) for v in range(V)], -1); pick = m.choose(x, ok, tk, l1, t1, lpc)
    return full, pick


def test_normalised():
    for b in (-2., 0., 3., 10., 100.):
        full, pick = case(b); s = full.exp().sum(-1); assert full.max() < 1e-3, (b, float(full.max())); assert (s - 1).abs().max() < 1e-2, (b, float(s.min()), float(s.max()))
        assert (full.gather(2, pick[..., None])[..., 0] >= full.max(-1).values - 1e-3).all(), b          # choose() takes the argmax of the same distribution


if __name__ == "__main__":
    test_normalised(); print("normalised: ok")
    for f in sys.argv[1:]:
        d = torch.load(f, map_location="cuda"); x = d["data"]; m, l = PT.fit(x, steps=1500, seed=2); print(f"{d['key']} at {d['req']}: loss was {d['loss']:.3f}, now {l:.3f}; accepted drafter {PT.alen(None, x, x['t1'], x['lp1']):.3f} pointer {PT.alen(m, x, x['t1'], x['lp1']):.3f}")
