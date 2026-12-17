"""ana_freeze.py: keep training vs stop after n requests (shared live LoRA, changing fleet), paired 95 % bootstrap over the requests after the stop."""
import json, numpy as np
Q = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"; rng = np.random.default_rng(0); L = lambda f: json.load(open(Q + f)); tau = lambda z: z[:, 0].sum() / z[:, 1].sum()
def cmp(x, y):
    w = rng.integers(0, len(x), (2000, len(x))); t = lambda z: z[:, 0][w].sum(1) / z[:, 1][w].sum(1); d = 100 * (t(x) / t(y) - 1); return f"{100 * (tau(x) / tau(y) - 1):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
for P in ("", "llama_"):
    for s in (0, 1, 2):
        O = L(P + f"fleetx/once_s{s}.json")["stream"]; V = L(P + f"lorafleet/shared_lr0.001_r32_s{s}.json"); arr = {}
        for i, z in enumerate(V["stream"]): arr.setdefault(z[1], i)          # first request of every adapter
        A = lambda x: np.array([z[4:6] for z in x], float); o, v = A(O), A(V["stream"])
        for n in (1200, 2400):
            F = L(P + f"lorafleet/shared_lr0.001_r32_s{s}_stop{n}.json")["stream"]; assert [z[:4] for z in F] == [z[:4] for z in O]; f = A(F); assert (f[:8] == v[:8]).all() and abs(tau(f[:n]) / tau(v[:n]) - 1) < 1e-3     # same run up to GPU rounding: pooled tau within 0.05 %
            idx = np.arange(len(F)); new = np.array([arr[z[1]] >= n for z in F]); r = idx >= n
            print(f"{P or 'qwen_'} s{s} stop {n}: after the stop, vs once: frozen {cmp(f[r], o[r])} live {cmp(v[r], o[r])} | live vs frozen: all {cmp(v[r], f[r])}; adapters seen before the stop {cmp(v[r & ~new], f[r & ~new])} n{(r & ~new).sum()}; adapters new after it {cmp(v[r & new], f[r & new])} n{(r & new).sum()}")
