"""bench_recall.py <pointer.pt>: GPU and host time of each part of recall, per engine step, at 64 running requests with full stores."""
import importlib.util, sys, time, torch
sp = importlib.util.spec_from_file_location("srv", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/recall.py"); srv = importlib.util.module_from_spec(sp); sp.loader.exec_module(srv)
R, V, H = 64, 151936, 4096


def t(name, f, n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); a = time.perf_counter()
    for _ in range(n): f()
    b = time.perf_counter(); torch.cuda.synchronize(); c = time.perf_counter(); print(f"[bench] {name:34s} host {1e3 * (b - a) / n:6.3f} ms   total {1e3 * (c - a) / n:6.3f} ms", flush=True)


for K in (7, 3):
    r = srv.Recall.load(sys.argv[1], k=K, slots=R, length=10752, adapters=32, rows=65536); r.key.normal_(); r.tok.random_(0, 2000); n = R * (K + 1); cu = dict(device="cuda")
    stores, slots = torch.randint(0, 24, (R,), **cu), torch.arange(R, **cu); starts = torch.arange(R + 1, **cu) * (K + 1); pos = (torch.arange(K + 1, **cu) + 500).repeat(R); tok = torch.randint(0, 2000, (n,), **cu); st = torch.randn(n, H, **cu).bfloat16(); rej = torch.randint(0, K + 1, (R,), **cu); smp = torch.randint(0, 2000, (R,), **cu)
    L = (torch.randn(R * K, V, **cu) * 3).bfloat16(); print(f"[bench] k={K}"); key = r.encode(st)
    t("whole lookup step()", lambda: r.step(stores, slots, starts, tok, pos, st, rej, smp)); t("  encode keys", lambda: r.encode(st)); t("  gather token column", lambda: r.tok[stores, :-1, 0] == smp.int()[:, None]); t("  gather stores + bmm", lambda: torch.bmm(r.key[stores, :-1], key[:R][:, :, None]))
    s = torch.rand(R, 65536, **cu); t("  topk", lambda: s.topk(4, 1)); t("whole raise_logits()", lambda: r.raise_logits(L)); t("  float + logsumexp", lambda: L.float().logsumexp(-1)); t("  plain argmax (vLLM does this)", lambda: L.argmax(-1)); F32 = L.float(); t("  argmax float32", lambda: F32.argmax(-1)); t("finish()", lambda: r.finish(0, 1, 100))
