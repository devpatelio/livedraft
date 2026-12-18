import importlib.util, torch
sp = importlib.util.spec_from_file_location("srv", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/recall.py"); srv = importlib.util.module_from_spec(sp); sp.loader.exec_module(srv)
f = torch.load("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/serve/ptr_d64_s0.pt", map_location="cpu", weights_only=True); cu = dict(device="cuda"); V, H, K, R = 151936, 4096, 7, 64
r = srv.FastRecall(f["mean"], f["basis"], f["pointer"], k=K, slots=R, length=10752, adapters=32, ways=32, buckets=4096, depth=7); r.compile(); n = R * (K + 1)
stores, slots = torch.randint(0, 24, (R,), **cu), torch.arange(R, **cu); starts = torch.arange(R + 1, **cu) * (K + 1); pos = (torch.arange(K + 1, **cu) + 500).repeat(R); tok = torch.randint(0, 2000, (n,), **cu); st = torch.randn(n, H, **cu).bfloat16(); rej = torch.randint(0, K + 1, (R,), **cu); smp = torch.randint(0, 2000, (R,), **cu); L = (torch.randn(R * K, V, **cu) * 3).bfloat16()
for _ in range(3): r.step(stores, slots, starts, tok, pos, st, rej, smp); r.select(L); r.finish(0, 1, 100)
torch.cuda.synchronize(); torch.cuda.set_sync_debug_mode("warn")
for name, fn in [("step", lambda: r.step(stores, slots, starts, tok, pos, st, rej, smp)), ("select", lambda: r.select(L)), ("finish", lambda: r.finish(0, 1, 100)),
                 ("stores tensor", lambda: torch.tensor([1, 2, 3] * 21, dtype=torch.long, pin_memory=True).to("cuda", non_blocking=True))]:
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); fn()
    print(f"{name}: {len(w)} synchronizing calls", flush=True)
    if name == "finish":
        import traceback
        torch.cuda.set_sync_debug_mode("error")
        for i in range(3):
            try: fn(); break
            except RuntimeError as e: traceback.print_exc(limit=-3); break
        torch.cuda.set_sync_debug_mode("warn")
