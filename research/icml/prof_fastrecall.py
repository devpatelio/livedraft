import importlib.util, sys, time, torch
sp = importlib.util.spec_from_file_location("srv", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/recall.py"); srv = importlib.util.module_from_spec(sp); sp.loader.exec_module(srv)
f = torch.load("/mnt/work/dev_patel/lora_research/specdecode/probe/icml/serve/ptr_d64_s0.pt", map_location="cpu", weights_only=True); cu = dict(device="cuda"); V, H, K, R = 151936, 4096, 7, 64
r = srv.FastRecall(f["mean"], f["basis"], f["pointer"], k=K, slots=R, length=10752, adapters=32, ways=32, buckets=2048, depth=7); r.compile(); r.key.normal_(); r.tok.random_(0, 2000); n = R * (K + 1)
stores, slots = torch.randint(0, 24, (R,), **cu), torch.arange(R, **cu); starts = torch.arange(R + 1, **cu) * (K + 1); pos = (torch.arange(K + 1, **cu) + 500).repeat(R); tok = torch.randint(0, 2000, (n,), **cu); st = torch.randn(n, H, **cu).bfloat16(); rej = torch.randint(0, K + 1, (R,), **cu); smp = torch.randint(0, 2000, (R,), **cu)
L = (torch.randn(R * K, V, **cu) * 3).bfloat16()
for _ in range(5): r.step(stores, slots, starts, tok, pos, st, rej, smp); r.select(L)
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): r.select(L); r.step(stores, slots, starts, tok, pos, st, rej, smp)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): r.step(stores, slots, starts, tok, pos, st, rej, smp); out = r.select(L)
for _ in range(10): g.replay()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(20): g.replay()
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=90))
