"""Run on a GPU: the batched LoRA of livedraft/draft_lora.py against one row at a time, with several slices, rows without an adapter and padding."""
import os; os.environ['VLLM_TUNED_CONFIG_FOLDER'] = '/mnt/work/dev_patel/lora_research/specdecode/probe/cfg/c7'      # as the servers
import importlib.util, numpy as np, torch
sp = importlib.util.spec_from_file_location("dl", "/mnt/work/dev_patel/lora_research/livedraft-icml/src/livedraft/draft_lora.py"); dl = importlib.util.module_from_spec(sp); sp.loader.exec_module(dl)
torch.manual_seed(0); rg = np.random.default_rng(0)
for rank in (8, 32):
    for sizes in ((4096,), (4096, 1024, 1024), (1024,) * 10):
        base = torch.nn.Linear(4096, sum(sizes), bias=False, device="cuda", dtype=torch.bfloat16); rows = dl.Rows(32, 600, "cuda"); m = dl.Banked(base, 4096, sizes, 32, rank, .05, rows)
        for n, pad in ((512, 0), (300, 212), (1, 63)):
            who = rg.integers(-1, 20, n).astype(np.int32); rows.set(who); x = torch.randn(n + pad, 4096, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                y = m(x).float(); z = base(x).float(); w = torch.from_numpy(who).cuda().long(); at = 0
                for s, a, b in zip(sizes, m.a, m.b): d = torch.einsum("nor,nr->no", b[w].float(), torch.einsum("nrh,nh->nr", a[w].float(), x[:n].float())); z[:n, at:at + s] += d * (w >= 0)[:, None]; at += s
            e = float((y - z).norm() / z.norm()); assert e < 1e-2, (rank, sizes, n, e); assert float((y - base(x).float()).norm()) > 0 or (who < 0).all()
print("ok: batched drafter LoRAs equal the reference")
