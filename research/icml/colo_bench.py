"""colo_bench.py: what a co-located trainer does to a decode loop's step time, by how the two share the GPU.

server: a decode-like step captured in a CUDA graph (Qwen3-8B-sized matmuls for 64 requests x 4 tokens, 36 layers), timed step by step.
trainer: training-sized bf16 matmuls (forward and two backward products on 8192 rows), as fast as it can, or with a duty cycle.
modes  alone      the server only
       process    the trainer in another process (two CUDA contexts: the GPU time-slices between them, as livedraft does today)
       thread     the trainer in a thread of the server's process, both on ordinary streams (one context: kernels interleave)
       priority   as thread, but the server's stream has high priority and the trainer's low
Prints median / p90 / p99 step time and the trainer's matmuls per second."""
import os, sys, threading, time
import torch
import torch.multiprocessing as mp

R, H, I, NL = int(os.environ.get("ROWS", 256)), 4096, 12288, 36
TR = 8192
EAGER = os.environ.get("EAGER") == "1"


def trainer_loop(stop, count, stream=None, duty=1.0):
    a, w, g = (torch.randn(TR, H, device="cuda", dtype=torch.bfloat16), torch.randn(H, H, device="cuda", dtype=torch.bfloat16) / 64, torch.randn(TR, H, device="cuda", dtype=torch.bfloat16))
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.current_stream())
    with ctx:
        while not stop.is_set():
            t = time.perf_counter()
            for _ in range(8):
                y = a @ w; da = g @ w.T; dw = a.T @ g
            torch.cuda.current_stream().synchronize(); count[0] += 8
            if duty < 1.0: time.sleep((time.perf_counter() - t) * (1 - duty) / duty)


def proc_main(stop, n, duty):
    torch.cuda.set_device(0); c = [0]
    import threading as th
    e = th.Event()
    th.Thread(target=lambda: (stop.wait(), e.set()), daemon=True).start()
    trainer_loop(e, c, None, duty); n.value = c[0]


def main(mode, duty):
    torch.cuda.set_device(0)
    carve = int(os.environ.get("CARVE", "0"))
    if carve: torch._C._set_sm_carveout_experimental(carve)
    sstream = torch.cuda.Stream(priority=-1 if mode == "priority" else 0)
    tstream = torch.cuda.Stream(priority=0)
    if mode.startswith("green"):
        from torch.cuda.green_contexts import GreenContext
        gc = GreenContext(num_sms=int(mode[5:])); tstream = gc.Stream()
    x = torch.randn(R, H, device="cuda", dtype=torch.bfloat16)
    W = [(torch.randn(H, 3 * H // 2, device="cuda", dtype=torch.bfloat16) / 64, torch.randn(H, H, device="cuda", dtype=torch.bfloat16) / 64,
          torch.randn(H, 2 * I, device="cuda", dtype=torch.bfloat16) / 64, torch.randn(I, H, device="cuda", dtype=torch.bfloat16) / 64) for _ in range(NL)]

    def step(x):
        for qkv, o, gu, d in W:
            h = x @ qkv; x = x + (h[:, :H] @ o); u = x @ gu; x = x + (torch.nn.functional.silu(u[:, :I]) * u[:, I:]) @ d
        return x

    with torch.cuda.stream(sstream):
        for _ in range(3): step(x)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=sstream): out = step(x)
    stop, count, n = threading.Event(), [0], None
    if mode == "process":
        ctx = mp.get_context("spawn"); stop = ctx.Event(); n = ctx.Value("l", 0); p = ctx.Process(target=proc_main, args=(stop, n, duty)); p.start(); time.sleep(8)
    elif mode in ("thread", "priority") or mode.startswith("green"):
        th = threading.Thread(target=trainer_loop, args=(stop, count, tstream, duty), daemon=True); th.start(); time.sleep(2)
    ts = []; t0 = time.perf_counter(); c0 = count[0]
    with torch.cuda.stream(sstream):
        for i in range(400):
            a = time.perf_counter(); (step(x) if EAGER else g.replay()); sstream.synchronize(); ts.append(time.perf_counter() - a)
            time.sleep(0.002)  # the engine's host work between steps
    el = time.perf_counter() - t0; stop.set()
    if mode == "process": p.join(); done = n.value
    else: done = count[0] - c0; time.sleep(0.5)
    ts = sorted(ts[50:]); q = lambda f: 1e3 * ts[int(f * (len(ts) - 1))]
    print(f"[colo] carve {os.environ.get('CARVE', '0'):>3s} {mode:9s} duty {duty:.2f}: step ms median {q(.5):6.2f} p90 {q(.9):6.2f} p99 {q(.99):6.2f} | trainer matmul triples/s {done / el if mode != 'process' else float('nan'):7.1f}", flush=True)


if __name__ == "__main__":
    for mode in sys.argv[1].split(","):
        for duty in map(float, sys.argv[2].split(",")):
            if mode == "alone" and duty != 1.0: continue
            main(mode, duty)
