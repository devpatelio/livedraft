"""bank.py train <shared|own> <seed> | serve <arm> <concurrency> <rep>: trained LoRAs per adapter, served in mixed batches, against one trained shared LoRA merged into the drafter (Qwen3-8B, DFlash).
train: 21 adapters, their 256 training prompts (greedy and sampled answers), three passes in batches of 32 rows of mixed adapters. Both arms see the same batches; own gives each row's
  gradient to its adapter's LoRA. Start: the drafter trained once (ld/once_dflash_k7). Rank RK, rate LR with warm-up and cosine decay. Scores both halves of the 128 held-out prompts in simulation: the first picks the rate.
serve: vLLM answers the second half (21 x 64 prompts, greedy, at most 384 tokens) with <concurrency> in flight. Arms: once | shared (merged) | own (batched kernels) | copies (every slot holds the shared LoRA: must draft like shared)."""
import collections, glob, json, os, random, shutil, sys, time
P = "/mnt/work/dev_patel/lora_research/specdecode/probe/"; ONCE = P + "ld/once_dflash_k7/"; B = "/dev/shm/dev_patel_pool/bank/"; O = P + "icml/bank/"; os.makedirs(B, exist_ok=True); os.makedirs(O, exist_ok=True); RK, LR = int(os.environ.get("RK", 32)), os.environ.get("LR", "1e-3")


def train(arm, seed):
    from common import np, torch, ALL, lr_at, score_row, tau; from tg import IDS; import torch.nn as nn, dfl; from dfl import DF, fetch, micro; from safetensors.torch import load_file, save_file
    t0 = time.time(); D = {n: dfl.load(n) for n in ALL}; rows = [(n, "train", j) for n in ALL for j in range(len(D[n]["train"]))]; rg = random.Random(seed); order = []
    for _ in range(3): e = list(rows); rg.shuffle(e); order += e
    steps = len(order) // 32; torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); m.load_state_dict({k: v.float() for k, v in load_file(ONCE + "model.safetensors").items()}); m.requires_grad_(False); on = [0]; n_ = len(ALL) if arm == "own" else 1

    class Bank(nn.Module):
        def __init__(s, base): super().__init__(); s.base = base; a = torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8; s.A = nn.ParameterList([nn.Parameter(a.clone()) for _ in range(n_)]); s.B = nn.ParameterList([nn.Parameter(torch.zeros(base.out_features, RK, device="cuda")) for _ in range(n_)])
        def forward(s, x): return s.base(x) + (x @ s.A[on[0]].T.to(x.dtype)) @ s.B[on[0]].T.to(x.dtype)

    mods = {}
    for pre, par in [("", m)] + [(f"layers.{i}.{k}.", getattr(l, k)) for i, l in enumerate(m.layers) for k in ("self_attn", "mlp")]:
        for k, c in list(par.named_children()):
            if isinstance(c, nn.Linear): b = Bank(c); setattr(par, k, b); mods[pre + k] = b
    ix = {n: (i if arm == "own" else 0) for i, n in enumerate(ALL)}; P_ = [[p for b in mods.values() for p in (b.A[i], b.B[i])] for i in range(n_)]; opt = [torch.optim.AdamW(p, lr=float(LR), betas=(0.9, 0.95), weight_decay=0, fused=True) for p in P_]
    for st in range(steps):
        by = collections.defaultdict(list); [by[ix[r[0]]].append(r) for r in order[st * 32:st * 32 + 32]]
        for i, rs in by.items():
            on[0] = i; n = 0.; opt[i].zero_grad(set_to_none=True)
            for g in micro(fetch(rs), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(g, 7)
                l.backward(); n += c
            G = [p.grad for p in P_[i]]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(P_[i], 1., foreach=True)
            for q in opt[i].param_groups: q["lr"] = lr_at(st, steps, float(LR))
            opt[i].step()
    res = {}
    for n in ALL: on[0] = ix[n]; res[n] = [score_row(m, 7, n, "test", j) for j in range(len(D[n]["test"]))]
    h = lambda f: tau([r for n in ALL for r in f(res[n])]); tag = f"{arm}_lr{LR}_r{RK}_s{seed}"; json.dump(res, open(O + f"train_{tag}.json", "w")); names = [IDS.get(n, "style_" + n) for n in ALL]
    torch.save(dict(names=names, maps={k: (torch.stack([b.A[ix[n]].detach() for n in ALL]).bfloat16().cpu(), torch.stack([b.B[ix[n]].detach() for n in ALL]).bfloat16().cpu()) for k, b in mods.items()}), B + tag + ".pt")
    if arm == "shared":
        d = B + tag; shutil.copytree(ONCE, d, dirs_exist_ok=True); sd = load_file(ONCE + "model.safetensors")
        for k, b in mods.items(): w = sd[k + ".weight"]; sd[k + ".weight"] = (w.float() + (b.B[0] @ b.A[0]).detach().float().cpu()).to(w.dtype)
        save_file(sd, d + "/model.safetensors", metadata=dict(format="pt"))
    print(f"[bank] {tag} steps {steps} tau first half {h(lambda r: r[:64]):.4f} second half {h(lambda r: r[64:]):.4f} {time.time() - t0:.0f}s", flush=True)


def serve(arm, conc, rep):
    tag = os.environ.get("FROM", "lr1e-3_r32_s0"); name = f"serve_{arm}_c{conc}_{tag}_r{rep}"; assert not os.path.exists(O + name + ".json")
    for k in ("PYTORCH_CUDA_ALLOC_CONF",): os.environ.pop(k, None)
    os.environ.update(VLLM_TUNED_CONFIG_FOLDER=P + "cfg/c7")
    if arm in ("own", "copies"): os.environ.update(LIVEDRAFT_DRAFT_LORA=str(RK), LIVEDRAFT_DRAFT_LORA_FILE=B + ("own_" if arm == "own" else "shared_") + tag + ".pt", VLLM_CACHE_ROOT=f"{O}cache/draftlora-r{RK}-c{conc}-{os.environ['COMMIT']}")
    site = P + "ld/site_git/" + os.environ["COMMIT"]; sys.path.insert(0, site); os.environ["PYTHONPATH"] = site
    sys.path.append(P + "pool"); from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from tg import IDS, W; sys.path.insert(0, "/home/dev_patel/lora_research"); from specdecode import manifest
    path = {e.id: e.path for e in manifest.load()}; STY = ["json", "chinese", "french", "pirate", "terse"]; AL = [n for h in json.load(open(O + f"names.json")) for n in [h]]; ids = [IDS.get(n, "style_" + n) for n in AL]; reqs = []
    for i, n in enumerate(AL): reqs += [(i, s["ids"][:s["P"]]) for s in json.load(open(W + f"feats5/{n}.json"))["test"][64:]]
    random.Random(5).shuffle(reqs); d = dict(once=ONCE, shared=B + "shared_" + tag, own=ONCE, copies=ONCE)[arm]
    llm = LLM("Qwen/Qwen3-8B", dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=32, max_cpu_loras=32, max_model_len=4096, gpu_memory_utilization=0.8, max_num_seqs=conc, enable_prefix_caching=False, seed=0, disable_log_stats=False, speculative_config=dict(model=d, method="dflash", num_speculative_tokens=7))
    L = [LoRARequest(x, i + 1, path[x]) for i, x in enumerate(ids)]; sp = SamplingParams(temperature=0., max_tokens=384)
    cnt = lambda: {k: sum(m.value for m in llm.get_metrics() if m.name == "vllm:spec_decode_num_" + k) for k in ("drafts", "accepted_tokens")}
    llm.generate([dict(prompt_token_ids=p) for _, p in reqs[:128]], sp, lora_request=[L[i] for i, _ in reqs[:128]], use_tqdm=False); a = cnt(); t = time.time()
    o = llm.generate([dict(prompt_token_ids=p) for _, p in reqs], sp, lora_request=[L[i] for i, _ in reqs], use_tqdm=False); t = time.time() - t; b = cnt(); tok = sum(len(x.outputs[0].token_ids) for x in o)
    r = dict(arm=arm, conc=conc, rep=rep, tag=tag, n=len(o), tokens=tok, seconds=t, tok_s=tok / t, tau=1 + (b["accepted_tokens"] - a["accepted_tokens"]) / (b["drafts"] - a["drafts"])); json.dump(r, open(O + name + ".json", "w")); print("[bankserve]", r, flush=True)
    llm.llm_engine.engine_core.shutdown(); os._exit(0)


if __name__ == "__main__":
    if sys.argv[1] == "train": train(sys.argv[2], int(sys.argv[3]))
    else: serve(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
