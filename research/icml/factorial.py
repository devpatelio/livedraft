"""factorial.py gen | feats <target> | run <stream> <group> <seed>: do adapters or prompts make a fleet hard to draft for? (TARGET=llama)
The same prompts (6 domains, the own prompts of 6 adapters) are answered in three ways, greedy, up to 384 tokens:
  coupled  domain d by its own adapter        crossed  by a random one of the 6 adapters, balanced within each domain        fixed  all by the base model
Live LoRAs on one starting drafter (history of seed 0, which holds none of the 6 adapters) are grouped
  once (no training)   shared   adapter   domain   cell (adapter x domain)   random (6 random groups, the cost of splitting the data)
Every group sees the same rows in the same order and runs the same passes: per 8 requests one batch of those 8 and 24 drawn from all requests so far.
A request is scored before it is trained on. LR, RK from the environment. The seed changes order, replay and random groups, not answers or starting drafter."""
import collections, json, os, random, sys, time
from llama_ids import ADP, D
SIX = ["magicoder", "metamath", "ifollow", "medo1", "taiwan", "bitext"]; DATA = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/llama/"; F = D + "feats5/"


def plan():
    """target -> [(domain, prompt)] still to be answered; own-adapter answers are cached already"""
    X = {a: [] for a in SIX}; B = []
    for d in SIX:
        ps = json.load(open(DATA + f"{d}.prompts.json")); ix = list(range(len(ps))); random.Random("x" + d).shuffle(ix); B += [(d, p) for p in ps]
        for k, i in enumerate(ix):
            if SIX[k % 6] != d: X[SIX[k % 6]].append((d, ps[i]))
    return dict(X, base=B)


def gen():
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from llama_prep import CAP, EOS
    llm = LLM(D + "base", dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=1, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    for i, (n, v) in enumerate(plan().items()):
        l = None if n == "base" else LoRARequest(n, i + 1, D + "adapters/" + n); o = llm.generate([dict(prompt_token_ids=p) for _, p in v], SamplingParams(temperature=0., max_tokens=CAP, seed=0), lora_request=l)
        y = [list(x.outputs[0].token_ids) + ([128009] if x.outputs[0].finish_reason == "stop" and not set(x.outputs[0].token_ids[-1:]) & set(EOS) else []) for x in o]
        json.dump([(d, p, a) for (d, p), a in zip(v, y)], open(DATA + f"x_{n}.tmp", "w")); os.rename(DATA + f"x_{n}.tmp", DATA + f"x_{n}.rows.json")
        rep = [1 - len({tuple(a[j:j + 8]) for j in range(len(a) - 7)}) / (len(a) - 7) for a in y if len(a) > 7]
        print(f"[xgen] {n} {len(y)} answers, mean {sum(map(len, y)) / len(y):.0f}, at the cap {sum(len(a) >= CAP for a in y) / len(y):.2f}, under 8 {sum(len(a) < 8 for a in y)}, repeated 8-grams {sum(rep) / len(rep):.3f}", flush=True)
    llm.llm_engine.engine_core.shutdown(); os._exit(0)


def feats(n):
    import numpy as np, torch; from safetensors import safe_open; from transformers import AutoModelForCausalLM; from llama_prep import HS
    t0 = time.time()
    while not os.path.exists(DATA + f"x_{n}.rows.json"):
        if time.time() - t0 > 2400: sys.exit("no answers")
        time.sleep(5)
    m = AutoModelForCausalLM.from_pretrained(D + "base", dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval(); par = dict(m.named_parameters()); used = 0
    if n != "base":
        c = json.load(open(D + f"adapters/{n}/adapter_config.json")); assert not c.get("use_rslora") and not c.get("use_dora") and not c.get("rank_pattern") and not c.get("modules_to_save"); sf = safe_open(D + f"adapters/{n}/adapter_model.safetensors", "pt", device="cuda")
        for k in sf.keys():
            if ".lora_A." in k: t = par[k.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")]; t.data.copy_((t.data.float() + c["lora_alpha"] / c["r"] * sf.get_tensor(k.replace("lora_A", "lora_B")).float() @ sf.get_tensor(k).float()).bfloat16()); used += 1
        assert used
    v = [(d, p, y) for d, p, y in json.load(open(DATA + f"x_{n}.rows.json")) if len(y) > 7]; tot = sum(len(p) + len(y) for _, p, y in v); mm = np.memmap(F + f"x_{n}.bin", dtype=np.uint16, mode="w+", shape=(tot, 5 * 4096)); meta = []; off = ag = nt = 0
    with torch.no_grad():
        for d, p, y in v:
            ids = torch.tensor([p + y]).cuda(); o = m(ids, output_hidden_states=True, use_cache=False); L = ids.shape[1]; mm[off:off + L] = torch.cat([o.hidden_states[j][0] for j in HS], -1).view(torch.int16).cpu().numpy().view(np.uint16)
            ag += int((o.logits[0, len(p) - 1:L - 1].argmax(-1) == ids[0, len(p):]).sum()); nt += len(y); meta.append(dict(off=off, L=L, P=len(p), ids=p + y, domain=d)); off += L
    mm.flush(); json.dump(dict(ntok=tot, train=meta, test=[]), open(F + f"x_{n}.json.tmp", "w")); os.rename(F + f"x_{n}.json.tmp", F + f"x_{n}.json")
    print(f"[xfeats] {n} maps {used} rows {len(v)} tokens {tot} greedy agreement {ag / nt:.4f} {time.time() - t0:.0f}s", flush=True)


def streams():
    """prompts whose answers have 8 tokens or more in all three streams: [(domain, {stream: (target, file, part, index)})]"""
    key = lambda s: tuple(s["ids"][:s["P"]]); J = lambda n: json.load(open(F + n + ".json")); own, cr, fx = {}, {}, {}
    for d in SIX:
        m = J(d)                                    # greedy answers come before the sampled ones, so the first hit is greedy
        for part in ("train", "test"):
            for j, s in enumerate(m[part]): own.setdefault((d, key(s)), (d, d, part, j))
        for j, s in enumerate(J("x_" + d)["train"]): cr[s["domain"], key(s)] = (d, "x_" + d, "train", j)
    for j, s in enumerate(J("x_base")["train"]): fx[s["domain"], key(s)] = ("base", "x_base", "train", j)
    R = {d: {tuple(p) for p in json.load(open(DATA + f"{d}.rows.json"))["prompts"]} for d in SIX}; out = []
    X = {(d, tuple(p)) for a, v in plan().items() if a != "base" for d, p in v}                 # prompts another adapter had to answer
    for d in SIX:
        for p in sorted(R[d]):
            k = (d, p); c = cr.get(k) if k in X else own.get(k)
            if k in own and k in fx and c: out.append((d, dict(coupled=own[k], crossed=c, fixed=fx[k])))
    return out


def run(stream, group, seed):
    t0 = time.time()
    while not all(os.path.exists(F + f"x_{n}.json") for n in SIX + ["base"]):
        if time.time() - t0 > 3600: sys.exit("no features")
        time.sleep(5)
    from common import np, torch, W, out, score_row, tau; import torch.nn as nn, dfl; from dfl import DF, fetch, micro
    LR, RK, K, BS = float(os.environ.get("LR", 1e-3)), int(os.environ.get("RK", 32)), 7, 32; OUT = out("factorial"); S = streams(); random.Random(40 + seed).shuffle(S); g = random.Random(60 + seed); Z = []
    for d, r in S: a, f, part, j = r[stream]; Z.append((d, a, dict(once="*", shared="*", adapter=a, domain=d, cell=a + "/" + d, random=g.randrange(6))[group], (f, part, j)))
    for n in {z[3][0] for z in Z}: dfl.load(n)
    torch.manual_seed(seed); np.random.seed(seed); m = DF.make(); m.load_state_dict({k: v.float() for k, v in torch.load(W + "fleetx_hist_s0.pt", map_location="cuda").items()}); m.requires_grad_(False); tr = random.Random(900 + seed); on = [None]

    class Bank(nn.Module):
        def __init__(s, base): super().__init__(); s.base = base; s.A0 = torch.randn(RK, base.in_features, device="cuda") / RK ** 0.5 / 8; s.P = {}
        def forward(s, x):
            y = s.base(x)
            if on[0] is not None: A, B = s.P[on[0]]; y = y + (x @ A.T.to(x.dtype)) @ B.T.to(x.dtype)
            return y

    mods = []; OPT = {}
    for par in [m] + [q for l in m.layers for q in (l.self_attn, l.mlp)]:
        for n, c in list(par.named_children()):
            if isinstance(c, nn.Linear): b = Bank(c); setattr(par, n, b); mods.append(b)
    def use(b):
        if group == "once": return
        if b not in OPT:
            for q in mods: q.P[b] = (nn.Parameter(q.A0.clone()), nn.Parameter(torch.zeros(q.base.out_features, RK, device="cuda")))
            OPT[b] = torch.optim.AdamW([p for q in mods for p in q.P[b]], lr=LR, betas=(0.9, 0.95), weight_decay=0, fused=True)
        on[0] = b
    res = []
    for i in range(0, len(Z), 8):
        for d, a, b, x in Z[i:i + 8]: use(b); res.append([d, a, b, *score_row(m, K, *x)])
        new = Z[i:i + 8]; batch = new + tr.choices(Z[:i + len(new)], k=BS - len(new)); by = collections.defaultdict(list)
        if group == "once": continue
        for z in batch: by[z[2]].append(z[3])
        for o in OPT.values(): o.zero_grad(set_to_none=True)
        for b, xs in by.items():
            use(b); n = 0.
            for q in micro(fetch(xs), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(q, K)
                l.backward(); n += c
            G = [p.grad for p in OPT[b].param_groups[0]["params"]]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1., foreach=True); OPT[b].step()
    json.dump(dict(stream=stream, group=group, lr=LR, rank=RK, seed=seed, res=res, rows=[z[3] for z in Z]), open(OUT + f"{stream}_{group}_lr{LR:g}_r{RK}_s{seed}.json", "w")); h = len(res) // 2
    print(f"[factorial] {stream} {group} lr{LR:g} s{seed} n {len(res)} banks {len(OPT)} tau {tau([r[3:] for r in res]):.4f} second half {tau([r[3:] for r in res[h:]]):.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": dict(gen=gen, feats=lambda: feats(sys.argv[2]), run=lambda: run(sys.argv[2], sys.argv[3], int(sys.argv[4])))[sys.argv[1]]()
