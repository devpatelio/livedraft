"""ident.py gen | run: identical-prefix intervention on Qwen3-8B (16 public adapters, the DFlash drafter pooled over all adapters).
The paper's probe and feature swap use each adapter's own texts, so the probe could read the domain of the text instead of the adapter. Here every adapter
reads the same tokens: a held-out prompt and the base model's greedy answer to it.
gen  64 held-out prompts (4 per adapter), the base model's greedy answer (256 tokens), and at cut points of that answer the next 8 greedy tokens of every
     adapter and of the base model (vLLM).
run  per adapter (and the base model): hidden states of the identical sequences.
     (1) a linear probe names which of the 16 adapters is active from one answer token's state at the inputs of layers 2, 18, 33 and the final state;
         trained on the tokens of 48 prompts, tested on the other 16 (texts it never saw; chance 1/16).
     (2) the pooled drafter's first block after each cut, scored against adapter a's own continuation, reading a's features (as served), the base model's,
         or another adapter's (all 15, averaged). Same tokens in every case: only the features differ."""
import glob, json, os, random, sys, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/mnt/work/dev_patel/lora_research/specdecode/probe/pool"]
import numpy as np, torch
from tg import IDS, HALF, W
BASE = glob.glob("/mnt/work/dev_patel/lora_research/hf/hub/models--Qwen--Qwen3-8B/snapshots/*/")[0]
MAN = {e["id"]: e["path"] for e in json.load(open("/mnt/work/dev_patel/lora_research/specdecode/adapters/manifest.json"))}
PUB = HALF[0] + HALF[1]; OUT = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/ident/"; os.makedirs(OUT, exist_ok=True)
NP, ANS, CUTS, KC, K = 4, 256, (0, 32, 64, 96, 128, 160, 192, 224), 8, 7
EOS = {151645, 151643}


def prompts():
    rg = random.Random(0); ps = []
    for n in PUB:
        meta = json.load(open(W + f"feats5/{n}.json"))["test"]; c = [r for r in meta if r["P"] <= 1536]
        ps += [dict(src=n, ids=r["ids"][:r["P"]]) for r in rg.sample(c, NP)]
    return ps


def gen():
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    rmax = max(json.load(open(MAN[IDS[n]] + "/adapter_config.json"))["r"] for n in PUB)
    llm = LLM(BASE, dtype="bfloat16", enable_lora=True, max_lora_rank=max(rmax, 8), max_loras=4, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=True)
    ps = prompts(); go = lambda xs, n, l: [list(o.outputs[0].token_ids) for o in llm.generate([dict(prompt_token_ids=x) for x in xs], SamplingParams(temperature=0, max_tokens=n), lora_request=l, use_tqdm=False)]
    ys = go([p["ids"] for p in ps], ANS, None)
    for p, y in zip(ps, ys): p["ans"] = [t for t in y if t not in EOS]; p["cuts"] = [t for t in CUTS if t <= len(p["ans"]) - KC]
    q = [(i, t) for i, p in enumerate(ps) for t in p["cuts"]]; xs = [ps[i]["ids"] + ps[i]["ans"][:t] for i, t in q]
    cont = {}
    for j, n in enumerate(["base"] + PUB):
        l = None if n == "base" else LoRARequest(n, j, MAN[IDS[n]]); ys = go(xs, KC, l); cont[n] = {f"{i}:{t}": y + [-1] * (KC - len(y)) for (i, t), y in zip(q, ys)}
        print(f"[ident] gen {n}: first token differs from base at {np.mean([cont[n][k][0] != cont['base'][k][0] for k in cont[n]]) if n != 'base' else 0:.2f} of cuts", flush=True)
    json.dump(dict(prompts=ps, cont=cont), open(OUT + "gen.json", "w"))
    llm.llm_engine.engine_core.shutdown(); os._exit(0)


def run():
    from transformers import AutoModelForCausalLM; from safetensors import safe_open; import dfl; from dfl import DF
    G = json.load(open(OUT + "gen.json")); ps, cont = G["prompts"], G["cont"]
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval(); par = dict(m.named_parameters()); orig = {}
    d = DF.make(); d.load_state_dict({k: v.float() for k, v in torch.load("/dev/shm/dev_patel_pool/inh_all_pooled_k7_s0.pt", map_location="cuda").items()}, strict=False); d.eval()
    names = ["base"] + PUB; probe = {}; acc = {}; t0 = time.time()
    for X in names:
        for k, w in orig.items(): par[k].data.copy_(w.cuda())
        if X != "base":
            c = json.load(open(MAN[IDS[X]] + "/adapter_config.json")); sf = safe_open(MAN[IDS[X]] + "/adapter_model.safetensors", "pt", device="cuda")
            for k in sf.keys():
                if ".lora_A." not in k: continue
                t = k.replace("base_model.model.", "").replace(".lora_A.weight", ".weight"); orig.setdefault(t, par[t].data.cpu().clone())
                par[t].data.copy_((par[t].data.float() + c["lora_alpha"] / c["r"] * sf.get_tensor(k.replace("lora_A", "lora_B")).float() @ sf.get_tensor(k).float()).bfloat16())
        probe[X] = []; acc[X] = {}
        with torch.no_grad():
            for i, p in enumerate(ps):
                ids = p["ids"] + p["ans"]; P = len(p["ids"]); o = m(torch.tensor([ids]).cuda(), output_hidden_states=True, use_cache=False); hs = o.hidden_states
                probe[X].append(torch.stack([hs[j][0, P::2] for j in (2, 18, 33, len(hs) - 1)]).half().cpu())          # [4 layers, answer tokens / 2, H]
                h5 = torch.cat([hs[j][0] for j in (2, 10, 18, 26, 34)], -1).view(torch.int16).cpu()                     # what the drafter reads
                for t in p["cuts"]:
                    key = f"{i}:{t}"; L = P + t; seqs = []
                    for a in names:
                        y = [max(v, 0) for v in cont[a][key][:K]]; sid = torch.tensor(ids[:L] + y)
                        hh = torch.cat([h5[:L], torch.zeros(K, h5.shape[1], dtype=torch.int16)]); seqs.append((sid, hh, L))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x, tg = d.blocks(seqs, [np.array([L - 1])] * len(seqs), K); pr = torch.nn.functional.linear(x.to(torch.bfloat16), d.U[0]).argmax(-1)
                    valid = torch.tensor([[v >= 0 for v in cont[a][key][:K]] for a in names], device="cuda")
                    acc[X][key] = ((pr == tg) & valid).long().cumprod(1).sum(1).tolist()           # accepted drafts against each label source, in `names` order
        print(f"[ident] {X} done {time.time() - t0:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()
    # (1) probe: 16 adapters, identical tokens; train on prompts 0..47 of a shuffled order, test on the rest
    rg = random.Random(1); order = list(range(len(ps))); rg.shuffle(order); tr, te = set(order[:48]), set(order[48:]); res = dict(probe={}, drafter={})
    for li, ln in enumerate(("layer2", "layer18", "layer33", "final")):
        def mat(sel): return torch.cat([probe[a][i][li] for a in PUB for i in sel]).float().cuda(), torch.cat([torch.full((probe[a][i].shape[1],), c) for c, a in enumerate(PUB) for i in sel]).cuda()
        Xtr, ytr = mat(sorted(tr)); Xte, yte = mat(sorted(te)); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        lin = torch.nn.Linear(Xtr.shape[1], len(PUB)).cuda(); opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(300):
            for b in torch.randperm(len(Xtr), device="cuda").split(8192):
                opt.zero_grad(); torch.nn.functional.cross_entropy(lin(Xtr[b]), ytr[b]).backward(); opt.step()
        with torch.no_grad(): a_te = float((lin(Xte).argmax(-1) == yte).float().mean()); a_tr = float((lin(Xtr).argmax(-1) == ytr).float().mean())
        res["probe"][ln] = dict(test=a_te, train=a_tr); print(f"[ident] probe {ln}: held-out accuracy {a_te:.3f} (train {a_tr:.3f}, chance {1 / len(PUB):.3f})", flush=True)
    # (2) drafter: for label source a (an adapter), features from a / base / each other adapter
    for sub in ("all", "differs"):
        tot = dict(correct=[], base=[], wrong=[]); per = {}
        for ai, a in enumerate(names):
            if a == "base": continue
            keys = [k for k in cont[a] if sub == "all" or cont[a][k][0] != cont["base"][k][0]]
            if not keys: continue
            c = [acc[a][k][ai] for k in keys]; b = [acc["base"][k][ai] for k in keys]; w = [np.mean([acc[x][k][ai] for x in PUB if x != a]) for k in keys]
            per[a] = dict(n=len(keys), correct=float(np.mean(c)), base=float(np.mean(b)), wrong=float(np.mean(w))); tot["correct"] += c; tot["base"] += b; tot["wrong"] += w
        res["drafter"][sub] = dict(per=per, **{k: float(np.mean(v)) for k, v in tot.items()}, n=len(tot["correct"]))
        r = res["drafter"][sub]; print(f"[ident] drafter, cuts where {'any' if sub == 'all' else 'the adapter differs from base'} (n={r['n']}): accepted drafts in the first block with the adapter's own features "
                                       f"{r['correct']:.3f}, base features {r['base']:.3f}, another adapter's {r['wrong']:.3f}", flush=True)
    json.dump(res, open(OUT + "ident.json", "w"))


if __name__ == "__main__": dict(gen=gen, run=run)[sys.argv[1]]()
