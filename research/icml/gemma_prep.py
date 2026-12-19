"""gemma_prep.py adapters | prompts | gen <names> | feats <names> | check: cached data for the third target, Gemma-4-12B-it, in the layout of probe/pool/feats5.py.
adapters  download the adapters of gemma_ids.ADP (config and weights only) and check they are plain LoRA
prompts   224 prompts per adapter from a public set in its domain (gemma_ids), rendered with the Gemma chat template (thinking off)
gen       the adapted target answers them in bf16, greedy, up to 256 tokens (vLLM)
feats     hidden states after layers 1, 10, 19, 27, 36, 45 (what the public DFlash drafter reads) with the adapter merged; waits for gen
check     tau of the public drafter on each adapter's held-out rows, with the target's embedding scaled or not (picks the convention the drafter was trained with)"""
import collections, json, math, os, random, sys, time, urllib.parse, urllib.request
from gemma_ids import ADP, D, BASE, HS, EOS, H
DATA = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/gemma/"; NTR, NTE, PMAX, CAP = 160, 64, 1024, 256; os.makedirs(DATA, exist_ok=True)
U = lambda t: [dict(role="user", content=t)]; SY = lambda s, t: [dict(role="system", content=s)] + U(t); io = lambda r: r["instruction"] + ("\n\n" + r["input"] if (r.get("input") or "").strip() else "")
def upto(ms):   # the conversation before its last answer
    if isinstance(ms, str): import ast; ms = ast.literal_eval(ms)
    ms = [dict(role=dict(human="user", gpt="assistant").get(x.get("role") or x["from"], x.get("role") or x["from"]), content=x.get("content") or x.get("value")) for x in ms]
    k = [i for i, x in enumerate(ms) if x["role"] == "assistant"]; return ms[:k[0]] if k else ms
LAW = "You are LawGPT-India, an expert legal assistant specialised in Indian criminal law (BNS 2023, BNSS 2023, BSA 2023). Cite exact sections, punishments, and legacy IPC/CrPC/IEA equivalents."
SRC = dict(
    coder=("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", lambda r: U(r["instruction"])),
    codemonkey=("sahil2801/CodeAlpaca-20k", "default", "train", lambda r: U(io(r))),
    aether=("sahil2801/CodeAlpaca-20k", "default", "train", lambda r: U("You are writing Aether code.\n\n" + io(r))),
    lawgpt=("viber1/indian-law-dataset", "default", "train", lambda r: SY(LAW, r["Instruction"])),
    heresy=("allenai/tulu-3-sft-personas-instruction-following", "default", "train", lambda r: upto(r["messages"])),
    roleplay=("kixlab/DiscoverLLM-multiturn-preferences", "creative_writing", "train", lambda r: upto(r["prompt"])),
    medqa=("FreedomIntelligence/medical-o1-reasoning-SFT", "en", "train", lambda r: U(r["Question"])),
    toolcall=("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", lambda r: upto(r["conversations"])),
    msp=("Tobi-Bueck/customer-support-tickets", "default", "train", lambda r: U(f"Subject: {r['subject']}\n\n{r['body']}") if r.get("language") == "en" and r.get("body") else None),
    finance=("ashraq/financial-news-articles", "default", "train", lambda r: U("/extract " + r["text"]) if len(r.get("text") or "") > 400 else None),
    humanizer=("Mantyweb/manty-humanizer-v1-writing", "default", "train", lambda r: U(r["input"])),
    korean=("nlpai-lab/kullm-v2", "default", "train", lambda r: U(io(r))),
    sql=("b-mc2/sql-create-context", "default", "train", lambda r: U(f"Given the database schema:\n{r['context']}\n\nWrite a SQL query to answer: {r['question']}")))
assert set(SRC) == set(ADP)


def tokz():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE)


def render(tok, ms): return tok(tok.apply_chat_template(ms, add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False).input_ids


def adapters():
    from huggingface_hub import snapshot_download
    for n, r in ADP.items():
        p = D + "adapters/" + n
        if not os.path.exists(p + "/adapter_model.safetensors"): snapshot_download(r, local_dir=p, allow_patterns=["adapter_config.json", "adapter_model.safetensors"], token=False)
        c = json.load(open(p + "/adapter_config.json")); bad = [k for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save") if c.get(k)]
        print(f"[adapters] {n} r{c['r']} alpha {c['lora_alpha']} {'BAD ' + str(bad) if bad else 'ok'} {os.path.getsize(p + '/adapter_model.safetensors') / 2**20:.0f} MiB", flush=True)


def prompts():
    tok = tokz(); B = "https://datasets-server.huggingface.co/"
    def get(q):
        for k in range(6):
            try: return json.loads(urllib.request.urlopen(urllib.request.Request(B + q, headers={"User-Agent": "python"}), timeout=90).read())
            except Exception as e: err = e; time.sleep(5 * 2 ** k)
        raise err
    for n, (ds, cfg, sp, f) in SRC.items():
        if os.path.exists(DATA + f"{n}.prompts.json"): continue
        try:
            q = f"rows?dataset={urllib.parse.quote(ds, safe='')}&config={cfg}&split={sp}"; tot = get(q + "&offset=0&length=1")["num_rows_total"]; rng = random.Random(n); pages = list(range(0, tot, 100)); rng.shuffle(pages); seen = collections.OrderedDict(); long = 0
            for o in pages[:60]:
                for x in [x["row"] for x in get(q + f"&offset={o}&length=100")["rows"] if not x.get("truncated_cells")]:
                    ms = f(x)
                    if not ms or not ms[-1]["content"]: continue
                    ids = tuple(render(tok, ms))
                    if len(ids) > PMAX: long += 1
                    else: seen[ids] = 1
                if len(seen) >= 3 * (NTR + NTE): break
            ps = list(seen); rng.shuffle(ps); ps = ps[:NTR + NTE]; json.dump(ps, open(DATA + f"{n}.prompts.json", "w"))
            print(f"[prompts] {n} rows {tot} kept {len(ps)} of {len(seen)} too long {long} mean tokens {sum(map(len, ps)) / len(ps):.0f}", flush=True)
        except Exception as e: print(f"[prompts] {n} FAILED {e!r}", flush=True)


def gen(names):
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    tok = tokz(); llm = LLM(BASE, dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=1, max_model_len=2048, gpu_memory_utilization=float(os.environ.get("GMU", 0.5)), seed=0, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    for i, n in enumerate(names):
        if os.path.exists(DATA + f"{n}.rows.json") or not os.path.exists(DATA + f"{n}.prompts.json"): continue
        ps = json.load(open(DATA + f"{n}.prompts.json")); sp = SamplingParams(temperature=0, max_tokens=CAP, seed=0)
        go = lambda l, x: [list(o.outputs[0].token_ids) + ([EOS[1]] if o.outputs[0].finish_reason == "stop" and not set(o.outputs[0].token_ids[-1:]) & set(EOS) else []) for o in llm.generate([dict(prompt_token_ids=p) for p in x], sp, lora_request=l, use_tqdm=False)]
        g = go(LoRARequest(n, i + 1, D + "adapters/" + n), ps); b = go(None, ps[:64]); json.dump(dict(prompts=ps, greedy=g), open(DATA + f"{n}.rows.tmp", "w")); os.rename(DATA + f"{n}.rows.tmp", DATA + f"{n}.rows.json")
        print(f"[gen] {n} mean answer {sum(map(len, g)) / len(g):.0f} (base {sum(map(len, b)) / len(b):.0f}), at the cap {sum(len(x) >= CAP for x in g) / len(g):.2f}, under 8 tokens {sum(len(x) < 8 for x in g) / len(g):.2f}, same first 16 tokens as base {sum(x[:16] == y[:16] for x, y in zip(g, b)) / len(b):.2f} | " + repr(tok.decode(g[0]))[:200], flush=True)
    llm.llm_engine.engine_core.shutdown(); os._exit(0)


def load_target():
    import torch, transformers
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try: m = getattr(transformers, cls).from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval(); break
        except Exception as e: print(f"[feats] {cls} failed: {e!r}"[:300], flush=True)
    return m


def merge(m, par, orig, n):
    """merge adapter n into the target in place (after restoring the original weights); returns how many maps it changed"""
    import torch; from safetensors import safe_open
    for k, w in orig.items(): par[k].data.copy_(w.cuda())
    if n is None: return 0
    c = json.load(open(D + f"adapters/{n}/adapter_config.json")); sf = safe_open(D + f"adapters/{n}/adapter_model.safetensors", "pt", device="cuda"); used = skip = 0
    for k in sf.keys():
        if ".lora_A." not in k: continue
        if any(x in k for x in ("vision", "audio", "embed_vision", "embed_audio")): skip += 1; continue
        t0 = k.replace("base_model.model.", "").replace("._checkpoint_wrapped_module", "").replace(".lora_A.weight", ".weight"); B = sf.get_tensor(k.replace("lora_A", "lora_B")).float()
        t = next((x for x in (t0, t0.replace("model.", "model.language_model.", 1), "model.language_model." + t0.split("language_model.", 1)[-1]) if x in par), None)
        if t is None:
            assert B.abs().max() == 0, f"{n}: no target for {k}"; skip += 1; continue
        orig.setdefault(t, par[t].data.cpu().clone()); used += 1
        par[t].data.copy_((par[t].data.float() + c["lora_alpha"] / c["r"] * B @ sf.get_tensor(k).float()).bfloat16())
    assert used > 0, n
    return used, skip


def feats(names):
    import numpy as np, torch
    m = load_target(); par = dict(m.named_parameters()); orig = {}; F = D + "feats5/"; os.makedirs(F, exist_ok=True)
    for n in names:
        t1 = time.time()
        while not os.path.exists(DATA + f"{n}.rows.json"):
            if time.time() - t1 > 3600: sys.exit(f"no answers for {n}")
            time.sleep(10)
        if os.path.exists(F + n + ".json"): continue
        t0 = time.time(); R = json.load(open(DATA + f"{n}.rows.json")); used = merge(m, par, orig, n)
        P, g = R["prompts"], R["greedy"]; parts = dict(train=list(zip(P[:NTR], g[:NTR])), test=list(zip(P[NTR:], g[NTR:]))); parts = {k: [(p, y) for p, y in v if len(y) > 7] for k, v in parts.items()}
        tot = sum(len(p) + len(y) for v in parts.values() for p, y in v); mm = np.memmap(F + n + ".bin", dtype=np.uint16, mode="w+", shape=(tot, len(HS) * H)); meta = dict(train=[], test=[]); off = ag = nt = 0
        with torch.no_grad():
            for part, v in parts.items():
                for p, y in v:
                    ids = torch.tensor([p + y]).cuda(); o = m(input_ids=ids, output_hidden_states=True, use_cache=False); L = ids.shape[1]; hs = o.hidden_states; assert len(hs) == 49, len(hs)
                    mm[off:off + L] = torch.cat([hs[j][0] for j in HS], -1).view(torch.int16).cpu().numpy().view(np.uint16)
                    if part == "test": ag += int((o.logits[0, len(p) - 1:L - 1].argmax(-1) == ids[0, len(p):]).sum()); nt += len(y)
                    meta[part].append(dict(off=off, L=L, P=len(p), ids=p + y)); off += L
        mm.flush(); del mm; json.dump(dict(ntok=tot, **meta), open(F + n + ".json.tmp", "w")); os.rename(F + n + ".json.tmp", F + n + ".json")
        print(f"[feats] {n} maps {used} train {len(meta['train'])} test {len(meta['test'])} tokens {tot} greedy agreement {ag / max(nt, 1):.4f} {time.time() - t0:.0f}s", flush=True)


def check():
    os.environ["TARGET"] = "gemma"; import common, dfl, torch; from dfl import DF, fetch, load
    have = [n for n in ADP if os.path.exists(D + f"feats5/{n}.json")]
    for sc in (1.0, math.sqrt(H)):
        dfl.ESCALE = sc; m = DF.make()
        r = {n: common.tau([common.score_row(m, 7, n, "test", j) for j in range(min(32, len(load(n)["test"])))]) for n in have}
        print(f"[check] embedding scale {sc:.1f}: " + " ".join(f"{n}={t:.3f}" for n, t in r.items()), flush=True); del m; torch.cuda.empty_cache()


if __name__ == "__main__": dict(adapters=adapters, prompts=prompts, gen=lambda: gen(sys.argv[2:] or list(ADP)), feats=lambda: feats(sys.argv[2:] or list(ADP)), check=check)[sys.argv[1]]()
