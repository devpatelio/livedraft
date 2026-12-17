"""llama_prep.py prompts | gen <names> | feats <names>: cached data for the second target, in the layout of probe/pool/feats5.py.
prompts  384 prompts per adapter from its own training set (dataset viewer API), in the format of its model card
gen      the adapted target answers them in bf16, up to 384 tokens: greedy for all, plus one sample at 0.7 for the 256 training prompts
feats    hidden states after layers 1, 8, 15, 22, 29 (what the public DFlash drafter reads) with the adapter merged; waits for gen"""
import collections, json, os, random, sys, time, urllib.parse, urllib.request
from llama_ids import ADP, D
DATA = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/llama/"; NTR, NTE, PMAX, CAP, HS, EOS = 256, 128, 1024, 384, (2, 9, 16, 23, 30), (128001, 128008, 128009); os.makedirs(DATA, exist_ok=True)
U = lambda t: [dict(role="user", content=t)]; SY = lambda s, t: [dict(role="system", content=s)] + U(t); io = lambda r: r["instruction"] + ("\n\n" + r["input"] if (r.get("input") or "").strip() else "")
def upto(ms):   # the conversation before its last answer
    ms = [dict(role=dict(human="user", gpt="assistant").get(x.get("role") or x["from"], x.get("role") or x["from"]), content=x.get("content") or x.get("value")) for x in ms]
    k = [i for i, x in enumerate(ms) if x["role"] == "assistant"]; return ms[:k[0]] if k else ms
SRC = dict(
    magicoder=("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", lambda r: U(r["instruction"])), metamath=("meta-math/MetaMathQA", "default", "train", lambda r: U(r["query"])),
    ifollow=("allenai/tulu-3-sft-personas-instruction-following", "default", "train", lambda r: upto(r["messages"])),
    medo1=("FreedomIntelligence/medical-o1-reasoning-SFT", "en", "train", lambda r: SY("You are a medical expert. Reason carefully through the clinical question step by step inside <think> tags, then give your final answer.", r["Question"])),
    creative=("kixlab/DiscoverLLM-multiturn-preferences", "creative_writing", "train", lambda r: upto(r["prompt"])), svg=("kixlab/DiscoverLLM-multiturn-preferences", "svg_drawing", "train", lambda r: upto(r["prompt"])),
    taiwan=("yentinglin/TaiwanChat", "default", "train", lambda r: upto(r["messages"])), funcall=("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", lambda r: upto(r["conversations"])),
    bitext=("bitext/Bitext-customer-support-llm-chatbot-training-dataset", "default", "train", lambda r: U(r["instruction"])), alpaca4=("vicgalle/alpaca-gpt4", "default", "train", lambda r: U(io(r))),
    atlasql=("datafromlopes/atlas-sql-br", "default", "train", lambda r: "Traduza para SQL: " + r["question"]), dax=("AaronHuang160/dax-explanations", "default", "train", lambda r: U("Explain this DAX measure in plain English:\n\n" + r["dax"])),
    gorani=("aripos1/gorani_dataset", "default", "train", lambda r: U(f"{r['instruction']}\n\nTarget language: {r['target_language']}\nGlossary: {r['metadata']}\n\n{r['input']}")),
    football=("shehrozrafaqat/global-football-assistant-dataset", "default", "train", lambda r: upto(r["messages"])), fitcoach=("Harsh-k-007/fitcoach-conversations", "default", "train", lambda r: upto(r["messages"])),
    textflow=("jiebi/TextFlow", "default", "train", lambda r: U(f"Edit the Internet-Draft text according to the comments.\n\nText:\n{r['old_text']}\n\nComments:\n{r['comments']}")),
    medqa=("qiaojin/PubMedQA", "pqa_artificial", "train", lambda r: SY("You are a helpful medical assistant.", r["question"])), dialect=("openai/gsm8k", "main", "train", lambda r: U("Solve this using Level 5 (Extreme).\nProblem: " + r["question"])),
    lynx=("sahil2801/CodeAlpaca-20k", "default", "train", lambda r: U(io(r))), limo=("GAIR/LIMO", "default", "train", lambda r: U(r["question"])),
    custsvc=("Lakshan2003/customer-support-client-agent-conversations", "default", "train", lambda r: SY(r["instruction"], f"Conversation History:\n{r['conversation_history']}\n\nClient Question:\n{r['client_question']}")))
RAW = dict(football="train.jsonl", textflow="ids.i2c.train.generation.jsonl", limo="limo.jsonl")     # the viewer cannot build these three: read the file itself
assert set(SRC) == set(ADP)


def tokz():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(D + "base")


def prompts():
    tok = tokz(); B = "https://datasets-server.huggingface.co/"
    def get(q):
        for k in range(6):
            try: return json.loads(urllib.request.urlopen(urllib.request.Request(B + q, headers={"User-Agent": "python"}), timeout=90).read())
            except Exception as e: err = e; time.sleep(5 * 2 ** k)
        raise err
    for n, (ds, cfg, sp, f) in SRC.items():
        if os.path.exists(DATA + f"{n}.prompts.json"): continue
        if n in RAW:
            rows = [json.loads(l) for l in urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/datasets/{ds}/resolve/main/{RAW[n]}", headers={"User-Agent": "python"}), timeout=300).read().decode().splitlines() if l.strip()]; random.Random(n).shuffle(rows); get_ = lambda o: rows[o:o + 100]; tot = len(rows)
        else: get_ = lambda o: [x["row"] for x in get(q + f"&offset={o}&length=100")["rows"] if not x.get("truncated_cells")]
        q = f"rows?dataset={urllib.parse.quote(ds, safe='')}&config={cfg}&split={sp}"; tot = tot if n in RAW else get(q + "&offset=0&length=1")["num_rows_total"]; rng = random.Random(n); pages = list(range(0, tot, 100)); rng.shuffle(pages); seen = collections.OrderedDict(); long = 0
        for o in pages[:40]:
            for x in get_(o):
                ms = f(x); ids = tuple(tok(ms).input_ids if isinstance(ms, str) else tok(tok.apply_chat_template(ms, add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids)
                if len(ids) > PMAX: long += 1
                elif ms and (isinstance(ms, str) or ms[-1]["content"]): seen[ids] = 1
            if len(seen) >= 4 * (NTR + NTE): break
        ps = list(seen); rng.shuffle(ps); ps = ps[:NTR + NTE]; json.dump(ps, open(DATA + f"{n}.prompts.json", "w")); print(f"[prompts] {n} rows {tot} kept {len(ps)} of {len(seen)} too long {long} mean tokens {sum(map(len, ps)) / len(ps):.0f}", flush=True)


def gen(names):
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    tok = tokz(); llm = LLM(D + "base", dtype="bfloat16", enable_lora=True, max_lora_rank=64, max_loras=1, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    for i, n in enumerate(names):
        ps = json.load(open(DATA + f"{n}.prompts.json")); P = lambda x: [dict(prompt_token_ids=p) for p in x]; sp = lambda t: SamplingParams(temperature=t, top_p=1. if t == 0 else 0.95, max_tokens=CAP, seed=0)
        go = lambda x, t, l: [list(o.outputs[0].token_ids) + ([128009] if o.outputs[0].finish_reason == "stop" and not set(o.outputs[0].token_ids[-1:]) & set(EOS) else []) for o in llm.generate(P(x), sp(t), lora_request=l)]
        l = LoRARequest(n, i + 1, D + "adapters/" + n); g, s, b = go(ps, 0., l), go(ps[:NTR], 0.7, l), go(ps[:64], 0., None); json.dump(dict(prompts=ps, greedy=g, sampled=s), open(DATA + f"{n}.rows.tmp", "w")); os.rename(DATA + f"{n}.rows.tmp", DATA + f"{n}.rows.json")
        print(f"[gen] {n} mean answer {sum(map(len, g)) / len(g):.0f} (base {sum(map(len, b)) / len(b):.0f}), at the cap {sum(len(x) >= CAP for x in g) / len(g):.2f}, under 8 tokens {sum(len(x) < 8 for x in g) / len(g):.2f}, same first 16 tokens as base {sum(x[:16] == y[:16] for x, y in zip(g, b)) / len(b):.2f} | " + repr(tok.decode(g[0]))[:260], flush=True)
    llm.llm_engine.engine_core.shutdown(); os._exit(0)      # without the shutdown the engine process keeps the GPU


def feats(names):
    import numpy as np, torch; from safetensors import safe_open; from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(D + "base", dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval(); par = dict(m.named_parameters()); orig = {}; F = D + "feats5/"
    for n in names:
        t1 = time.time()
        while not os.path.exists(DATA + f"{n}.rows.json"):
            if time.time() - t1 > 1200: sys.exit(f"no answers for {n}")
            time.sleep(5)
        t0 = time.time(); R = json.load(open(DATA + f"{n}.rows.json")); c = json.load(open(D + f"adapters/{n}/adapter_config.json")); assert not c.get("use_rslora") and not c.get("use_dora") and not c.get("rank_pattern") and not c.get("modules_to_save")
        for k, w in orig.items(): par[k].data.copy_(w.cuda())
        sf = safe_open(D + f"adapters/{n}/adapter_model.safetensors", "pt", device="cuda"); used = 0
        for k in sf.keys():
            if ".lora_A." not in k: assert ".lora_B." in k, k; continue
            t = k.replace("base_model.model.", "").replace(".lora_A.weight", ".weight"); orig.setdefault(t, par[t].data.cpu().clone()); used += 1
            par[t].data.copy_((par[t].data.float() + c["lora_alpha"] / c["r"] * sf.get_tensor(k.replace("lora_A", "lora_B")).float() @ sf.get_tensor(k).float()).bfloat16())
        P, g, s = R["prompts"], R["greedy"], R["sampled"]; parts = dict(train=[(p, y) for p, y in zip(P[:NTR], g)] + list(zip(P[:NTR], s)), test=list(zip(P[NTR:], g[NTR:]))); parts = {k: [(p, y) for p, y in v if len(y) > 7] for k, v in parts.items()}
        tot = sum(len(p) + len(y) for v in parts.values() for p, y in v); mm = np.memmap(F + n + ".bin", dtype=np.uint16, mode="w+", shape=(tot, 5 * 4096)); meta = dict(train=[], test=[]); off = ag = nt = 0
        with torch.no_grad():
            for part, v in parts.items():
                for p, y in v:
                    ids = torch.tensor([p + y]).cuda(); o = m(ids, output_hidden_states=True, use_cache=False); L = ids.shape[1]; mm[off:off + L] = torch.cat([o.hidden_states[j][0] for j in HS], -1).view(torch.int16).cpu().numpy().view(np.uint16)
                    if part == "test": ag += int((o.logits[0, len(p) - 1:L - 1].argmax(-1) == ids[0, len(p):]).sum()); nt += len(y)
                    meta[part].append(dict(off=off, L=L, P=len(p), ids=p + y)); off += L
        mm.flush(); del mm; json.dump(dict(ntok=tot, **meta), open(F + n + ".json.tmp", "w")); os.rename(F + n + ".json.tmp", F + n + ".json")
        print(f"[feats] {n} maps {used} train {len(meta['train'])} test {len(meta['test'])} tokens {tot} greedy agreement {ag / nt:.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": dict(prompts=prompts, gen=lambda: gen(sys.argv[2:]), feats=lambda: feats(sys.argv[2:]))[sys.argv[1]]()
