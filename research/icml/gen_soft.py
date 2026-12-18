"""gen_soft.py [adapters...]: the target's top-16 next-token distribution (Qwen3-8B + the adapter that wrote the answer) at every output position of the cached
feats5 answers, for online distillation in simulation. Writes W/soft16/<adapter>_{i,p}.npy, rows aligned with feats5/<adapter>.bin (prompt rows stay empty):
i int32 [ntok, 16] token ids, p float16 [ntok, 16] log-probabilities. Also prints how often the target's top-1 equals the cached token (greedy answers: ~all)."""
import json, os, sys, time
sys.path.insert(0, "/mnt/work/dev_patel/lora_research/specdecode/probe/pool"); sys.path.insert(0, "/home/dev_patel/lora_research")
import numpy as np, torch
from tg import IDS, W
from specdecode import manifest
from transformers import AutoModelForCausalLM
from peft import PeftModel
TOP = 16; O = W + "soft16/"; os.makedirs(O, exist_ok=True); path = {e.id: e.path for e in manifest.load()}
names = sys.argv[1:] or ["remora", "medical", "esgpt", "homeomix", "magicoder", "worker", "thinksafe", "torch", "threads", "thinking", "reasongen", "inquirer", "tmf",
                         "ifollow", "pirate", "json", "terse", "chinese", "homeopure", "codegrpo", "french"]      # fleet_stream.build's adapters
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval(); t0 = time.time()
for n in names:
    if os.path.exists(O + f"{n}_p.npy"): continue
    meta = json.load(open(W + f"feats5/{n}.json")); aid = IDS.get(n, "style_" + n)
    model = PeftModel.from_pretrained(base, path[aid]).eval()
    I = np.zeros((meta["ntok"], TOP), dtype=np.int32); Pp = np.zeros((meta["ntok"], TOP), dtype=np.float16); agree = tot = 0
    with torch.inference_mode():
        for part in ("train", "test"):
            for s in meta[part]:
                ids = torch.tensor(s["ids"], device="cuda")[None]; P, L = s["P"], s["L"]
                h = model.base_model.model.model(input_ids=ids).last_hidden_state[0, P - 1:L - 1]
                lp = model.base_model.model.lm_head(h).float().log_softmax(-1); v, i = lp.topk(TOP, -1)
                I[s["off"] + P:s["off"] + L] = i.cpu().numpy(); Pp[s["off"] + P:s["off"] + L] = v.cpu().numpy().astype(np.float16)
                agree += int((i[:, 0] == ids[0, P:L]).sum()); tot += L - P
    np.save(O + f"{n}_i.npy", I); np.save(O + f"{n}_p.npy", Pp); base = model.unload()
    print(f"[soft] {n}: {tot} output tokens, target top-1 = cached token {100 * agree / tot:.1f}%, {time.time() - t0:.0f}s", flush=True)
