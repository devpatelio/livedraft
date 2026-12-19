"""llama_swap.py feats | score: the paper's adapted-vs-base feature swap (Figure 6b) on the second target, Llama-3.1-8B-Instruct.
feats  base-model hidden states (no adapter) for the same token sequences as each adapter's held-out test rows, written as feats5/<name>@base
score  tau of three DFlash drafters on each adapter's test rows, reading the adapted features (as served) or the base model's features for the same tokens:
       the public drafter, the drafter pooled over all 21 adapters (inherit.py all pooled, TARGET=llama) and the history drafter of the changing fleet (seed 0).
       Also the relative change the adapter makes to the last state the drafter reads (layer 30), per adapter, for the correlation in Figure 6b."""
import json, math, os, sys, time
os.environ.setdefault("TARGET", "llama"); T = os.environ["TARGET"]
from common import *          # configures dfl for Llama
import dfl
from dfl import DF, fetch, load
if T == "llama": from llama_ids import D; HS = (2, 9, 16, 23, 30); H = 4096
else: from gemma_ids import D, HS, H
F = D + "feats5/"; OUT = out("swap"); K = 7


def feats():
    if T == "gemma": import gemma_prep; m = gemma_prep.load_target()
    else: from transformers import AutoModelForCausalLM; m = AutoModelForCausalLM.from_pretrained(D + "base", dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    for n in ALL:
        if os.path.exists(F + n + "@base.json"): continue
        t0 = time.time(); src = load(n); rows = src["test"]; tot = sum(r["L"] for r in rows)
        mm = np.memmap(F + n + "@base.bin.tmp", dtype=np.uint16, mode="w+", shape=(tot, len(HS) * H)); meta = []; off = 0
        with torch.no_grad():
            for r in rows:
                o = m(input_ids=torch.tensor([r["ids"]]).cuda(), output_hidden_states=True, use_cache=False)
                mm[off:off + r["L"]] = torch.cat([o.hidden_states[j][0] for j in HS], -1).view(torch.int16).cpu().numpy().view(np.uint16)
                meta.append(dict(off=off, L=r["L"], P=r["P"], ids=r["ids"])); off += r["L"]
        mm.flush(); del mm; os.rename(F + n + "@base.bin.tmp", F + n + "@base.bin")
        json.dump(dict(ntok=tot, train=[], test=meta), open(F + n + "@base.json.tmp", "w")); os.rename(F + n + "@base.json.tmp", F + n + "@base.json")
        print(f"[swap] feats {n} rows {len(rows)} tokens {tot} {time.time() - t0:.0f}s", flush=True)


def displacement(n):
    """mean over answer tokens of |h_adapted - h_base| / |h_base| at the last layer the drafter reads"""
    load(n); load(n + "@base"); num = den = 0.
    for j, r in enumerate(load(n)["test"]):
        a = torch.from_numpy(np.array(dfl.MM[n][r["off"] + r["P"]:r["off"] + r["L"]]).view(np.int16)).view(torch.bfloat16)[:, (len(HS) - 1) * H:].float()
        b0 = load(n + "@base")["test"][j]; b = torch.from_numpy(np.array(dfl.MM[n + "@base"][b0["off"] + b0["P"]:b0["off"] + b0["L"]]).view(np.int16)).view(torch.bfloat16)[:, (len(HS) - 1) * H:].float()
        num += float((a - b).norm(dim=-1).sum()); den += float(b.norm(dim=-1).sum())
    return num / den


def score():
    while not all(os.path.exists(F + n + "@base.json") for n in ALL): time.sleep(30)
    drafters = dict(public=None, pooled=f"/dev/shm/dev_patel_pool/inh_{T}_all_pooled_k7_s0.pt", history=D + "fleetx_hist_s0.pt")
    if os.environ.get("ONLY"): drafters = {k: v for k, v in drafters.items() if k in os.environ["ONLY"].split(",")}
    while drafters.get("pooled") and not os.path.exists(drafters["pooled"]): time.sleep(30)
    res = dict(disp={n: displacement(n) for n in ALL})
    for name, ck in drafters.items():
        if ck and not os.path.exists(ck): print(f"[swap] no {name} drafter at {ck}", flush=True); continue
        m = DF.make()
        if ck: m.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location="cuda").items()}, strict=False)
        r = {}
        for n in ALL:
            r[n] = {}
            for src in (n, n + "@base"):
                ts = []
                for j in range(len(load(src)["test"])):
                    with torch.autocast("cuda", dtype=torch.bfloat16): ts.append([int(x) for x in tau_from_acc(m.acc(fetch([(src, "test", j)])[0], K))])
                r[n]["adapted" if src == n else "base"] = tau(ts)
        res[name] = r
        drops = [1 - r[n]["base"] / r[n]["adapted"] for n in ALL]; d = [res["disp"][n] for n in ALL]
        rr = float(np.corrcoef(d, drops)[0, 1])
        print(f"[swap] {name}: mean tau drop with base features {100 * np.mean(drops):.1f}% (median {100 * np.median(drops):.1f}%, max {100 * max(drops):.1f}% {ALL[int(np.argmax(drops))]}), "
              f"Pearson r with displacement {rr:.2f} | " + " ".join(f"{n}={100 * x:.1f}" for n, x in zip(ALL, drops)), flush=True)
        del m; torch.cuda.empty_cache()
    json.dump(res, open(OUT + "swap" + ("_" + os.environ["ONLY"].replace(",", "_") if os.environ.get("ONLY") else "") + ".json", "w"))


if __name__ == "__main__": dict(feats=feats, score=score)[sys.argv[1]]()
