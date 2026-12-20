"""xlive_trace.py <seed>   (TARGET=llama or gemma): the simulation's changing fleet (fleet_stream.build) as a trace a live server can replay.
Same requests in the same order as lorafleet.py: 6 adapters of the history from the start, the others arriving one by one, three replaced by a new version.
Prompts go as token ids (they already hold the chat template and BOS), greedy, at most 384 new tokens. Arrival times are a Poisson process at one request
per unit of time; replay with --speed <requests per second>. Writes data/fleet_trace/<target>_s<seed>/trace.jsonl and stream.json (who arrives when)."""
import json, os, random, sys
import fleet_stream
from common import W
T, seed = os.environ["TARGET"], int(sys.argv[1]); MLEN = 4096 if T == "llama" else 2048
S, H, N, HR, AL, upd = fleet_stream.build(seed, 3600); rng = random.Random(4000 + seed); M = {}
O = f"/mnt/work/dev_patel/lora_research/data/fleet_trace/{T}_s{seed}/"; os.makedirs(O, exist_ok=True); t = 0.; first = {}
with open(O + "trace.jsonl", "w") as f:
    for i, (ten, a, p, j, n) in enumerate(S):
        if a not in M: M[a] = json.load(open(W + f"feats5/{a}.json"))
        s = M[a][p][j]; ids = s["ids"][:s["P"]]; first.setdefault(a, i)
        f.write(json.dumps(dict(t=t, tenant=ten, adapter=a, part=p, row=j, nth=n, max_tokens=min(384, MLEN - len(ids) - 8), prompt=ids)) + "\n"); t += rng.expovariate(1.)
json.dump(dict(target=T, seed=seed, n=len(S), history=H, arrivals=N, updates=upd, first_request=first, adapters=AL), open(O + "stream.json", "w"), indent=1)
print(f"[xlive_trace] {T} s{seed}: {len(S)} requests, {len(set(a for _, a, *_ in S))} adapters, history {H} -> {O}")
