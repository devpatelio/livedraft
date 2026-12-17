"""GPU tests (run with py.sh): a fresh RecallDF equals DFlash, and Store.look agrees with a brute-force search."""
import torch, numpy as np, random
from common import *
import recall_lib as RL; from dfl import DF, load, fetch
load("json"); rows = [("json", "train", j) for j in range(12)]; m0 = DF.make(); m = RL.make("hid"); S = RL.Store(7, cap=64)
for j, x in enumerate(rows): S.add(*fetch([x])[0], j // 2)
q = fetch([("json", "test", 0)])[0]; m.ctx = [(S, None, None)]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    assert (m.acc(q, 7) == m0.acc(q, 7)).all(), "zero-initialised recall changes the drafts"
assert (m.last[0] > -1).any(), "nothing was recalled"
ids, h, P = q; c = np.arange(P - 1, min(len(ids) - 1, P + 40))
for how in ("hid", "sfx"):
    m.how = how; m.k_ = 7; sc, tk = m.recall([q], [c]); al = [fetch([x])[0] for x in rows]
    for z, s in enumerate(c):
        best = (-1., None); key = RL.unit(h[s - 1:s, 4 * RL.H:].cuda().view(torch.bfloat16))[0]
        for (i2, h2, p2) in al:
            for j in range(p2 - 2, len(i2) - 1):
                if i2[j + 1] != ids[s]: continue
                if how == "hid": v = float((RL.unit(h2[j:j + 1, 4 * RL.H:].cuda().view(torch.bfloat16))[0][None] @ key[:, None]).float())
                else:
                    v = 0
                    while v < 16 and j - v >= 0 and s - 1 - v >= 0 and i2[j - v] == ids[s - 1 - v]: v += 1
                    v /= 16
                if v >= best[0]: best = (v, [int(i2[j + 2 + d]) if j + 2 + d < len(i2) else -1 for d in range(7)])
        assert abs(best[0] - float(sc[z])) < 5e-3, (how, s, best[0], float(sc[z]))
        if how == "sfx" and best[1]: assert best[1] == tk[z].tolist(), (s, best, tk[z])
m.A.weight.data.normal_(0, 1e-2)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    a = m.acc(q, 7); m.ctx = [None]; b = m.acc(q, 7); assert (a != b).any() and (b == m0.acc(q, 7)).all()
print("recall tests passed")
