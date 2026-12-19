"""Shared by the DFlash experiments on cached target features: adapter sets, one training step, scoring."""
import os, sys, math, random
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/mnt/work/dev_patel/lora_research/specdecode/probe/pool"]
import numpy as np, torch
from tg import HALF, IDS, W
from pcommon import tau_from_acc

LLAMA = os.environ.get("TARGET") == "llama"      # second target: Llama-3.1-8B-Instruct with its own DFlash drafter, adapters and cached features
if LLAMA:
    import dfl; from llama_ids import ADP, D
    W = D; dfl.W, dfl.CK, dfl.BASE, dfl.MASK = D, D + "drafter/", D + "base/", 128002
GEMMA = os.environ.get("TARGET") == "gemma"      # third target: Gemma-4-12B-it with its own DFlash drafter (another model family)
if GEMMA:
    import dfl, gemma_ids as gi; ADP, D = gi.ADP, gi.D
    W = D; dfl.W, dfl.CK, dfl.BASE, dfl.MASK, dfl.H, dfl.I, dfl.NT = D, D + "drafter/", gi.BASE, gi.MASK, gi.H, 7680, len(gi.HS)
    dfl.EKEY = dfl.UKEY = "model.language_model.embed_tokens.weight"; dfl.SOFTCAP = 30.; dfl.ESCALE = float(os.environ.get("ESCALE", gi.H ** 0.5))   # the drafter drafts slightly better with the embedding scaled as in Gemma (gemma_prep.py check)
POOL, ICML = "/mnt/work/dev_patel/lora_research/specdecode/probe/pool/", "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/"
STY = ["json", "chinese", "french", "pirate", "terse"]; PUB = HALF[0] + HALF[1]; ALL = list(ADP) if LLAMA or GEMMA else PUB + STY


def out(d): d = ("llama_" if LLAMA else "gemma_" if GEMMA else "") + d; os.makedirs(ICML + d, exist_ok=True); return ICML + d + "/"


def step(m, opt, ps, batch, K, mb=8, before=None):
    """One update on (adapter, part, index) rows; returns the loss. `before` sees the gradients after clipping."""
    from dfl import fetch, micro
    opt.zero_grad(set_to_none=True); n = tot = 0.
    for g in micro(fetch(batch), mb):
        with torch.autocast("cuda", dtype=torch.bfloat16): l, c = m.loss(g, K)
        l.backward(); n += c; tot += float(l.detach())
    G = [p.grad for p in ps if p.grad is not None]; torch._foreach_div_(G, n); torch.nn.utils.clip_grad_norm_(G, 1.0, foreach=True)
    if before: before()
    opt.step(); return tot / n


def score_row(m, K, a, part, j):
    from dfl import fetch
    with torch.autocast("cuda", dtype=torch.bfloat16): return [int(x) for x in tau_from_acc(m.acc(fetch([(a, part, j)])[0], K))]


def tau(ts): return sum(a for a, _ in ts) / sum(b for _, b in ts) if ts else float("nan")
def gmean(v): v = list(v); return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")
def lr_at(i, n, lr): return lr * min(1, (i + 1) / 20) * (0.5 + 0.5 * math.cos(math.pi * i / n))
