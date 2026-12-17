"""Recall drafting: a DFlash block that starts from a recalled draft instead of blank masks.

Store: for every stored position j of a tenant's earlier answers, a key and the K+1 tokens that follow. A block's anchor is token s; the server
already has the target's state at s-1. The best stored j (next token equal to token s) gives K recalled tokens r_1..r_K, and the i-th mask
embedding becomes E[mask] + A E[r_i] + b[score bucket]. A and b start at zero, so the model starts as plain DFlash, and the block has the same
number of tokens as before. Keys: `hid` = cosine of the target's layer-33 state; `sfx` = length of the matching token suffix (up to 16)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import dfl; from dfl import DF, H, NH, NKV, D, MASK
NSUF, NB = 16, 16
unit = lambda x: F.normalize(x.float(), dim=-1).bfloat16()


class Store:
    """Rows of one tenant, grown by add(); arrays double when full."""
    def __init__(s, K, cap=4096, pmap=None, last=None, ways=None, buckets=4093): s.K, s.n, s.pmap, s.last, s.ways, s.buckets = K, 0, pmap, last, ways, buckets; s.dim = pmap[1].shape[1] if pmap else H; s._new(cap)
    def enc(s, x):
        """keys of raw states: unit vectors, after centring and projecting if the store has a map (mean, basis)"""
        x = x.float(); return unit(x if s.pmap is None else (x - s.pmap[0]) @ s.pmap[1])
    def _new(s, c):
        o = (s.key, s.nxt, s.prv, s.pid) if s.n else None
        s.key = torch.empty(c, s.dim, dtype=torch.bfloat16, device="cuda"); s.nxt = torch.empty(c, s.K + 1, dtype=torch.long, device="cuda"); s.prv = torch.empty(c, NSUF, dtype=torch.long, device="cuda"); s.pid = torch.empty(c, dtype=torch.long, device="cuda")
        if o:
            for a, b in zip((s.key, s.nxt, s.prv, s.pid), o): a[:s.n] = b[:s.n]
    def add(s, ids, h, P, pid):
        """ids and target features (5 layers) of one finished answer with prompt length P"""
        a, b = P - 2, len(ids) - 1; c = b - a
        while s.n + c > len(s.key): s._new(2 * len(s.key))
        K = s.K; x = F.pad(ids, (NSUF, K + 1), value=-1); j = torch.arange(a, b); q = slice(s.n, s.n + c)
        s.key[q] = s.enc(h[a:b, 4 * H:].cuda().view(torch.bfloat16)); s.nxt[q] = x[NSUF + 1 + j[:, None] + torch.arange(K + 1)].cuda()
        s.prv[q] = x[NSUF + 1 + j[:, None] - 1 - torch.arange(NSUF)].cuda(); s.pid[q] = pid; s.n += c       # prv: tokens j, j-1, ...
    @torch.no_grad()
    def look(s, key, tok, prev, how, skip=None, lim=None):
        """[q] best score in [0, 1] (-1: nothing) and [q, K] recalled tokens"""
        n = s.n; best = torch.full((len(tok),), -1., device="cuda"); pr = torch.full((len(tok), s.K), -1, device="cuda")
        if not n or not len(tok): return best, pr
        bad = torch.zeros(n, dtype=torch.bool, device="cuda")
        if skip is not None: bad |= s.pid[:n] == skip
        if lim is not None: bad |= s.pid[:n] >= lim
        for q in range(0, len(tok), 128):
            z = slice(q, q + 128); ok = (s.nxt[:n, 0][None] == tok[z, None]) & ~bad[None]
            if how == "hid": sc = (key[z] @ s.key[:n].T).float()
            else:
                run = ok.clone(); sc = torch.zeros(run.shape, device="cuda")
                for d in range(NSUF): run &= s.prv[:n, d][None] == prev[z, d, None]; sc += run
                sc = sc / NSUF + torch.arange(n, device="cuda") * 1e-9      # ties: the most recent
            v, i = sc.masked_fill(~ok, -1.).max(1); hit = v > -1; best[z] = torch.where(hit, v, best[z]); pr[z] = torch.where(hit[:, None], s.nxt[i, 1:], pr[z])
        return best, pr

    @torch.no_grad()
    def top(s, key, tok, prev, how, M, lim=None, skip=None):
        """as look(), the M best rows: scores [q, M] (-1: nothing) and tokens [q, M, K]"""
        n = s.n; Z, T = [], []
        for q in range(0, len(tok), 128):
            z = slice(q, q + 128); ok = s.nxt[:n, 0][None] == tok[z, None]
            if lim is not None: ok = ok & (s.pid[:n] < lim)[None]
            if skip is not None: ok = ok & (s.pid[:n] != skip)[None]
            if s.last is not None: ok = ok & (torch.arange(n, device="cuda") >= n - s.last)[None]
            if s.ways:      # hash table: a bucket keeps its latest `ways` rows, whatever their token
                same = s.nxt[:n, 0][None] % s.buckets == tok[z, None] % s.buckets; ok = ok & (same.flip(1).cumsum(1).flip(1) <= s.ways)
            if how == "hid": sc = (key[z] @ s.key[:n].T).float()
            else:
                run = ok.clone(); sc = torch.zeros(run.shape, device="cuda")
                for d in range(NSUF): run &= s.prv[:n, d][None] == prev[z, d, None]; sc += run
                sc = sc / NSUF + torch.arange(n, device="cuda") * 1e-9
            v, i = sc.masked_fill(~ok, -1.).topk(min(M, n), 1); t = torch.where((v > -1)[..., None], s.nxt[i, 1:], -1)
            if v.shape[1] < M: v = F.pad(v, (0, M - v.shape[1]), value=-1.); t = F.pad(t, (0, 0, 0, M - t.shape[1]), value=-1)
            Z.append(v); T.append(t)
        return torch.cat(Z), torch.cat(T)


class RecallDF(DF):
    how = "hid"; ctx = None      # ctx: per sequence of the next blocks() call, (Store or None, prompt id to skip, store limit)
    def setup(s):
        s.A = nn.Linear(H, H, bias=False).cuda(); nn.init.zeros_(s.A.weight); s.b = nn.Embedding(NB, H).cuda(); nn.init.zeros_(s.b.weight); return s
    def recall(s, seqs, starts):
        S, T = [], []
        for (ids, h, P), st, c in zip(seqs, starts, s.ctx or [None] * len(seqs)):
            if c is None or c[0] is None: S.append(torch.full((len(st),), -1., device="cuda")); T.append(torch.full((len(st), s.k_), -1, device="cuda")); continue
            x = F.pad(ids, (NSUF, 0), value=-2); t = torch.from_numpy(st); key = unit(h[t - 1, 4 * H:].cuda().view(torch.bfloat16)); prev = x[NSUF + t[:, None] - 1 - torch.arange(NSUF)].cuda()
            a, b = c[0].look(key, ids[t].cuda(), prev, s.how, c[1], c[2]); S.append(a); T.append(b)
        return torch.cat(S), torch.cat(T)
    def blocks(s, seqs, starts, k):
        """dfl.DF.blocks with recalled tokens added to the mask embeddings"""
        s.k_ = k; B = len(seqs); Ls = [len(x[0]) for x in seqs]; A = max(Ls); Ms = [len(x) for x in starts]; M = max(Ms); b = k + 1
        h = torch.cat([x[1] for x in seqs]).pin_memory().cuda(non_blocking=True).view(torch.bfloat16); bi = torch.from_numpy(np.repeat(np.arange(B), Ls)).cuda(); pi = torch.from_numpy(np.concatenate([np.arange(l) for l in Ls])).cuda()
        ids = torch.full((B, A + b + 1), -1); st = torch.full((B, M), -1)
        for i, x in enumerate(seqs): ids[i, :Ls[i]] = x[0]
        for i, x in enumerate(starts): st[i, :Ms[i]] = torch.from_numpy(x)
        ids, st = ids.cuda(), st.cuda(); ok = st >= 0; s0 = st.clamp(min=0); ctx = torch.zeros(B, A, H, device="cuda", dtype=torch.bfloat16).index_put((bi, pi), s.hidden_norm(s.fc(h)).bfloat16())
        tok = torch.full((B, M, b), MASK, device="cuda"); tok[:, :, 0] = ids.gather(1, s0).clamp(min=0); x = s.E[0][tok]
        sc, rt = s.recall(seqs, starts); s.last = (sc, rt); hit = (rt >= 0)
        add = (s.A(s.E[0][rt.clamp(min=0)].float()) + s.b((sc.clamp(0, 1) * (NB - 1)).round().long())[:, None]) * hit[..., None]
        full = torch.zeros(B, M, k, H, device="cuda", dtype=add.dtype); full[ok] = add; x = torch.cat([x[:, :, :1], x[:, :, 1:] + full.to(x.dtype)], 2).view(B, M * b, H)
        pos = (s0[:, :, None] + torch.arange(b, device="cuda")).view(B, M * b); apos = torch.arange(A, device="cuda")[None].expand(B, A)
        mc = (apos[:, None, :] < s0[:, :, None]).repeat_interleave(b, 1); own = torch.eye(M, dtype=torch.bool, device="cuda").repeat_interleave(b, 0).repeat_interleave(b, 1)[None].expand(B, M * b, M * b); mask = torch.cat([mc, own], -1)[:, None]; R = NH // NKV
        for l in s.layers:
            t = l.self_attn; z = l.input_layernorm(x); q = s.rope(t.q_norm(t.q_proj(z).view(B, M * b, NH, D)), pos)
            kk = torch.cat([s.rope(t.k_norm(t.k_proj(ctx).view(B, A, NKV, D)), apos), s.rope(t.k_norm(t.k_proj(z).view(B, M * b, NKV, D)), pos)], 1); v = torch.cat([t.v_proj(ctx), t.v_proj(z)], 1).view(B, A + M * b, NKV, D)
            kk, v = [y.transpose(1, 2).repeat_interleave(R, 1).to(q.dtype) for y in (kk, v)]
            x = x + t.o_proj(F.scaled_dot_product_attention(q.transpose(1, 2), kk, v, attn_mask=mask).transpose(1, 2).reshape(B, M * b, NH * D)); x = x + l.mlp(l.post_attention_layernorm(x))
        x = s.norm(x).view(B, M, b, H)[:, :, 1:][ok]; tp = s0[:, :, None] + 1 + torch.arange(k, device="cuda"); return x, ids.gather(1, tp.view(B, -1)).view(B, M, k)[ok]


def make(how="hid"):
    """RecallDF with the public DFlash weights"""
    m = DF.make(); m.__class__ = RecallDF; m.how = how; return m.setup()
