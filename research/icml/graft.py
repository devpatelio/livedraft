"""Adapter inheritance: run the request's own target LoRA inside the shared drafter.

DFlash's layers have the target's shapes, so a target adapter's update B_l A_l for module m of target layer l can act on module m of a
drafter layer d. The shared, learned part is small: one scalar per (d, m, l) and, optionally, a low-rank map of the residual stream on each
side of drafter layer d. An adapter that was never trained on gets its own drafter update from its weights alone."""
import json, os, torch, torch.nn as nn
from safetensors import safe_open

MODS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
READS = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}  # input is the residual stream
WRITES = {"o_proj", "down_proj"}                                # output is the residual stream


def load_adapter(path, device="cpu", dtype=torch.bfloat16):
    """{module: (A [R, in], B [out, R], layer of each rank [R])}, ranks of all target layers concatenated, B scaled by alpha/r."""
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    assert not (cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern")), path
    f = safe_open(os.path.join(path, "adapter_model.safetensors"), "pt", device=str(device))
    parts = {}
    for k in f.keys():
        if ".lora_A." not in k:
            continue
        stem = k.split(".lora_A.")[0]
        mod, layer = stem.split(".")[-1], int(stem.split("layers.")[1].split(".")[0])
        if mod in MODS:
            parts.setdefault(mod, []).append((layer, f.get_tensor(k), f.get_tensor(k.replace("lora_A", "lora_B"))))
    s, out = cfg["lora_alpha"] / cfg["r"], {}
    for mod, p in parts.items():
        p.sort(key=lambda x: x[0])
        out[mod] = (torch.cat([a for _, a, _ in p]).to(dtype), (torch.cat([b for _, _, b in p], 1).float() * s).to(dtype),
                    torch.cat([torch.full((a.shape[0],), l, device=a.device) for l, a, _ in p]))
    return out


class Bridge(nn.Module):
    """x + P Q x, the identity at the start of training."""
    def __init__(self, d, r):
        super().__init__()
        self.Q, self.P = nn.Parameter(torch.randn(r, d) / d ** 0.5), nn.Parameter(torch.zeros(d, r))

    def forward(self, x):
        return x + (x @ self.Q.T.to(x.dtype)) @ self.P.T.to(x.dtype)


class Graft(nn.Module):
    def __init__(self, base, mod, state, n_layers, inp=None, out=None):
        super().__init__()
        self.base, self.mod, self.alpha = base, mod, nn.Parameter(torch.zeros(n_layers))
        self.inp, self.out = inp, out
        self.state = [state]  # shared {"cur": adapter dict or None}, kept out of the module tree

    def forward(self, x):
        y, cur = self.base(x), self.state[0]["cur"]
        if not cur or self.mod not in cur:
            return y
        A, B, layer = cur[self.mod]
        z = self.inp(x) if self.inp is not None else x
        z = ((z.to(A.dtype) @ A.T) * self.alpha[layer].to(A.dtype)) @ B.T
        return y + (self.out(z) if self.out is not None else z).to(y.dtype)


def attach(drafter, n_target_layers=36, bridge=0, hidden=4096, device="cuda"):
    """Wrap every attention and MLP projection. Returns (state, alphas, bridge parameters); set state["cur"] before each forward."""
    state, al, br = {"cur": None}, [], []
    for layer in drafter.layers:
        i, o = (Bridge(hidden, bridge).to(device), Bridge(hidden, bridge).to(device)) if bridge else (None, None)
        if bridge:
            br += [*i.parameters(), *o.parameters()]
        for parent in (layer.self_attn, layer.mlp):
            for mod in MODS:
                if hasattr(parent, mod):
                    g = Graft(getattr(parent, mod), mod, state, n_target_layers, i if mod in READS else None, o if mod in WRITES else None).to(device)
                    setattr(parent, mod, g)
                    al.append(g.alpha)
    return state, al, br
