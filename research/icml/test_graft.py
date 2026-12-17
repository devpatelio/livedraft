import json, types, torch, torch.nn as nn
from safetensors.torch import save_file
from graft import MODS, attach, load_adapter

H, I, L, r = 16, 48, 3, 2
DIM = dict(q_proj=(H, H), k_proj=(H, H // 2), v_proj=(H, H // 2), o_proj=(H, H), gate_proj=(H, I), up_proj=(H, I), down_proj=(I, H))


def adapter(d, mods=MODS):
    t = {}
    for l in range(L):
        for m in mods:
            s = f"base_model.model.model.layers.{l}.{'self_attn' if DIM[m][0] == H and m[0] in 'qkvo' else 'mlp'}.{m}"
            t[s + ".lora_A.weight"], t[s + ".lora_B.weight"] = torch.randn(r, DIM[m][0]), torch.randn(DIM[m][1], r)
    save_file(t, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps(dict(r=r, lora_alpha=4)))
    return t


def drafter():
    n = lambda ms: nn.ModuleDict({m: nn.Linear(*DIM[m], bias=False) for m in ms})
    class P(nn.Module):
        def __init__(s, ms):
            super().__init__()
            for m in ms: setattr(s, m, nn.Linear(*DIM[m], bias=False))
    class Lay(nn.Module):
        def __init__(s): super().__init__(); s.self_attn, s.mlp = P(MODS[:4]), P(MODS[4:])
    d = nn.Module(); d.layers = nn.ModuleList([Lay(), Lay()]); return d


def test_graft_equals_merged_weights(tmp_path):
    t = adapter(tmp_path); d = drafter(); st, al, br = attach(d, L, 0, H, "cpu"); st["cur"] = load_adapter(tmp_path, dtype=torch.float32)
    for layer in d.layers:
        for g in [*layer.self_attn.children(), *layer.mlp.children()]:
            g.alpha.data = torch.randn(L); x = torch.randn(5, DIM[g.mod][0])
            dW = sum(g.alpha[l] * 2.0 * t[k] @ t[k.replace("lora_B", "lora_A")] for l in range(L) for k in t if f"layers.{l}." in k and f".{g.mod}.lora_B" in k)
            assert torch.allclose(g(x), x @ (g.base.weight + dW).T, atol=1e-4)
    assert len(al) == 14 and not br


def test_starts_as_the_plain_drafter_and_learns(tmp_path):
    adapter(tmp_path); d = drafter(); g0 = d.layers[0].self_attn.q_proj; st, al, br = attach(d, L, 4, H, "cpu"); x = torch.randn(5, H); g = d.layers[0].self_attn.q_proj
    st["cur"] = load_adapter(tmp_path, dtype=torch.float32); assert torch.equal(g(x), g0(x))
    g(x).pow(2).sum().backward(); assert g.alpha.grad.abs().sum() > 0
    st["cur"] = None; assert torch.equal(g(x), g0(x))


def test_adapter_without_a_module_leaves_it_alone(tmp_path):
    adapter(tmp_path, ("q_proj", "v_proj")); d = drafter(); st, _, _ = attach(d, L, 4, H, "cpu"); st["cur"] = load_adapter(tmp_path, dtype=torch.float32)
    g = d.layers[0].mlp.gate_proj; g.alpha.data += 1; x = torch.randn(3, H); assert torch.equal(g(x), g.base(x))
