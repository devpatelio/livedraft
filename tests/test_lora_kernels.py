"""The LoRA kernel settings we ship, and the parts of their benchmark that need no GPU."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

HERE = Path(__file__).parents[1] / "lora_kernels"
spec = importlib.util.spec_from_file_location("lora_bench", HERE / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

TINY = SimpleNamespace(hidden_size=16, intermediate_size=40, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8)


def test_the_adapter_changes_nothing_but_has_every_layer(tmp_path):
    bench.write_adapter(tmp_path, TINY, rank=4)
    t = load_file(tmp_path / "adapter_model.safetensors")
    assert len(t) == 2 * 7 * 2
    for name, x in t.items():
        assert x.any() == ("lora_A" in name), name
    at = lambda m, ab: t[f"base_model.model.model.layers.1.{m}.lora_{ab}.weight"].shape
    assert (at("self_attn.q_proj", "A"), at("self_attn.q_proj", "B")) == ((4, 16), (32, 4))
    assert at("self_attn.v_proj", "B") == (16, 4)
    assert (at("self_attn.o_proj", "A"), at("self_attn.o_proj", "B")) == ((4, 32), (16, 4))
    assert (at("mlp.down_proj", "A"), at("mlp.down_proj", "B")) == ((4, 40), (16, 4))
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["peft_type"] == "LORA" and config["r"] == 4 and len(config["target_modules"]) == 7


def test_head_size_is_worked_out_when_the_model_does_not_give_it(tmp_path):
    config = SimpleNamespace(**{k: v for k, v in vars(TINY).items() if k != "head_dim"})
    bench.write_adapter(tmp_path, config, rank=2)
    t = load_file(tmp_path / "adapter_model.safetensors")
    assert t["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (16, 2)


def test_only_steps_with_every_request_running_are_timed():
    steps = [(0.0, [0, 0]), (1.0, [9, 3]), (2.0, [12, 9]), (3.0, [20, 15]), (4.0, [30, 22]), (5.0, [31, 40])]
    # both requests have started by 2.0 s (21 tokens); one reaches 30 tokens at 4.0 s (52 tokens)
    assert bench.full_batch_rate(steps, start=8, stop=30) == pytest.approx((52 - 21) / 2.0)


def test_a_batch_that_never_fills_is_an_error():
    with pytest.raises(ValueError):
        bench.full_batch_rate([(0.0, [0, 0]), (1.0, [50, 0])], start=8, stop=30)


@pytest.mark.parametrize("path", sorted(HERE.glob("*/*.json")), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_settings_have_what_vllm_looks_up(path):
    shrink = path.name.endswith("_SHRINK.json")
    for slices in json.loads(path.read_text()).values():
        for n in ("1", "2", "3") if path.parent.name == "h100" else ("1",):
            for by_k in slices[n].values():
                for by_n in by_k.values():
                    for c in by_n.values():
                        assert {"block_m", "block_n", "block_k", "num_warps", "num_ctas", "num_stages"} <= set(c)
                        assert ("split_k" in c and "group_size_m" in c) == shrink


def test_there_are_settings_for_both_kernels():
    assert {p.name.split("HBM3_")[1] for p in (HERE / "h100").glob("*.json")} == {
        "SHRINK.json", "EXPAND_TRUE.json", "EXPAND_FALSE.json"}
