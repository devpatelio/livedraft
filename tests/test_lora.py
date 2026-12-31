"""Rank-aware LoRA memory, without a GPU."""

from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from livedraft import lora
from livedraft.lora import adaptive, loader, mapping, pages
from livedraft.lora.loader import Limit, Pool, pack, runs


def test_adapters_take_pages_in_a_row_when_they_can():
    pool = Pool(8)
    assert pool.take("a", 2, None) == [0, 1]
    assert pool.take("b", 1, None) == [2]
    assert pool.take("c", 2, None) == [3, 4]
    pool.release("b")
    assert pool.take("d", 3, None) == [5, 6, 7]  # not 2, 5, 6
    assert pool.take("e", 1, None) == [2]


def test_the_adapter_used_longest_ago_loses_its_pages():
    pool, evicted = Pool(4), []
    for a in "abcd":
        pool.take(a, 1, evicted.append)
    pool.touch("a")
    pool.take("e", 2, evicted.append)
    assert evicted == ["b", "c"] and set(pool.held) == {"a", "d", "e"}
    assert sorted(p for held in pool.held.values() for p in held) == [0, 1, 2, 3]


def test_an_adapter_the_batch_uses_never_loses_its_pages():
    pool, evicted = Pool(3), []
    for a in "abc":
        pool.take(a, 1, evicted.append)
    pool.in_use = {"a", "b"}
    pool.take("d", 1, evicted.append)
    assert evicted == ["c"]
    pool.in_use = {"a", "b", "d"}
    with pytest.raises(RuntimeError, match="LIVEDRAFT_LORA_PAGES"):
        pool.take("e", 1, evicted.append)


def test_warmup_adapter_ids_do_not_pin_runtime_pages():
    pool = Pool(2)
    pool.in_use = {1}
    deactivated = []
    manager = NS(_active_adapters={1: None}, deactivate_adapter=deactivated.append)
    state = NS(manager=manager, pool=pool, ready=False)
    loader.Loader.start(state)
    pool.take(1, 2, deactivated.append)
    pool.take(2, 2, deactivated.append)
    assert state.ready and deactivated == [1, 1]


def test_runs():
    assert runs([5, 6, 9, 10, 11, 2]) == [(0, 5, 2), (2, 9, 3), (5, 2, 1)]
    assert runs([]) == []


@pytest.mark.parametrize("rank", [8, 16, 40])
def test_a_packed_adapter_fills_its_pages(rank):
    """Copy a packed adapter into scattered pages, read it back through the page table, and get the same matrices."""
    a, b = torch.randn(rank, 6).bfloat16(), torch.randn(5, rank).bfloat16()
    flat, layout = pack({("m", 0): (a, b)}, {("m", 0): (64, 6, 5)}, pin=False)
    n = layout[0][2]
    assert n == -(-rank // 16)
    layer = NS(lora_pools=[(torch.zeros(9, 16, 6).bfloat16(), torch.zeros(9, 5, 16).bfloat16())])
    mine = [7, 2, 3, 0][:n]
    for run in runs(mine):
        dst, src = loader.Loader.copies(NS(layers={"m": layer}), flat, layout, run)
        for d, s in zip(dst, src):
            d.copy_(s)
    pool_a, pool_b = layer.lora_pools[0]
    got_a, got_b = pool_a[mine].reshape(-1, 6), pool_b[mine].permute(1, 0, 2).reshape(5, -1)
    assert torch.equal(got_a[:rank], a) and torch.equal(got_b[:, :rank], b)
    assert not got_a[rank:].any() and not got_b[:, rank:].any()


def test_an_adapter_that_does_not_fit_the_model_is_refused():
    a, b = torch.zeros(32, 6), torch.zeros(5, 32)
    with pytest.raises(ValueError, match="m"):
        pack({("m", 0): (a, b)}, {("m", 0): (16, 6, 5)}, pin=False)
    with pytest.raises(ValueError, match="m"):
        pack({("m", 0): (a, b)}, {("m", 0): (64, 7, 5)}, pin=False)


def test_an_adapter_that_changes_the_output_layer_is_refused():
    manager = NS(_get_lora_layer_weights=lambda model, name: name == "lm_head")
    with pytest.raises(ValueError, match="output layer"):
        loader.Loader.weights_of(NS(manager=manager, layers={}, others={"lm_head": None}), None)


class Manager:
    """Like vLLM's LoRAModelManager."""

    def __init__(self, target_modules=None):
        self.model = NS(modules=lambda: [NS(), NS(embedding_modules={"embed_tokens": "embed_tokens", "lm_head": "lm_head"})])
        self.lora_config = NS(target_modules=target_modules)
        self.supported_lora_modules = ["qkv_proj", "lm_head", "embed_tokens"]
        self.created = []

    def _create_lora_modules(self):
        self.created = list(self.lora_config.target_modules or self.supported_lora_modules)


def test_layers_that_cannot_be_paged_get_no_memory():
    cls = type("M", (Manager,), {"_create_lora_modules": Manager._create_lora_modules})
    lora.skip_embeddings(cls)
    m = cls()
    m._create_lora_modules()
    assert m.created == ["qkv_proj"] and m.supported_lora_modules == ["qkv_proj"]
    with pytest.raises(RuntimeError, match="lm_head"):
        cls(["q_proj", "lm_head"])._create_lora_modules()


def test_a_layer_keeps_its_shape_but_not_its_memory(monkeypatch):
    monkeypatch.setattr(pages, "count", 3)
    monkeypatch.setattr(pages, "table", None)
    layer = NS(lora_a_stacked=(torch.zeros(1, 1, 32, 6),), lora_b_stacked=(torch.zeros(1, 1, 5, 32),))
    pages.make_pool(layer, 64)
    a, b = layer.lora_a_stacked[0], layer.lora_b_stacked[0]
    assert a.shape == (64, 1, 32, 6) and b.shape == (64, 1, 5, 32)
    assert a.untyped_storage().nbytes() == 3 * 16 * 6 * 4 and b.untyped_storage().nbytes() == 3 * 16 * 5 * 4
    assert pages.table.shape == (64, 2) and pages.is_paged(layer.lora_a_stacked)
    assert layer.lora_pools[0][0].data_ptr() == a.data_ptr()


# ---- batches never need more pages than there are


def request(adapter, n):
    Limit._known[adapter, "x"] = n
    return NS(lora_request=NS(lora_int_id=adapter, lora_path="x", lora_name=str(adapter)) if adapter else None)


def test_requests_wait_for_pages(monkeypatch):
    monkeypatch.setattr(pages, "count", 10)
    running = [request(1, 4), request(1, 4)]
    waiting = [request(2, 8), request(1, 4), request(3, 2), request(0, 0), request(4, 4), request(5, 5), request(3, 2)]
    assert Limit.too_many(running, waiting) == [waiting[0], waiting[5]]


class Queue(deque):
    def remove_requests(self, requests):
        keep = [r for r in self if not any(r is x for x in requests)]
        self.clear()
        self.extend(keep)

    prepend_request = deque.appendleft


def test_waiting_requests_keep_their_place(monkeypatch):
    monkeypatch.setattr(pages, "count", 10)
    monkeypatch.setattr(Limit, "loader", NS(arrived=lambda a: None))

    class Scheduler:
        lora_config, scheduler_config = NS(), NS(max_num_seqs=64)

        def __init__(self):
            self.running, self.waiting, self.kv_holding_waiting = [request(1, 4)], Queue(), Queue()

        def add_request(self, r):
            self.waiting.append(r)

        def schedule(self):
            self.running += self.waiting
            self.waiting.clear()

    loader.limit_batches(Scheduler)
    s, big, small = Scheduler(), [request(2, 8), request(6, 7)], request(3, 2)
    for r in (big[0], small, big[1]):
        s.add_request(r)
    s.schedule()
    assert small in s.running and list(s.waiting) == big
    s.running = []
    s.schedule()
    assert s.running == [big[0]] and list(s.waiting) == [big[1]]


def test_pages_come_from_the_adapter_config(tmp_path, monkeypatch):
    monkeypatch.setattr(Limit, "loader", NS(max_rank=256))
    (tmp_path / "adapter_config.json").write_text('{"r": 8, "rank_pattern": {"q_proj": 40}}')
    assert Limit.pages_of(NS(lora_int_id=901, lora_path=str(tmp_path))) == 3
    assert Limit.pages_of(NS(lora_int_id=902, lora_path="/nowhere")) == 16  # unknown: the most it could be


def test_a_pool_must_hold_the_largest_adapter():
    config = NS(lora_config=NS(max_lora_rank=256), parallel_config=NS(world_size_across_dp=1))
    lora.check(config, 16)
    with pytest.raises(RuntimeError, match="at least 16"):
        lora.check(config, 15)
    config.lora_config.max_lora_rank = 20
    with pytest.raises(RuntimeError, match="multiple of 16"):
        lora.check(config, 16)


def test_adaptive_verification_is_allowed_with_lora():
    class Config:
        lora_config = "lora"

        def _validate_adaptive_verification(self):
            self.seen = self.lora_config
            if self.seen is not None:
                raise ValueError("not compatible with LoRA")

    lora.allow_adaptive_verification(Config)
    c = Config()
    c._validate_adaptive_verification()
    assert c.seen is None and c.lora_config == "lora"


# ---- which token belongs to which adapter


def test_tokens_find_their_adapter():
    meta = lambda: NS(
        token_lora_mapping=torch.zeros(16, dtype=torch.int64), token_indices_sorted_by_lora_ids=torch.zeros(16, dtype=torch.int64),
        active_lora_ids=torch.zeros(4, dtype=torch.int64), num_tokens_per_lora=torch.zeros(4, dtype=torch.int32),
        lora_token_start_loc=torch.zeros(5, dtype=torch.int32), no_lora_flag_cpu=torch.zeros(1, dtype=torch.bool),
        num_active_loras_cpu=torch.zeros(1, dtype=torch.int32), captured_lora_counts=[2, 4],
    )
    index = lambda: torch.zeros(16, dtype=torch.int64)
    w = NS(is_prefill=False, indices_len=[0] * 4, _token_lora_indices=index(), _embeddings_indices=index(), _sampler_indices=index(),
           _sampler_indices_padded=index(), token_mapping_meta=meta(), prompt_mapping_meta=meta())
    # four requests with 2, 1, 3 and 1 tokens; the third has no adapter
    mapping.fill(w, np.array([1, 0, -1, 1]), torch.tensor([0, 2, 3, 6, 7], dtype=torch.int32), 7, 3, 100)
    m = w.token_mapping_meta
    assert m.token_lora_mapping[:7].tolist() == [1, 1, 0, -1, -1, -1, 1]
    assert m.active_lora_ids[:3].tolist() == [-1, 0, 1] and m.num_tokens_per_lora[:3].tolist() == [3, 1, 3]
    assert m.token_indices_sorted_by_lora_ids[:7].tolist() == [3, 4, 5, 2, 0, 1, 6] and m.lora_token_start_loc[:4].tolist() == [0, 3, 4, 7]
    assert w._sampler_indices[:4].tolist() == [1, 0, -1, 1] and w._sampler_indices_padded[:4].tolist() == [4, 1, 14, 7]
    assert m.num_active_loras_cpu[0] == 4 and not m.no_lora_flag_cpu[0]
    mapping.fill(w, np.array([-1, -1]), torch.tensor([0, 2, 3], dtype=torch.int32), 3, 3, 100)
    assert m.no_lora_flag_cpu[0] and m.num_active_loras_cpu[0] == 0


# ---- adaptive verification


def test_few_requests_do_not_make_tokens_expensive():
    curve = np.array([1.0] + [10 + 0.8 * min(t, 64) + 0.02 * max(0, t - 64) for t in range(1, 513)])
    cost = adaptive.step_costs(curve, 8, 64)
    assert cost[8] == cost[64] == curve[8]  # up to 64 tokens, only the 8 requests count
    assert cost[128] - cost[64] == pytest.approx(curve[128] - curve[64])
    full = adaptive.step_costs(curve, 64, 64)
    assert np.array_equal(full[64:], curve[64:])  # with 64 requests it is vLLM's curve
