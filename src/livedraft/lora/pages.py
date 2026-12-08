"""The pool of adapter pages, the page table and the adapters' ranks: everything the kernels read.

vLLM's LoRA layers hold tensors of shape [slots, 1, rank, inputs] and [slots, 1, outputs, rank]. They keep tensors of that
shape, but ones that own no more memory than the pool. Only the kernels may read them, through the page table.
"""

from __future__ import annotations

import torch

PAGE = 16  # ranks per page
NO_LIMIT = 1 << 20  # "every rank may be nonzero": what vLLM's own layers and its warm-up need
LAYERS, SLICES = 1024, 4

count = 0  # pages in the pool
table: torch.Tensor | None = None  # [slot, i] is the page with ranks 16i to 16i+15 of the adapter in that slot
ranks: torch.Tensor | None = None  # [layer, slice, slot]
_layer: dict[int, int] = {}  # address of a layer's weights -> its row in `ranks`
_pools: dict[int, torch.Tensor] = {}  # address of a layer's weights -> its pool
_args: dict[tuple, object] = {}  # what the kernels get, made once, so that CUDA graphs can hold on to it


def use(pages: int) -> None:
    """Make every linear LoRA layer vLLM creates from now on a paged one."""
    global count
    count = pages
    from vllm.lora.layers import base_linear, column_parallel_linear

    base = base_linear.BaseLinearLayerWithLoRA
    classes = {c for m in (base_linear, column_parallel_linear) for c in vars(m).values() if isinstance(c, type) and issubclass(c, base)}
    for cls in classes:
        if "create_lora_weights" in vars(cls):
            cls.create_lora_weights = _paged(vars(cls)["create_lora_weights"])


def _paged(create):
    def create_lora_weights(self, max_loras, lora_config, model_config=None):
        if getattr(self, "_livedraft_creating", False):  # called by a subclass's own version
            return create(self, max_loras, lora_config, model_config)
        self._livedraft_creating = True
        try:
            create(self, 1, lora_config, model_config)
        finally:
            self._livedraft_creating = False
        make_pool(self, max_loras)

    return create_lora_weights


def make_pool(layer, slots: int) -> None:
    """Replace the weights of a LoRA layer that was made with a single slot."""
    global table
    layer.lora_pools, a, b = [], [], []
    for wa, wb in zip(layer.lora_a_stacked, layer.lora_b_stacked):
        rank, inputs, outputs = wa.shape[2], wa.shape[3], wb.shape[2]
        ta, pa = _hollow((slots, 1, rank, inputs), (count, PAGE, inputs), wa)
        tb, pb = _hollow((slots, 1, outputs, rank), (count, outputs, PAGE), wb)
        layer.lora_pools.append((pa, pb))
        a.append(ta)
        b.append(tb)
        _pools[pa.data_ptr()], _pools[pb.data_ptr()] = pa, pb
        if table is None:
            table = torch.zeros(slots, rank // PAGE, dtype=torch.int32, device=wa.device)
    layer.lora_a_stacked, layer.lora_b_stacked = tuple(a), tuple(b)
    layer.set_lora = layer.reset_lora = lambda *args, **kwargs: None  # loader.py fills the pages


def _hollow(shape, pool_shape, like):
    """A tensor of `shape` whose storage has only room for the pool, and the pool. The first must never be read or written;
    torch.compile needs its shape and ordinary strides, the kernels its address."""
    tensor = torch.empty(shape, dtype=like.dtype, device=like.device)
    storage = tensor.untyped_storage()
    storage.resize_(int(torch.Size(pool_shape).numel()) * like.element_size())
    pool = torch.empty(0, dtype=like.dtype, device=like.device).set_(storage, 0, pool_shape)
    pool.zero_()
    return tensor, pool


# What the kernels ask for. `weights` is always a layer's tuple of A's or B's.


def is_paged(weights) -> bool:
    return weights[0].data_ptr() in _pools


def ranks_of(weights) -> torch.Tensor:
    """[slice, slot] for this layer. Rows are handed out in warm-up, before any CUDA graph is captured."""
    global ranks
    key, slots = weights[0].data_ptr(), weights[0].shape[0]
    if ranks is None:
        ranks = torch.full((LAYERS, SLICES, slots), NO_LIMIT, dtype=torch.int32, device=weights[0].device)
    assert slots == ranks.shape[2] and len(weights) <= SLICES
    row = _layer.setdefault(key, len(_layer))
    assert row < LAYERS
    return ranks[row]


def row_of(weights) -> int | None:
    return _layer.get(weights[0].data_ptr())


def a_args(weights):
    key = tuple(w.data_ptr() for w in weights)
    if key not in _args:
        _args[key] = _pools[key[0]] if len(key) == 1 else torch.tensor(key, dtype=torch.uint64, device=weights[0].device)
    return _args[key]


def b_args(weights, start: int):
    """(slice starts, weights, output sizes, are they all the same size?, the largest), like vLLM's _get_lora_b_ptr."""
    key = ("b", start, *(w.data_ptr() for w in weights))
    if key not in _args:
        device, sizes = weights[0].device, [w.shape[-2] for w in weights]
        starts = [start + sum(sizes[:i]) for i in range(len(sizes))]
        one, same = len(weights) == 1, len(set(sizes)) == 1
        _args[key] = (
            starts[0] if one else torch.tensor(starts, dtype=torch.uint64, device=device),
            _pools[key[2]] if one else torch.tensor(key[2:], dtype=torch.uint64, device=device),
            sizes[0] if same else torch.tensor(sizes, dtype=torch.int64, device=device),
            same,
            max(sizes),
        )
    return _args[key]
