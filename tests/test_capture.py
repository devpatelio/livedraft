import numpy as np
import pytest
import torch

from livedraft.capture import Capture, adapter_key
from livedraft.ring import FINISH, ROWS, START, Ring


def setup(tmp_path, **kw):
    cap = Capture(Ring.create(tmp_path / "r", rows=64, width=4), **kw)
    return cap, Ring.open(tmp_path / "r")


def step(cap, *reqs, padding=0):
    """One engine step: reqs are (id, first position, tokens). Layer j's features are the token id plus 100 j."""
    starts = np.cumsum([0] + [len(t) for _, _, t in reqs])
    ids = torch.tensor([x for _, _, t in reqs for x in t] + [0] * padding)
    pos = torch.tensor([p + i for _, p, t in reqs for i in range(len(t))] + [0] * padding)
    aux = [(ids[:, None].expand(-1, 2) + 100 * j).bfloat16() for j in (0, 1)]
    cap.rows([r for r, _, _ in reqs], starts, ids, pos, aux)


def feats(ring, i):
    return torch.from_numpy(np.array(ring.feats[i]).view(np.int16)).view(torch.bfloat16).tolist()


def test_a_request_is_captured_from_start_to_finish(tmp_path):
    cap, ring = setup(tmp_path)
    cap.start("a", 3, "my-lora")
    step(cap, ("a", 0, [5, 6, 7]), padding=5)
    step(cap, ("a", 3, [8, 9]))
    cap.finish("a")
    cap.flush()
    (s, r1, r2, f) = ring.poll()
    uid = s[1]
    assert s == (START, uid, 3, adapter_key("my-lora"))
    assert r1 == (ROWS, uid, 0, 3) and r2 == (ROWS, uid, 3, 2) and f[:2] == (FINISH, uid)
    assert ring.toks[:5].tolist() == [[5, 0], [6, 1], [7, 2], [8, 3], [9, 4]]
    assert feats(ring, 4) == [9, 9, 109, 109]


def test_only_captured_requests_are_copied(tmp_path):
    cap, ring = setup(tmp_path, every=2)
    for r in "abc":
        cap.start(r, 1, None)
    step(cap, ("a", 0, [1, 2]), ("b", 0, [3]), ("c", 0, [4, 5]))
    cap.flush()
    recs = ring.poll()
    assert [r[0] for r in recs] == [START, START, ROWS, ROWS]
    assert ring.toks[:4, 0].tolist() == [1, 2, 4, 5]
    assert [r[2:] for r in recs[2:]] == [(0, 2), (2, 2)]


def test_vllm_warmup_requests_are_ignored(tmp_path):
    cap, ring = setup(tmp_path)
    cap.start("_v2_mixed_warmup_decode_", 3, None)
    step(cap, ("_v2_mixed_warmup_decode_", 0, [1, 2, 3]))
    cap.flush()
    assert ring.poll() == []


def test_a_preempted_request_comes_back_as_a_new_one(tmp_path):
    cap, ring = setup(tmp_path)
    cap.start("a", 1, None)
    cap.finish("a")
    cap.start("a", 1, None)
    cap.flush()
    recs = ring.poll()
    assert [r[0] for r in recs] == [START, FINISH, START]
    assert recs[0][1] != recs[2][1]


def test_adapter_keys_are_stable_and_the_base_model_is_zero():
    assert adapter_key(None) == 0
    assert adapter_key("x") == adapter_key("x") != adapter_key("y")


def trimmed(cap, starts, reqs, ids, n):
    ids = torch.tensor(ids)
    cap.trimmed_rows(reqs, torch.tensor(starts), n, ids, ids * 10, [(ids[:, None].expand(-1, 2) + 100 * j).bfloat16() for j in (0, 1)])


def test_shortened_drafts_go_to_the_right_requests(tmp_path):
    cap, ring = setup(tmp_path, every=2)
    for r in "abc":
        cap.start(r, 1, None)
    trimmed(cap, [0, 2, 3, 6], ["a", "b", "c"], [1, 2, 3, 4, 5, 6, 0, 0], 6)  # b is not captured; two tokens of padding
    cap.flush()
    recs = ring.poll()
    assert [r[0] for r in recs] == [START, START, ROWS, ROWS]
    got = [ring.toks[at : at + n].tolist() for _, _, at, n in recs[2:]]
    assert got == [[[1, 10], [2, 20]], [[4, 40], [5, 50], [6, 60]]]
    assert feats(ring, recs[3][2]) == [4, 4, 104, 104]


def test_vllm_may_reuse_the_boundaries_at_once(tmp_path):
    cap, ring = setup(tmp_path)
    cap.start("a", 1, None)
    starts, ids = torch.tensor([0, 2]), torch.tensor([1, 2])
    cap.trimmed_rows(["a"], starts, 2, ids, ids, [ids[:, None].expand(-1, 2).bfloat16()] * 2)
    starts.fill_(99)
    cap.flush()
    assert [r[0] for r in ring.poll()] == [START, ROWS]


def test_boundaries_that_make_no_sense_stop_the_capture(tmp_path):
    cap, ring = setup(tmp_path)
    cap.start("a", 1, None)
    trimmed(cap, [0, 5], ["a"], [1, 2, 3], 3)
    cap.flush()
    assert [r[0] for r in ring.poll()] == [START]
    with pytest.raises(RuntimeError, match="not the 3 tokens"):
        step(cap, ("a", 0, [1]))
