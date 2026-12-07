import numpy as np
import pytest

from livedraft.ring import FINISH, ROWS, START, Ring


def test_reader_sees_records_in_order(tmp_path):
    w = Ring.create(tmp_path / "r", rows=64, width=4)
    r = Ring.open(tmp_path / "r")
    w.append(START, 7, 100, 5)
    w.append(FINISH, 7)
    assert [tuple(x) for x in r.poll()] == [(START, 7, 100, 5), (FINISH, 7, 0, 0)]
    assert len(r.poll()) == 0


def test_rows_are_contiguous_and_wrap_to_the_start(tmp_path):
    w = Ring.create(tmp_path / "r", rows=10, width=2)
    first = w.reserve(6)
    second = w.reserve(6)  # does not fit in the last 4 rows, so it starts over
    assert w.slot(first) == 0 and w.slot(second) == 0
    assert second == 10


def test_reader_can_tell_that_rows_were_overwritten(tmp_path):
    w = Ring.create(tmp_path / "r", rows=10, width=2)
    r = Ring.open(tmp_path / "r")
    first = w.reserve(6)
    assert r.intact(first)
    w.reserve(6)
    assert not r.intact(first)


def test_features_and_tokens_are_shared(tmp_path):
    w = Ring.create(tmp_path / "r", rows=8, width=3)
    r = Ring.open(tmp_path / "r")
    w.feats[2] = 9
    w.toks[2] = (5, 6)
    np.testing.assert_array_equal(r.feats[2], [9, 9, 9])
    np.testing.assert_array_equal(r.toks[2], [5, 6])


def test_a_lapped_reader_is_told_it_lost_records(tmp_path):
    w = Ring.create(tmp_path / "r", rows=8, width=1, log=16)
    r = Ring.open(tmp_path / "r")
    for i in range(40):
        w.append(ROWS, i)
    assert r.poll() is None
    w.append(ROWS, 99)
    assert [x[1] for x in r.poll()] == [99]


def test_oversized_reservation_is_refused(tmp_path):
    w = Ring.create(tmp_path / "r", rows=8, width=1)
    with pytest.raises(ValueError):
        w.reserve(9)


def test_many_records_at_once_wrap_around(tmp_path):
    w = Ring.create(tmp_path / "r", rows=8, width=1, log=8)
    r = Ring.open(tmp_path / "r")
    w.extend([(ROWS, i) for i in range(5)])
    assert [x[1] for x in r.poll()] == [0, 1, 2, 3, 4]
    w.extend([(ROWS, i, 7, 9) for i in range(5, 11)])
    assert r.poll() == [(ROWS, i, 7, 9) for i in range(5, 11)]
    w.extend([])
    assert r.poll() == []
