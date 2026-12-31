import numpy as np

from livedraft.requests import Assembler, Pool, Replay


def rows(pos, toks, width=2):
    return pos, np.array(toks), np.repeat(np.array(toks, dtype=np.uint16)[:, None], width, 1)


def make(blocks=64, piece=4, lookahead=2):
    pool = Pool(blocks=blocks, width=2, block_rows=4)
    return pool, Assembler(pool, piece=piece, lookahead=lookahead)


def feed(asm, uid, prompt, out, adapter=1):
    """Prompt in one step, then one token per step."""
    asm.start(uid, len(prompt), adapter)
    asm.rows(uid, *rows(0, prompt))
    for i, t in enumerate(out):
        asm.rows(uid, *rows(len(prompt) + i, [t]))


def test_a_piece_appears_once_its_lookahead_is_confirmed():
    _, asm = make()
    feed(asm, 1, [1, 2, 3], range(10, 16))
    assert asm.take() == []  # 4 tokens + 2 lookahead need positions below 3 + 6 confirmed
    asm.rows(1, *rows(9, [16]))
    (p,) = asm.take()
    assert (p.start, p.end) == (0, 4)


def test_rejected_draft_tokens_are_overwritten():
    _, asm = make()
    asm.start(1, 2, 1)
    asm.rows(1, *rows(0, [1, 2]))
    asm.rows(1, *rows(2, [50, 91, 92]))  # two drafts, both rejected
    asm.rows(1, *rows(3, [51, 93, 94]))
    asm.rows(1, *rows(4, [52]))
    r = asm.requests[1]
    assert list(r.tokens(5)) == [1, 2, 50, 51, 52]
    assert r.confirmed == 4


def test_finish_flushes_the_tail_but_not_unconfirmed_tokens():
    _, asm = make(piece=16)
    feed(asm, 1, [1, 2], range(10, 24))
    assert asm.take() == []
    asm.finish(1)
    (tail,) = asm.take()
    assert (tail.start, tail.end) == (0, 13)  # the fourteenth token was never confirmed
    assert 1 not in asm.requests


def test_short_tails_are_dropped():
    _, asm = make(piece=128)
    feed(asm, 1, [1, 2], range(5))
    asm.finish(1)
    assert asm.take() == []


def test_prefix_cached_requests_start_where_capture_started():
    _, asm = make()
    asm.start(1, 8, 1)
    asm.rows(1, *rows(4, [4, 5, 6, 7]))  # positions 0-3 came from the prefix cache
    for i in range(8):
        asm.rows(1, *rows(8 + i, [8 + i]))
    (p, *_) = asm.take()
    assert p.req.prompt == 4 and list(p.req.tokens(5)) == [4, 5, 6, 7, 8]


def test_a_gap_in_positions_drops_the_request():
    _, asm = make()
    asm.start(1, 2, 1)
    asm.rows(1, *rows(0, [1, 2]))
    asm.rows(1, *rows(7, [9]))
    assert 1 not in asm.requests


def test_a_full_pool_evicts_the_adapter_that_holds_the_most():
    pool, asm = make(blocks=6)
    feed(asm, 1, [1, 2], range(10, 20), adapter=1)  # 3 blocks
    asm.finish(1)
    feed(asm, 2, [1, 2], range(10, 12), adapter=2)  # 1 block
    asm.finish(2)
    got = asm.take()
    feed(asm, 3, [1, 2], range(10, 20), adapter=3)  # needs 3, only 2 are free
    assert all(p.req.dead for p in got if p.req.adapter == 1)
    assert not any(p.req.dead for p in got if p.req.adapter == 2)


def test_requests_in_use_are_not_evicted():
    pool, asm = make(blocks=3)
    feed(asm, 1, [1, 2], range(10, 20), adapter=1)
    asm.finish(1)
    p = asm.take()[0]
    with pool.using([p]):
        feed(asm, 2, [1, 2], range(10, 14), adapter=2)
        assert not p.req.dead
    assert 2 not in asm.requests  # nothing could be freed for it


def test_replay_draws_adapters_equally_and_skips_the_dead():
    _, asm = make()
    for uid in range(20):
        feed(asm, uid, [1, 2], range(10, 20), adapter=1)
        asm.finish(uid)
    feed(asm, 99, [1, 2], range(10, 20), adapter=2)
    asm.finish(99)
    rp = Replay(seed=0)
    pieces = asm.take()
    rp.add(pieces)
    got = rp.sample(400)
    share = sum(p.req.adapter == 2 for p in got) / 400
    assert 0.4 < share < 0.6
    for p in pieces:
        p.req.dead |= p.req.adapter == 2
    assert all(p.req.adapter == 1 for p in rp.sample(50))


def test_served_drafts_and_their_accepted_tokens_are_recorded():
    _, asm = make(piece=16)
    asm.start(1, 2, 1)
    asm.rows(1, *rows(0, [1, 2]))  # prompt: no draft
    asm.rows(1, *rows(2, [50, 91, 92, 93]))  # known token at 2, three drafts
    asm.rows(1, *rows(5, [53, 94, 95, 96]))  # two accepted
    asm.rows(1, *rows(6, [54, 97, 98, 99]))  # none accepted
    asm.rows(1, *rows(10, [58]))  # all three accepted
    r = asm.requests[1]
    assert r.drafted == [2, 5, 6] and r.accepted == [2, 0, 3]
