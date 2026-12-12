import random
import threading

import pytest

from livedraft.practice import Server, practice


class Fake(Server):
    def __init__(self, adapters):
        super().__init__("http://x")
        self.adapters, self.asked, self.lock = adapters, [], threading.Lock()

    def models(self):
        return "base", list(self.adapters)

    def ask(self, model, text, tokens, temperature, **more):
        with self.lock:
            self.asked.append(model)
            return None if model == "broken" else f"answer {len(self.asked)}"


def go(server, known, asked, n=5):
    return practice(server, known, asked, answers=n, workers=2, rng=random.Random(0))


def test_a_new_adapter_practices_once():
    s, known, asked = Fake(["a", "b"]), set(), []
    assert go(s, known, asked) == 10
    assert s.asked.count("base") == 5 and s.asked.count("a") == s.asked.count("b") == 5
    assert go(s, known, asked) == 0
    s.adapters.append("c")
    assert go(s, known, asked) == 5 and s.asked.count("base") == 5  # the questions are made up once


def test_an_adapter_that_fails_does_not_stop_the_others():
    s = Fake(["broken", "a"])
    assert go(s, set(), []) == 5


def test_unfinished_thoughts_are_not_questions():
    s, known = Fake(["a"]), set()
    s.ask = lambda *a, **k: "<think> the user wants"
    assert go(s, known, []) == 0 and known == set()  # so it gets another chance


METRICS = '# HELP vllm:num_requests_waiting x\nvllm:num_requests_waiting{engine="0"} %s\nvllm:num_requests_running{engine="0"} %s\n'


@pytest.mark.parametrize("waiting, running, busy, crowded", [(2, 3, True, True), (0, 3, False, False), (0, 32, False, False), (0, 33, False, True)])
def test_practice_waits_for_the_queue_and_a_sharing_trainer_also_for_a_full_batch(waiting, running, busy, crowded):
    s = Server("http://x")
    s.get = lambda path: METRICS % (float(waiting), float(running))
    assert s.busy() == busy and s.crowded() == crowded


def test_a_server_that_is_gone_is_not_crowded():
    s = Server("http://x")

    def get(path):
        raise ConnectionRefusedError

    s.get = get
    assert not s.crowded()


def test_the_base_model_is_not_an_adapter():
    s = Server("http://x")
    s.get = lambda path: '{"data": [{"id": "Qwen", "parent": null}, {"id": "a", "parent": "Qwen"}]}'
    assert s.models() == ("Qwen", ["a"])
