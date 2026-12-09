import random
import threading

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


def test_practice_waits_while_requests_do():
    s = Server("http://x")
    metrics = "# HELP vllm:num_requests_waiting x\nvllm:num_requests_waiting{engine=\"0\"} %s\nvllm:num_requests_running{engine=\"0\"} 3.0\n"
    s.get = lambda path: metrics % "2.0"
    assert s.busy()
    s.get = lambda path: metrics % "0.0"
    assert not s.busy()


def test_the_base_model_is_not_an_adapter():
    s = Server("http://x")
    s.get = lambda path: '{"data": [{"id": "Qwen", "parent": null}, {"id": "a", "parent": "Qwen"}]}'
    assert s.models() == ("Qwen", ["a"])
