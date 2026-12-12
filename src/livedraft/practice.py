"""Lets new adapters teach the drafter before their first request.

The base model makes up questions, and each new adapter answers some. To the server these are ordinary requests, so the trainer
learns from them as from any others. They are sent only while no request is waiting.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger("livedraft")

TOPICS = """cooking, travel, history, biology, physics, personal finance, fitness, parenting, gardening, pets, film, music, literature,
poetry, marketing, business, job applications, email, law, politics, economics, climate, energy, programming, data analysis,
web development, security, machine learning, mathematics, statistics, chemistry, astronomy, geography, languages, philosophy, religion,
psychology, education, relationships, fashion, home improvement, cars, sports, video games, art, architecture, holidays, nutrition,
medicine, productivity, leadership, customer service, social media, product descriptions, short stories, speeches""".replace("\n", " ").split(", ")
ROOM = 32  # a trainer on the same GPU pauses while more requests than this are running; tested with --max-num-seqs 64
KINDS = ["a short question", "a detailed request", "a request for a longer piece of writing", "a how-to question", "a request to explain or compare something"]


class Server:
    def __init__(self, url: str, body: dict | None = None):
        self.url, self.body = url.rstrip("/"), body or {}

    def get(self, path: str) -> str:
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return r.read().decode()

    def models(self) -> tuple[str, list[str]]:
        """The base model, and the adapters."""
        all = json.loads(self.get("/v1/models"))["data"]
        return next(m["id"] for m in all if not m.get("parent")), [m["id"] for m in all if m.get("parent")]

    def requests(self) -> tuple[float, float]:
        """How many requests are waiting, and how many are running."""
        text = self.get("/metrics")
        return tuple(sum(float(n) for n in re.findall(rf"^vllm:num_requests_{s}(?:\{{.*\}})? (\S+)$", text, re.M)) for s in ("waiting", "running"))

    def busy(self) -> bool:
        return self.requests()[0] > 0

    def crowded(self) -> bool:
        """Whether a trainer on this server's GPU should leave it alone for now. A server that is gone needs no room."""
        try:
            waiting, running = self.requests()
        except (OSError, ValueError):
            return False
        return waiting > 0 or running > ROOM

    def ask(self, model: str, text: str, tokens: int, temperature: float, **more) -> str | None:
        """The model's answer, once the server has time. None if it does not answer."""
        data = dict(model=model, messages=[dict(role="user", content=text)], max_tokens=tokens, temperature=temperature) | more | self.body
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
        try:
            while self.busy():
                time.sleep(0.5)
            with urllib.request.urlopen(request, timeout=600) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except (OSError, ValueError, KeyError) as e:
            log.warning("practice: %s did not answer (%s)", model, e)
            return None


def questions(server: Server, base: str, n: int, pool, rng: random.Random) -> list[str]:
    prompts = [
        f"Write {rng.choice(KINDS)} that someone might send to an AI assistant, about {rng.choice(TOPICS)}. Be specific. Reply with the message only."
        for _ in range(n)
    ]
    texts = pool.map(lambda p: server.ask(base, p, 200, 1.0, chat_template_kwargs=dict(enable_thinking=False)), prompts)
    texts = [t.split("</think>")[-1].strip() for t in texts if t]
    return sorted({t for t in texts if t and "<think>" not in t})  # one that is still thinking has not asked anything


def practice(server: Server, known: set[str], asked: list[str], *, answers: int, workers: int, tokens: int = 384, rng=random) -> int:
    """Let every adapter that is not in `known` practice, and add it. Returns how many answers they gave; 0 if there are no
    questions, and then it is tried again later."""
    base, adapters = server.models()
    new = [a for a in adapters if a not in known]
    if not new:
        return 0
    with ThreadPoolExecutor(workers) as pool:
        if len(asked) < answers:
            asked += questions(server, base, answers - len(asked), pool, rng)
        if not asked:
            log.warning("practice: %s made up no questions", base)
            return 0
        jobs = [(a, q) for q in rng.sample(asked, min(answers, len(asked))) for a in new]  # in turns, so that all make progress
        done = sum(x is not None for x in pool.map(lambda j: server.ask(*j, tokens, 0.0), jobs))
    known.update(new)
    log.info("practice: %s gave %d answers", ", ".join(new), done)
    return done


def run(server: Server, *, answers: int, workers: int, skip: bool, poll: float = 10.0) -> None:
    known, asked, rng = set(), [], random.Random(0)
    if skip:
        known.update(server.models()[1])
    while True:
        try:
            practice(server, known, asked, answers=answers, workers=workers, rng=rng)
        except (OSError, ValueError) as e:
            log.warning("practice: cannot reach the server (%s)", e)
        time.sleep(poll)
