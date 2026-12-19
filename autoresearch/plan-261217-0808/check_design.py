"""Check cached prompt pairing and the linear algebra of the proposed edit. CPU only."""
import json
import sys
from pathlib import Path

import numpy as np


def cache(path):
    train, test = [], []
    for name in ["french", "chinese", "json", "pirate", "terse"]:
        data = json.loads((path / f"{name}.json").read_text())
        for part, sets in [("train", train), ("test", test)]:
            sets.append({tuple(r["ids"][:r["P"]]) for r in data[part]})
    assert not (set.union(*train) & set.union(*test))
    base = json.loads((path / "base_g.json").read_text())
    base_test = {tuple(r["ids"][:r["P"]]) for r in base["test"]}
    print("Shared unique train / test prompts across five style adapters:",
          len(set.intersection(*train)), len(set.intersection(*test)))
    print("Shared test prompts also cached on base:", len(set.intersection(*test) & base_test))


def algebra():
    # Use deliberately tiny random matrices, no checkpoint or model evaluation.
    rng = np.random.default_rng(1204)
    for _ in range(100):
        head, scale = rng.normal(size=(6, 9)), rng.normal(size=9)
        fixed, select = rng.normal(size=(9, 13)), np.eye(13)[[2, 7, 9]]
        a, b = rng.normal(size=(2, 13))
        x, z = rng.normal(size=(2, 9))
        u = (head[0] - head[1]) * scale
        v = (head[2] - head[3]) * scale
        eta = 0.125
        edit = eta * np.outer(u, select @ a)
        merged = fixed + edit @ select
        for residual, value in [(x, a), (z, b)]:
            np.testing.assert_allclose(residual + merged @ value,
                                       residual + fixed @ value + edit @ (select @ value))
        # The bilinear identity is for a frozen token pair before RMS division.
        observed = v @ (z + merged @ b) - v @ (z + fixed @ b)
        predicted = eta * (v @ u) * ((select @ a) @ (select @ b))
        np.testing.assert_allclose(observed, predicted, atol=1e-12)
        h = x + merged @ a
        logits = head @ (scale * h / np.sqrt(np.mean(h ** 2) + 1e-6))
        assert np.sign(logits[0] - logits[1]) == np.sign(u @ h)
    print("100 FP64 checks of merging, margin sign and transfer passed.")


if __name__ == "__main__":
    algebra()
    if len(sys.argv) > 1:
        cache(Path(sys.argv[1]))
