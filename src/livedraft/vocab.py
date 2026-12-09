"""EAGLE-3 saves time by drafting only some of the target's words, usually 32,000 chosen in advance. A word outside of them is
always rejected, and adapters need different ones. Here the words the traffic uses take the rows of words it does not, so
the vocabulary changes but never grows.
"""

from __future__ import annotations

import numpy as np
import torch


class Vocabulary:
    """Which word each row of the drafter's output layer stands for."""

    def __init__(self, words, size: int):
        """`words` holds each row's word, out of the target's `size`."""
        self.words = np.array(words, dtype=np.int64)
        self.counts = np.zeros(size, dtype=np.int64)

    def see(self, tokens) -> None:
        tokens = np.asarray(tokens)
        self.counts += np.bincount(tokens[(tokens >= 0) & (tokens < len(self.counts))], minlength=len(self.counts))

    def update(self, most: int = 1 << 30) -> list[tuple[int, int]]:
        """Give rows to the words that need one, at most `most` of them. Returns the new (row, word) pairs."""
        missing = self.counts >= 2
        missing[self.words] = False
        missing = np.flatnonzero(missing)
        missing = missing[np.argsort(-self.counts[missing], kind="stable")][:most]
        used = self.counts[self.words]
        rows = np.lexsort((-self.words, used))  # least used first; of those, the highest id, which is usually the rarest word
        out = []
        for word, row in zip(missing, rows):
            if self.counts[word] <= 2 * used[row]:  # too close to be worth training a row again
                break
            self.words[row] = word
            out.append((int(row), int(word)))
        return out


def predictor(target_head: torch.Tensor, draft_head: torch.Tensor, words: torch.Tensor, ridge: float = 1e-2):
    """A function that predicts the output rows of words the drafter does not have, from the target's rows for them. It is the
    linear map that best turns the target's rows into the drafter's, for the words they share."""
    device = draft_head.device
    a, b = target_head[words.cpu()].to(device).float(), draft_head.detach().float()
    ma, mb = a.mean(0), b.mean(0)
    a, b = a - ma, b - mb
    square = (a.T @ a).double()
    square += ridge * square.diagonal().mean() * torch.eye(len(square), device=device, dtype=torch.double)
    fit = torch.linalg.solve(square, (a.T @ b).double()).float()
    return lambda ids: (target_head[ids.cpu()].to(device).float() - ma) @ fit + mb
