"""What a step costs, so that adaptive verification drops drafts only when that saves time.

vLLM measures this at startup on batches of n requests with one token each, up to --max-num-seqs, and only then on more tokens
per request. With LoRA every one of those requests also has its own adapter, of the largest rank. So the low end of its
curve shows what requests and adapters cost. vLLM reads it as the cost of tokens, and drops good drafts whenever few
requests are running.
"""

from __future__ import annotations

import functools

import numpy as np

from . import pages

TYPICAL_RANK = 16


def step_costs(curve: np.ndarray, requests: int, max_requests: int) -> np.ndarray:
    """Cost of a step with this many requests, by number of tokens, from vLLM's curve."""
    tokens = np.maximum(np.arange(len(curve)), max_requests)
    return curve[min(requests, max_requests)] + (curve[tokens] - curve[max_requests])


def install(manager_class) -> None:
    if getattr(manager_class.get_num_tokens, "_livedraft", False):
        return
    profile, set_curves, get_num_tokens = manager_class.batches_to_profile, manager_class.set_initial_cost_curves, manager_class.get_num_tokens

    @functools.wraps(profile)
    def batches_to_profile(self, *args):
        if pages.ranks is not None:
            pages.ranks.fill_(TYPICAL_RANK)
        yield from profile(self, *args)

    @functools.wraps(set_curves)
    def set_initial_cost_curves(self, *args):
        if pages.ranks is not None:
            pages.ranks.fill_(pages.NO_LIMIT)
        set_curves(self, *args)
        self._livedraft_curves, self._livedraft_tables = self.cost_tables, {}
        draft, verify = self.cost_tables
        import logging
        logging.getLogger("vllm").info("livedraft: step costs, drafter ms by requests %s; target ms by tokens %s",
                                       {n: round(float(draft[n]), 2) for n in (1, 8, 16, 32, 64) if n < len(draft)},
                                       {n: round(float(verify[n]), 2) for n in (16, 64, 128, 192, 256, 320, 512) if n < len(verify)})

    @functools.wraps(get_num_tokens)
    def get_tokens(self, num_tokens_per_req, *args):
        n = len(num_tokens_per_req)
        if n not in self._livedraft_tables:
            draft, verify = self._livedraft_curves
            self._livedraft_tables[n] = (draft, step_costs(verify, n, self.req_states.max_num_reqs))
        self.cost_tables = self._livedraft_tables[n]
        return get_num_tokens(self, num_tokens_per_req, *args)

    get_tokens._livedraft = True
    manager_class.batches_to_profile, manager_class.set_initial_cost_curves, manager_class.get_num_tokens = batches_to_profile, set_initial_cost_curves, get_tokens
