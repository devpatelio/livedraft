"""The glue that attaches to vLLM, on stand-ins for vLLM's objects. See tests/e2e for the real thing."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from livedraft import vllm_plugin
from livedraft.ring import FINISH, ROWS, START, Ring
from livedraft.server import live_servers, ready_servers
from livedraft.weights import WeightSlots
from test_install import VllmDrafter, matches, weights


class Runner:
    """The parts of vLLM's GPUModelRunner the plugin touches."""

    def __init__(self):
        self.log, self.device = [], torch.device("cpu")
        self.speculator = NS(model=VllmDrafter(weights(0)), propose=lambda *a, **k: self.log.append("propose"))

    def add_requests(self, out):
        for r in out.scheduled_new_reqs:
            self._remove_request(r.req_id)

    def _remove_request(self, req_id):
        return True

    def execute_model(self, out, *a, dummy_run=False, **k):
        if not dummy_run:
            for r in out.finished_req_ids:
                self._remove_request(r)
            self.add_requests(out)
        self.log.append("model")

    def draft(self, reqs, **kw):
        starts = np.cumsum([0] + [len(t) for _, _, t in reqs])
        ids = torch.tensor([x for _, _, t in reqs for x in t])
        pos = torch.tensor([p + i for _, p, t in reqs for i in range(len(t))])
        ib = NS(req_ids=[r for r, _, _ in reqs], query_start_loc_np=starts, input_ids=ids, positions=pos)
        aux = [ids[:, None].expand(-1, 4).bfloat16()] * 2
        self.speculator.propose(ib, {}, {}, None, aux, **kw)


def new(rid, n=2, lora=None, mm=()):
    return NS(req_id=rid, prompt_len=n, lora_request=lora and NS(lora_name=lora), mm_features=list(mm), prompt_embeds=None)


def sched(new=(), finished=()):
    return NS(scheduled_new_reqs=list(new), finished_req_ids=set(finished))


def attach(tmp_path, runner=None, **kw):
    runner = runner or Runner()
    vllm_plugin.attach(runner, tmp_path, drafter="d", checkpoint=weights(0), width=8, ring_gb=1e-5, meta={"method": "eagle3"}, **kw)
    return runner, Ring.open(live_servers(tmp_path)[0])


def test_requests_are_captured_with_their_adapter(tmp_path):
    r, ring = attach(tmp_path)
    r.execute_model(sched([new("a", lora="x")]))
    r.draft([("a", 0, [1, 2])])
    r.execute_model(sched(finished=["a"]))
    r.livedraft.capture.flush()
    assert [x[0] for x in ring.poll()] == [START, ROWS, FINISH]
    assert r.log == ["model", "propose", "model"]
    assert ring.meta["method"] == "eagle3"


def test_drafts_shortened_on_the_gpu_are_captured(tmp_path):
    r, ring = attach(tmp_path)
    r.adaptive_verification = object()
    r.execute_model(sched([new("a"), new("b")]))
    ids = torch.tensor([1, 2, 3, 0])  # vLLM planned two tokens each; on the GPU, a kept one and b two
    ib = NS(req_ids=["a", "b"], num_reqs=2, num_tokens=3, num_draft_tokens=2, query_start_loc=torch.tensor([0, 1, 3, 7]),
            query_start_loc_np=np.array([0, 2, 4]), input_ids=ids, positions=ids)
    r.speculator.propose(ib, {}, {}, None, [ids[:, None].expand(-1, 4).bfloat16()] * 2)
    r.livedraft.capture.flush()
    assert [x[3] for x in ring.poll() if x[0] == ROWS] == [1, 2]


def test_dummy_runs_and_images_are_not_captured(tmp_path):
    r, ring = attach(tmp_path)
    r.execute_model(sched([new("a"), new("b", mm=["img"])]))
    r.draft([("a", 0, [1, 2])], dummy_run=True)
    r.draft([("b", 0, [1, 2])])
    r.livedraft.capture.flush()
    assert [x[0] for x in ring.poll()] == [START]


def test_new_weights_are_installed_between_steps(tmp_path):
    r, _ = attach(tmp_path, poll=0.01)
    slots = WeightSlots.open(tmp_path / "weights")
    slots.publish(weights(1))
    for _ in range(500):
        if r.livedraft.installer.ready:
            break
        torch.tensor(0)
        __import__("time").sleep(0.01)
    assert matches(r.speculator.model, weights(0))
    r.execute_model(sched(), dummy_run=True)
    assert matches(r.speculator.model, weights(0))
    r.execute_model(sched())
    assert matches(r.speculator.model, weights(1))


def test_a_capture_error_never_reaches_the_request(tmp_path):
    r, _ = attach(tmp_path)
    r.livedraft.capture.ring.reserve = lambda n: 1 / 0
    r.execute_model(sched([new("a")]))
    r.draft([("a", 0, [1, 2])])
    r.draft([("a", 2, [3])])
    assert r.log == ["model", "propose", "propose"] and r.livedraft.capture is None


@pytest.mark.parametrize("version", ["0.32.1", "0.34.0"])
def test_other_vllm_versions_are_refused(monkeypatch, version):
    with pytest.raises(RuntimeError, match="0.33"):
        vllm_plugin.check_version(version)


def test_without_the_environment_variable_nothing_is_touched(monkeypatch):
    monkeypatch.delenv("LIVEDRAFT_DIR", raising=False)
    monkeypatch.setattr(vllm_plugin, "check_version", lambda *a: pytest.fail("should not get here"))
    vllm_plugin.register()


def test_trainers_only_see_the_server_once_it_serves(tmp_path):
    """While vLLM starts up it measures free GPU memory; a trainer on the same GPU must not start allocating then."""
    r, _ = attach(tmp_path)
    r.execute_model(sched(), dummy_run=True)
    assert ready_servers(tmp_path) == []
    r.execute_model(sched([new("a")]))
    assert len(ready_servers(tmp_path)) == 1
