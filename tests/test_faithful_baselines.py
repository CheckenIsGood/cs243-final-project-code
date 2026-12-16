"""Faithful baselines for the final report: Autellix queues, LAMPS area + strategy choice, Continuum TTL model."""

import math

from deadline_agent.clock import run_virtual
from deadline_agent.datasets import fixture_task
from deadline_agent.model_client import FakeBackend
from deadline_agent.multiagent import AgentTask, run_agent_task
from deadline_agent.tools import DelayModel

from codesign.client import CodesignLayer
from codesign.vllm_sched import DEFAULTS, continuum_ttl

DELAY = DelayModel(0.5, 4.0, 0.3, 4.0, 12.0)


class Recording(FakeBackend):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.sent = []

    async def generate(self, messages, max_tokens, phase, schema=None, extra=None):
        self.sent.append((phase, dict(extra or {})))
        return await super().generate(messages, max_tokens, phase, schema,
                                      {k: v for k, v in (extra or {}).items() if k == "priority"})


def test_mlfq_queues_are_geometric_and_capped():
    L = CodesignLayer("mlfq", mlfq_k=4, mlfq_base=2.0)
    assert [L.mlfq_queue(s) for s in (0, 1.99, 2, 3.9, 4, 7.9, 8, 100)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_mlfq_priority_is_the_queue_of_attained_service():
    be = Recording()
    layer = CodesignLayer("mlfq", M_tokens=16000, L_max=8000)
    at = AgentTask("t#0", fixture_task()[0], 0.0, 1000.0, "react", 3)
    run_virtual(run_agent_task(at, be, layer, DELAY, seed=0, top_k=4, result_cap=400))
    prios = [x["priority"] for _, x in be.sent]
    assert prios[0] == 0.0 and prios == sorted(prios)  # starts in Q1, only moves down
    assert all(float(p).is_integer() for p in prios)


def test_lamps_strategy_is_the_cheaper_infercept_waste():
    """Preserve iff T*L < T_fwd(L)*(L + C_other) = alpha*L*M, i.e. T < alpha*M (1.82 s at M = 16k tokens)."""
    msgs = [{"role": "user", "content": "x " * 1000}]
    at = AgentTask("t#0", fixture_task()[0], 0.0, 1e3, "react", 3)
    for T, M, want in ((4.0, 16000, "discard"), (1.0, 16000, "preserve"), (4.0, 400_000, "preserve")):
        layer = CodesignLayer("lamps", M_tokens=M, tool_mean=T)
        prio, ttl = layer.lamps_rank(at, "step", msgs, 48, FakeBackend())
        assert set(layer.lamps_counts) == {want}
        assert (ttl > 0) == (want == "preserve")


def test_lamps_learns_api_durations_and_output_lengths():
    be = Recording()
    layer = CodesignLayer("lamps", M_tokens=16000)
    at = AgentTask("t#0", fixture_task()[0], 0.0, 1000.0, "react", 3)
    run_virtual(run_agent_task(at, be, layer, DELAY, seed=0, top_k=4, result_cap=400))
    assert layer.api_obs["react:step"][1] >= 2 and layer.out_obs[("react", "step")][1] >= 3


def test_lamps_area_grows_with_context():
    layer = CodesignLayer("lamps", M_tokens=16000)
    a1 = layer.lamps_rank(AgentTask("a#0", fixture_task()[0], 0.0, 1e3, "react", 2), "final",
                          [{"role": "user", "content": "x " * 100}], 64, FakeBackend())[0]
    a2 = layer.lamps_rank(AgentTask("b#0", fixture_task()[0], 0.0, 1e3, "react", 2), "final",
                          [{"role": "user", "content": "x " * 4000}], 64, FakeBackend())[0]
    assert a2 > a1 > 0


def test_continuum_ttl_cold_start_is_the_exp1_optimum():
    assert continuum_ttl([], 0.5) == 0.0
    assert math.isclose(continuum_ttl([1.0] * 10, math.e ** 2), 2.0)


def test_continuum_ttl_maximises_cdf_benefit_minus_tau():
    xs = [1.0] * 70 + [10.0] * 30  # 101 records needed past the cold start
    xs.append(1.0)
    # A small: pin only to cover the short mode; A large: cover the long mode too; A tiny: no pin
    assert continuum_ttl(xs, 5.0, K=100) == 1.0
    assert continuum_ttl(xs, 100.0, K=100) == 10.0
    assert continuum_ttl(xs, 1.0, K=100) == 0.0


def test_new_engine_switches_default_off():
    assert DEFAULTS["ttl_model"] is None and DEFAULTS["starve_iters"] == 0
