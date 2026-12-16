"""Long-output agents (docs/experiment_plan.md Section 8.6): a "report" task is a fan-out whose final call writes a
report of exactly report_out tokens (vLLM min_tokens = max_tokens). Its GPU work is small, but it holds its KV for
the whole decode, so Z' (with the memory-time term aX l+/M) and GPU-work-only rank it differently."""

from deadline_agent.clock import run_virtual
from deadline_agent.datasets import fixture_task
from deadline_agent.model_client import FakeBackend
from deadline_agent.multiagent import AgentTask, make_workload, run_agent_task
from deadline_agent.prompts import REPORT_SYSTEM
from deadline_agent.tools import DelayModel

from codesign.client import Calib, CodesignLayer, ShapeEst, task_nodes, zprime

DELAY = DelayModel(0.5, 4.0, 0.3, 4.0, 12.0)


class Recording(FakeBackend):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.sent = []

    async def generate(self, messages, max_tokens, phase, schema=None, extra=None):
        self.sent.append((phase, messages, max_tokens, schema, dict(extra or {})))
        return await super().generate(messages, max_tokens, phase, schema, extra)


def test_report_task_runs_a_fanout_and_writes_exactly_report_out_tokens():
    be = Recording()
    at = AgentTask("t#1", fixture_task()[0], 0.0, 1e4, "report", 2)
    r = run_virtual(run_agent_task(at, be, CodesignLayer("zprime", M_tokens=16_000, L_max=8184), DELAY, seed=0,
                                   top_k=4, result_cap=300, report_out=500))
    assert r.status == "ontime" and r.n_tools >= 1 and r.shape == "report"
    phases = [p for p, *_ in be.sent]
    assert phases[0] == "plan" and phases[-1] == "final" and phases.count("final") == 1
    _, msgs, max_tokens, schema, extra = be.sent[-1]
    assert max_tokens == 500 and extra["min_tokens"] == 500 and schema is None
    assert msgs[0]["content"] == REPORT_SYSTEM and "priority" in extra and "vllm_xargs" in extra


def test_fanout_final_is_unchanged_by_the_report_shape():
    be = Recording()
    at = AgentTask("t#2", fixture_task()[0], 0.0, 1e4, "fanout", 2)
    run_virtual(run_agent_task(at, be, CodesignLayer("zprime", M_tokens=16_000, L_max=8184), DELAY, seed=0,
                               top_k=4, result_cap=300))
    _, msgs, max_tokens, schema, extra = be.sent[-1]
    assert max_tokens == 64 and schema is not None and "min_tokens" not in extra


def test_report_nodes_and_the_rankings_disagree():
    e, cal, M = ShapeEst(result_tokens=1000), Calib(), 16_000
    assert task_nodes("report", 4, e)[-1] == (0, e.base_prompt + e.report_system + 4000, e.report_out)
    mix = [("fanout", 2), ("fanout", 4), ("fanout", 8), ("react", 2), ("react", 4), ("react", 6), ("report", 2),
           ("report", 4)]
    L = max(rho + q + X for s, w in mix for rho, q, X in task_nodes(s, w, e))
    gpu = {m: zprime(task_nodes(*m, e), cal, None, L) for m in mix}
    zp = {m: zprime(task_nodes(*m, e), cal, M, L) for m in mix}
    # GPU work: a report task is cheaper than a 6-turn ReAct and a fan-out of 8; Z' (memory-time): it is dearer
    for other in (("fanout", 8), ("react", 4), ("react", 6)):
        assert gpu[("report", 2)] < gpu[other]
    for other in (("fanout", 8), ("react", 4)):
        assert zp[("report", 2)] > zp[other]


def test_longout_workload_draws_report_tasks():
    wl = make_workload([fixture_task()[0]], 1.0, 200.0, seed=2, shapes=("fanout", "react", "report"),
                       width={"fanout": [2, 4, 8], "react": [2, 4, 6], "report": [2, 4]}, slack=(1000, 1000))
    shapes = {at.shape for at in wl}
    assert shapes == {"fanout", "react", "report"}
    assert {at.width for at in wl if at.shape == "report"} <= {2, 4}
