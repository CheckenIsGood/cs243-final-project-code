"""Self-terminating agents (docs/experiment_plan.md Section 8.3, P1): with adaptive=True the agent decides its own
length up to the cap `width` (ReAct: the step writes DONE; fan-out: the planner picks how many searches), and the
result records the realized structure (n_tools). adaptive=False must keep the fixed-structure agents unchanged."""

from deadline_agent.clock import run_virtual
from deadline_agent.datasets import fixture_task
from deadline_agent.model_client import FakeBackend
from deadline_agent.multiagent import (REACT_SYSTEM, AgentTask, ServingLayer, CostEstimate, make_workload,
                                       react_done, react_messages, run_agent_task, serve)
from deadline_agent.prompts import plan_messages
from deadline_agent.tools import DelayModel

from codesign.client import CodesignLayer

DELAY = DelayModel(0.5, 4.0, 0.3, 4.0, 12.0)


class Recording(FakeBackend):
    def __init__(self, always_done: bool = False, **kw):
        super().__init__(**kw)
        self.sent, self.always_done = [], always_done

    def _output(self, messages, phase):
        if self.always_done and phase == "step":
            return "DONE"
        return super()._output(messages, phase)

    async def generate(self, messages, max_tokens, phase, schema=None, extra=None):
        self.sent.append((phase, messages))
        return await super().generate(messages, max_tokens, phase, schema, {k: v for k, v in (extra or {}).items()
                                                                              if k == "priority"})


def run(at, be, layer=None, **kw):
    return run_virtual(run_agent_task(at, be, layer or CodesignLayer("zprime"), DELAY, seed=0, top_k=4,
                                      result_cap=300, **kw))


def test_react_done_parsing():
    for t in ("DONE", "done", "Done.", "**DONE**", "DONE - the passages answer it", '"DONE"', "DONE\nmore"):
        assert react_done(t), t
    for t in ("Donald Trump birthplace", "", "search: DONE later", "Next: DONE"):
        assert not react_done(t), t


def test_adaptive_react_stops_and_records_its_length():
    task = fixture_task()[0]
    be = Recording(prefix_cache=True)
    r = run(AgentTask("t#0", task, 0.0, 1e4, "react", 8, adaptive=True), be)
    assert r.status == "ontime" and 1 <= r.n_tools < 8
    phases = [p for p, _ in be.sent]
    assert phases == ["step"] * (r.n_tools + 1) + ["final"]  # n searches, one DONE step, then the final call
    assert r.model_calls == r.n_tools + 2
    # the final prompt extends the step prompts (same system prompt), so the prefix is reused
    assert be.sent[-1][1][0] == be.sent[0][1][0]
    assert r.final_cached_tokens and r.final_cached_tokens > 0.5 * r.final_prompt_tokens


def test_adaptive_react_respects_the_cap_and_needs_one_search():
    task = fixture_task()[0]
    r = run(AgentTask("t#1", task, 0.0, 1e4, "react", 1, adaptive=True), Recording())
    assert r.n_tools == 1 and r.model_calls == 2  # cap reached: no DONE step
    be = Recording(always_done=True)
    r = run(AgentTask("t#2", task, 0.0, 1e4, "react", 8, adaptive=True), be)
    assert r.n_tools == 1 and r.model_calls == 3  # a DONE before any search is ignored; the second one stops


def test_fixed_react_is_unchanged():
    task = fixture_task()[0]
    be = Recording(always_done=True)  # DONE is not special when adaptive=False
    r = run(AgentTask("t#3", task, 0.0, 1e4, "react", 3), be)
    assert r.n_tools == 3 and r.model_calls == 4
    assert be.sent[0][1][0]["content"] == REACT_SYSTEM
    assert react_messages("q", "log")[1]["content"].endswith("\nNext query:")


def test_adaptive_fanout_lets_the_planner_choose():
    task = fixture_task()[0]
    be = Recording()
    r = run(AgentTask("t#4", task, 0.0, 1e4, "fanout", 8, adaptive=True), be)
    plan_prompt = be.sent[0][1][0]["content"]
    assert "between 1 and 8" in plan_prompt
    assert r.status == "ontime" and 1 <= r.n_tools <= 8 and r.model_calls == 2
    fixed = plan_messages("q", 4)[0]["content"]
    assert ("with at most 4 short, distinct search queries, most useful first." in fixed
            and "between" not in fixed)


def test_workload_flag_keeps_the_trace_and_survives_serve():
    tasks = [fixture_task()[0]]
    kw = dict(shapes=("fanout", "react"), width={"fanout": [2, 8], "react": [2, 6]}, slack=(1000, 1000))
    a = make_workload(tasks, 1.0, 20.0, seed=5, **kw)
    b = make_workload(tasks, 1.0, 20.0, seed=5, adaptive=True, **kw)
    assert [(x.arrival, x.shape, x.width) for x in a] == [(x.arrival, x.shape, x.width) for x in b]
    assert not any(x.adaptive for x in a) and all(x.adaptive for x in b)
    seen = []

    class Spy(ServingLayer):
        def priority(self, at, stage):
            seen.append(at.adaptive)
            return 0.0

    res = run_virtual(serve(b[:4], FakeBackend(), Spy("fcfs", CostEstimate()), DELAY, seed=1, top_k=4,
                            result_cap=300))
    assert all(x.status == "ontime" for x in res) and seen and all(seen)


# ---------------------------------------------------------------------------------------------------------------
# P2: predictor rules (codesign.client zpred / gittins)

from codesign.client import Calib, ShapeEst, adaptive_nodes, task_nodes, zprime  # noqa: E402

M, L = 16_000, 8184


def msgs_with(k: int):
    return [{"role": "user", "content": "".join(f'[c{i}] search("q{i}")\nres\n\n' for i in range(k))}]


def test_adaptive_nodes_shape():
    e = ShapeEst()
    assert adaptive_nodes("react", 8, 8, e) == task_nodes("react", 8, e)  # cap reached: no DONE step
    assert adaptive_nodes("fanout", 3, 8, e) == task_nodes("fanout", 3, e)
    nodes = adaptive_nodes("react", 3, 8, e)
    assert len(nodes) == 5 and nodes[:3] == task_nodes("react", 3, e)[:3]  # 3 steps, DONE step, final
    assert all(nodes[i + 1][0] > nodes[i][0] for i in range(len(nodes) - 1))  # context only grows


def test_predictor_rules_on_known_structure_equal_remaining_zprime():
    task = fixture_task()[0]
    at = AgentTask("t#9", task, 0.0, 1e4, "react", 4)  # not adaptive: N = width is known
    full = zprime(task_nodes("react", 4, ShapeEst()), Calib(), M, L)
    for rule in ("zpred", "gittins"):
        lay = CodesignLayer(rule, M_tokens=M, L_max=L)
        prios = [lay.request_extra(at, "step", "step", msgs_with(k), 48, None)["priority"] for k in range(4)]
        assert abs(prios[0] - full) < 1e-9
        assert all(a > b for a, b in zip(prios, prios[1:]))  # remaining work shrinks as the task runs
        fin = lay.request_extra(at, "final", "final", msgs_with(4), 64, None)["priority"]
        assert 0 < fin < prios[-1]


def test_point_mass_prior_and_gittins_bound():
    task = fixture_task()[0]
    at = AgentTask("t#10", task, 0.0, 1e4, "react", 8, adaptive=True)
    lay = CodesignLayer("zpred", M_tokens=M, L_max=L, prior={"react": {3: 1.0}})
    assert abs(lay.request_extra(at, "s", "step", msgs_with(0), 48, None)["priority"]
               - sum(lay.node_costs(at, 3))) < 1e-9
    # a spread-out length distribution: Gittins <= expected remaining (its last quantum is the whole task)
    prior = {"react": {1: 5.0, 8: 1.0}}
    zp = CodesignLayer("zpred", M_tokens=M, L_max=L, prior=prior)
    gi = CodesignLayer("gittins", M_tokens=M, L_max=L, prior=prior)
    for k in range(0, 8):
        a = zp.request_extra(at, "s", "step", msgs_with(k), 48, None)["priority"]
        b = gi.request_extra(at, "s", "step", msgs_with(k), 48, None)["priority"]
        assert b <= a + 1e-12
    # a task that is likely short (most mass at 1) ranks ahead of the same type with most mass at 8
    long_ = CodesignLayer("gittins", M_tokens=M, L_max=L, prior={"react": {1: 1.0, 8: 5.0}})
    assert gi.request_extra(at, "s", "step", msgs_with(0), 48, None)["priority"] < \
        long_.request_extra(at, "s", "step", msgs_with(0), 48, None)["priority"]


def test_predictor_learns_lengths_online_in_a_run():
    tasks = [fixture_task()[0]]
    wl = make_workload(tasks, 1.0, 15.0, seed=4, shapes=("fanout", "react"), width={"fanout": [8], "react": [8]},
                       slack=(1000, 1000), adaptive=True)
    for rule in ("zpred", "gittins"):
        be = Recording(prefix_cache=True)
        lay = CodesignLayer(rule, M_tokens=M, L_max=L)
        res = run_virtual(serve(wl, be, lay, DELAY, seed=1, top_k=4, result_cap=300))
        assert res and all(r.status == "ontime" for r in res)
        learned = {s: sum(c.values()) for s, c in lay.seen.items()}
        assert learned == {s: sum(r.shape == s for r in res) for s in learned}  # one observation per task
        for r in res:  # the learned length is the realized one
            assert r.n_tools in lay.seen[r.shape]


def test_progress_count_ignores_echoed_blocks_and_is_capped():
    from codesign.client import searches_done
    echoed = [{"role": "user", "content": 'Q\n\n[c1] search("[c0] search("x")")\nres\n\n[c2] search("y")\nres'}]
    assert searches_done(echoed) == 2
    task = fixture_task()[0]
    at = AgentTask("t#11", task, 0.0, 1e4, "react", 8, adaptive=True)
    for rule in ("zpred", "gittins"):
        lay = CodesignLayer(rule, M_tokens=M, L_max=L)
        for k in range(12):  # even a prompt with more blocks than the cap gives a finite priority
            prio = lay.request_extra(at, "s", "step", msgs_with(k), 48, None)["priority"]
            assert 0 < prio < float("inf")


# ---------------------------------------------------------------------------------------------------------------
# P3 v2: length replay (forced_n) and the oracle rule

def test_replay_forces_react_length_with_the_natural_call_pattern():
    task = fixture_task()[0]
    for n, done_says in ((3, True), (1, False), (5, False)):
        be = Recording(always_done=done_says, prefix_cache=True)
        r = run(AgentTask("t#20", task, 0.0, 1e4, "react", 8, adaptive=True, forced_n=n), be)
        assert r.status == "ontime" and r.n_tools == n
        assert [p for p, _ in be.sent] == ["step"] * (n + 1) + ["final"]  # n searches, the DONE step, final
    be = Recording(always_done=True)
    r = run(AgentTask("t#21", task, 0.0, 1e4, "react", 8, adaptive=True, forced_n=8), be)
    assert r.n_tools == 8 and r.model_calls == 9  # at the cap there is no DONE step, as in a natural run


def test_replay_forces_fanout_length():
    task = fixture_task()[0]
    for n in (1, 2, 6, 8):
        r = run(AgentTask("t#22", task, 0.0, 1e4, "fanout", 8, adaptive=True, forced_n=n), Recording())
        assert r.status == "ontime" and r.n_tools == n and r.model_calls == 2


def test_oracle_is_told_the_replayed_length_and_predictors_are_not():
    task = fixture_task()[0]
    at = AgentTask("t#23", task, 0.0, 1e4, "react", 8, adaptive=True, forced_n=2)
    orc = CodesignLayer("oracle", M_tokens=M, L_max=L)
    zp = CodesignLayer("zpred", M_tokens=M, L_max=L)
    p0 = orc.request_extra(at, "s", "step", msgs_with(0), 48, None)["priority"]
    assert abs(p0 - sum(orc.node_costs(at, 2))) < 1e-9
    free = AgentTask("t#24", task, 0.0, 1e4, "react", 8, adaptive=True)  # same task, length not replayed
    assert zp.request_extra(at, "s", "step", msgs_with(0), 48, None)["priority"] == \
        zp.request_extra(free, "s", "step", msgs_with(0), 48, None)["priority"]  # zpred ignores forced_n


def test_replay_lengths_reads_the_reference_run(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).parent.parent / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("real_multiagent", root / "real_multiagent.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    wl = make_workload([fixture_task()[0]], 1.0, 10.0, seed=3, shapes=("fanout", "react"),
                       width={"fanout": [8], "react": [8]}, slack=(1000, 1000), adaptive=True)
    d = tmp_path / "s3"
    d.mkdir()
    rows = "".join(f"{x.task_id},{i % 4}\n" for i, x in enumerate(wl))
    (d / "tasks_r2_rule-fcfs_C0a.csv").write_text("task_id,n_tools\n" + rows)
    out = rm.replay_lengths(wl, d, "C0a")
    assert [x.forced_n for x in out] == [max(1, i % 4) for i in range(len(wl))]
    assert [x.task_id for x in out] == [x.task_id for x in wl] and not any(x.forced_n for x in wl)
    assert rm.PRESETS["replay"]["adaptive"] and rm.PRESETS["replay"]["replay_cfg"] == "C0a"


def test_predictor_aging_interpolates_and_bounds_overtaking():
    """zpred_age: priority r_J + kappa * zpred_J, recomputed at every call. kappa = 0 is task FCFS; at every call
    it equals the arrival plus kappa times the zpred priority of the same call; a later task K is served first
    only if r_K - r_J < kappa * (zpred_J - zpred_K)."""
    task = fixture_task()[0]
    zp = CodesignLayer("zpred", M_tokens=M, L_max=L, learn=False)
    early = AgentTask("t#30", task, 0.0, 1e4, "react", 8, adaptive=True)
    late = AgentTask("t#31", task, 5.0, 1e4, "fanout", 8, adaptive=True)
    for kappa in (0.0, 1.0, 8.0, 64.0):
        ag = CodesignLayer("zpred_age", M_tokens=M, L_max=L, kappa=kappa, learn=False)
        for at, phase, k in ((early, "step", 0), (early, "step", 3), (late, "plan", 0), (late, "step", 2)):
            z = zp.request_extra(at, "s", phase, msgs_with(k), 48, None)["priority"]
            a = ag.request_extra(at, "s", phase, msgs_with(k), 48, None)["priority"]
            assert abs(a - (at.arrival + kappa * z)) < 1e-9
        pe = ag.request_extra(early, "s", "step", msgs_with(0), 48, None)["priority"]
        pl = ag.request_extra(late, "s", "plan", msgs_with(0), 48, None)["priority"]
        ze = zp.request_extra(early, "s", "step", msgs_with(0), 48, None)["priority"]
        zl = zp.request_extra(late, "s", "plan", msgs_with(0), 48, None)["priority"]
        assert (pl < pe) == (late.arrival - early.arrival < kappa * (ze - zl))
        if kappa == 0.0:
            assert pe < pl  # task FCFS


def test_length_law_is_seeded_capped_and_has_decreasing_hazard():
    """heavytail preset (Autellix's home turf): forced_n from a mixture of geometrics, the same for every config of a
    seed, within [1, cap], with a hazard rate P(N = n) / P(N >= n) that falls as n grows."""
    import importlib.util
    import sys
    from collections import Counter
    from pathlib import Path
    root = Path(__file__).parent.parent / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("real_multiagent", root / "real_multiagent.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    cfg = rm.PRESETS["heavytail"]
    wl = [AgentTask(f"q#{i}", fixture_task()[0], float(i), 1e9, "react", 16, adaptive=True) for i in range(3000)]
    a, b = rm.law_lengths(wl, cfg["length_law"], 5), rm.law_lengths(wl, cfg["length_law"], 5)
    assert [x.forced_n for x in a] == [x.forced_n for x in b]
    assert [x.forced_n for x in a] != [x.forced_n for x in rm.law_lengths(wl, cfg["length_law"], 6)]
    assert all(1 <= x.forced_n <= 16 for x in a)
    c, surv, hz = Counter(x.forced_n for x in a), len(a), []
    for n in range(1, 6):
        hz.append(c[n] / surv)
        surv -= c[n]
    assert all(h1 > h2 for h1, h2 in zip(hz, hz[1:]))
