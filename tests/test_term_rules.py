"""Heuristic and ablation rules of the term analysis (docs/final_plan.md Part A, scripts/term_analysis.py)."""

from itertools import combinations

from deadline_agent.datasets import fixture_task
from deadline_agent.multiagent import AgentTask as AT

from codesign.client import RULES, STATIC_RULES, Calib, CodesignLayer, ShapeEst, task_nodes, zprime, zterms

E6 = [("fanout", 2), ("fanout", 4), ("fanout", 8), ("react", 2), ("react", 4), ("react", 6), ("report", 2),
      ("report", 4)]
M, L = 16_000, 8184


def idx(rule, shape, width):
    at = AT(f"{shape}{width}#0", fixture_task()[0], 0.0, 1e3, shape, width)
    lay = CodesignLayer(rule, M_tokens=M, L_max=L)
    x = lay.request_extra(at, "s", "plan", [], 128, None)
    assert x["priority"] == lay.task_index(at)
    return x["priority"]


def test_new_rules_registered_and_static():
    for r in ("zprime_nomem", "mem_kick", "out_x_ctx", "ctx_tokens"):
        assert r in RULES and r in STATIC_RULES


def test_zterms_sum_to_zprime():
    e, cal = ShapeEst(), Calib()
    for s, w in E6:
        t = zterms(task_nodes(s, w, e), cal, M, L)
        assert abs(t["prefill"] + t["decode"] + t["kick"] + t["memory"] - zprime(task_nodes(s, w, e), cal, M, L)) < 1e-12


def test_rule_values_are_their_terms():
    e, cal = ShapeEst(), Calib()
    for s, w in E6:
        t = zterms(task_nodes(s, w, e), cal, M, L)
        assert abs(idx("zprime_nomem", s, w) - (t["prefill"] + t["decode"] + t["kick"])) < 1e-12
        assert abs(idx("mem_kick", s, w) - (t["memory"] + t["kick"])) < 1e-12
        assert abs(idx("out_x_ctx", s, w) - sum(X * (r + q + X) for r, q, X in task_nodes(s, w, e)) / 1e6) < 1e-12
        assert abs(idx("ctx_tokens", s, w) - sum(q + r for r, q, X in task_nodes(s, w, e)) / 1e3) < 1e-12


def test_mem_kick_orders_e6_types_like_zprime():
    """The term analysis' finding: prefill + decode never reorder the E6 agent types at 16k of KV."""
    for a, b in combinations(E6, 2):
        assert (idx("mem_kick", *a) < idx("mem_kick", *b)) == (idx("zprime", *a) < idx("zprime", *b))


def test_memory_term_reorders_reports():
    """Dropping the memory term moves a report task ahead of a six-turn ReAct task; Z' keeps it behind."""
    assert idx("zprime", "report", 2) > idx("zprime", "react", 4)
    assert idx("zprime_nomem", "report", 2) < idx("zprime_nomem", "react", 4)
