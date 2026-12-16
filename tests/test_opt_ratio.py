"""scripts/opt_ratio.py: its lower bounds on OPT agree with the exact machinery of codesign.stochastic_theory on tiny
synthetic instances, and its log parsing counts the critical path conservatively."""

import csv
import importlib.util
import random
import sys
from fractions import Fraction as F
from pathlib import Path

from codesign import stochastic_theory as stt
from deadline_agent.multiagent import expected_max_delay
from deadline_agent.tools import DelayModel

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("opt_ratio", ROOT / "scripts" / "opt_ratio.py")
opt = importlib.util.module_from_spec(_spec)
sys.modules["opt_ratio"] = opt
_spec.loader.exec_module(opt)


def _law(rng):
    vals = rng.sample(range(0, 7), rng.choice([1, 2]))
    ps = [rng.randint(1, 3) for _ in vals]
    return stt.dist(*zip(vals, ps))


def _instance(rng, n_tasks=2):
    """Fan-out tasks (plan -> final with i.i.d. pieces) and ReAct chains, as HTask (exact) and LTask (script)."""
    H, L = [], []
    for _ in range(n_tasks):
        r = F(rng.randint(0, 4))
        law = _law(rng)
        if rng.random() < 0.5:
            plan = stt.HNode(q=rng.randint(1, 6), X=rng.randint(1, 4))
            n = rng.randint(1, 3)
            toks = [rng.randint(1, 5) for _ in range(n)]
            fin = stt.HNode(q=sum(toks) + rng.randint(0, 2), X=rng.randint(1, 3), rho=plan.l_plus,
                            pieces=tuple((law, t) for t in toks))
            H.append(stt.HTask(r, F(1), (plan, fin), ((0, 1, stt.det(0)),)))
            L.append(opt.LTask(r, [opt.LNode(X=plan.X, q0=plan.q, q=plan.q, lminus=plan.l_minus),
                                   opt.LNode(X=fin.X, q0=0, q=fin.q, lminus=fin.l_minus, lag_n=n)]))
        else:
            k = rng.randint(2, 3)
            nodes, rho = [], 0
            for _ in range(k):
                nd = stt.HNode(q=rng.randint(1, 6), X=rng.randint(1, 3), rho=rho)
                nodes.append(nd)
                rho = nd.l_plus
            H.append(stt.HTask(r, F(1), tuple(nodes), tuple((i, i + 1, law) for i in range(k - 1))))
            L.append(opt.LTask(r, [opt.LNode(X=nd.X, q0=nd.q, q=nd.q, lminus=nd.l_minus, lag_n=int(i > 0))
                                   for i, nd in enumerate(nodes)]))
    return H, L, law


def test_lower_bounds_match_exact_h_lower_bounds():
    rng = random.Random(7)
    for it in range(40):
        # one lag law shared by all tasks (the script assumes one DelayModel)
        H, L, _ = _instance(rng)
        law = _law(rng)
        H = [stt.HTask(T.r, T.w, tuple(stt.HNode(nd.q, nd.X, nd.rho, tuple((law, t) for _, t in nd.pieces))
                                       for nd in T.nodes),
                       tuple((u, v, stt.det(0) if T.nodes[v].pieces else law) for u, v, _ in T.arcs)) for T in H]
        cfg = stt.HCfg(alpha=F(1, rng.randint(1, 3)), a=F(rng.randint(2, 4)), m=2, Mp=stt.h_Lmax(H) + rng.randint(5, 30))
        lbcp, S = stt.h_lower_bounds(H, cfg, preload_aware=True)
        cal = opt.Cal(cfg.a, cfg.c, cfg.alpha)
        mine = opt.lower_bounds(L, cal, opt.Discrete(law), cfg.Mp - stt.h_Lmax(H))
        assert mine["cpE_sum"] == lbcp, it
        assert 2 * mine["load"]["open_shop"] == S, it
        # Smith(sigma) is (L2); every per-realization CP0 is at least the support-minimum one
        _, sig, _ = stt.h_sizes(H, cfg)
        assert mine["load"]["smith_sigma"] == stt.smith([T.w for T in H], sig)
        assert mine["cpm_sum"] <= lbcp
        # the restricted (L1) bound is never below the preload-aware one
        assert stt.h_lower_bounds(H, cfg, preload_aware=False)[0] >= lbcp


def test_srpt_is_the_exact_preemptive_single_machine_optimum():
    rng = random.Random(3)
    for _ in range(25):
        n = rng.randint(1, 4)
        rel = [rng.randint(0, 5) for _ in range(n)]
        p = [rng.randint(1, 4) for _ in range(n)]
        tasks = [stt.chain_task(r, 1, [stt.det(x)], []) for r, x in zip(rel, p)]
        assert opt.srpt(rel, p) == stt.opt_pmtn_dp(tasks, 1)


def test_expected_max_of_lag_laws():
    rng = random.Random(1)
    for _ in range(30):
        law = _law(rng)
        n = rng.randint(1, 4)
        assert opt.Discrete(law).e_max(n) == stt.mean(stt.dmax(*[law] * n))
    dm = opt.MixUniform.of(0.5, 4.0, 0.3, 4.0, 12.0)
    assert dm.e_max(1) == F(159, 40)  # 0.7 * 2.25 + 0.3 * 8
    assert dm.min_support() == F(1, 2)
    for n in (1, 2, 4, 8):
        num = expected_max_delay(DelayModel(0.5, 4.0, 0.3, 4.0, 12.0), n, dt=0.001)
        assert abs(float(dm.e_max(n)) - num) < 5e-3, (n, float(dm.e_max(n)), num)
    assert all(dm.e_max(n) < dm.e_max(n + 1) for n in range(1, 8))  # min over configs of n is conservative


def test_theorem_d_constant_matches_exact():
    rng = random.Random(5)
    for _ in range(20):
        H, _, _ = _instance(rng, n_tasks=3)
        cfg = stt.HCfg(alpha=F(1, rng.randint(1, 3)), a=F(rng.randint(2, 4)), m=2, Mp=stt.h_Lmax(H) + rng.randint(5, 30))
        nodes = [(nd.rho, nd.q, nd.X, nd.q0) for T in H for nd in T.nodes]
        mine = opt.thmD_constant_nodes(nodes, opt.Cal(cfg.a, cfg.c, cfg.alpha), cfg.Mp)
        assert mine["constant"] == stt.thmD_constant(H, cfg, preload_aware=True)


def test_answer_token_lower_bound():
    assert opt.answer_tokens_lb(None) == 1
    assert opt.answer_tokens_lb("") == 1
    assert opt.answer_tokens_lb("Miami") == 3  # answer|", Miami|"}
    assert opt.answer_tokens_lb("Miami Gardens, Florida") == 5
    assert opt.answer_tokens_lb("1987") == 2  # digits are not counted (conservative)
    # never more than the characters of the minimal JSON
    for a in ("yes", "U.S.", "Hopi", "supervisor of the royal works"):
        assert opt.answer_tokens_lb(a) <= len('{"answer":"' + a + '"}')


def _write(d, name, rows):
    with (d / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_build_tasks_takes_the_conservative_minimum(tmp_path):
    base = dict(deadline=1e4, status="ontime", t_last_tool=0, final_submit=0, final_first=0, final_cached_tokens=0,
                preload="off", gold="x", em=0, f1=0)
    def row(tid, shape, arr, lat, calls, n, P, ans, pre=0):
        return dict(base, task_id=tid, shape=shape, arrival=arr, end=arr + lat, answer=ans, model_calls=calls,
                    final_prompt_tokens=P, n_preloads=pre, n_tools=n, latency=lat)
    a = [row("q1#0", "fanout", 1.0, 10, 2, 4, 3000, "Miami"), row("q2#1", "react", 2.0, 30, 4, 2, 2500, "Hopi"),
         row("q3#2", "react", 3.0, 20, 3, 2, 2400, "")]
    b = [row("q1#0", "fanout", 1.0, 12, 3, 3, 3100, "Miami Gardens", pre=1), row("q2#1", "react", 2.0, 25, 4, 2, 2600, "Hopi"),
         row("q3#2", "react", 3.0, 22, 3, 2, 2400, "x")]
    _write(tmp_path, "tasks_r2_rule-fcfs_C0a.csv", a)
    _write(tmp_path, "tasks_r2_rule-zprime_C0b.csv", b)
    runs = opt.read_seed(tmp_path)
    assert {c: r for c, (r, _) in runs.items()} == {"C0a": "fcfs", "C0b": "zprime"}
    tasks, meta, lat = opt.build_tasks(runs, None, adaptive=True)
    f, r_done, r_cap = tasks
    assert [m["n"] for m in meta] == [3, 2, 2]  # min over configs
    assert f.nodes[1].lag_n == 3 and f.nodes[1].X == 3  # min(answer bound) = "Miami" -> 3
    assert f.nodes[1].q == 3000 - opt.TEMPLATE_CHARS - opt.system_chars("fanout", True)
    # ReAct, 4 calls, 2 searches: step, search, step, search, DONE step, final -> the final follows no lag
    assert [nd.lag_n for nd in r_done.nodes] == [0, 1, 1, 0]
    # ReAct, 3 calls, 2 searches (cap reached): step, search, step, search, final
    assert [nd.lag_n for nd in r_cap.nodes] == [0, 1, 1]
    assert lat == {"C0a": [10.0, 30.0, 20.0], "C0b": [12.0, 25.0, 22.0]}
    # a question drawn twice in one run gets no prefill / area credit
    _write(tmp_path, "tasks_r2_rule-fcfs_C0a.csv", a + [row("q1#3", "fanout", 4.0, 9, 2, 2, 3000, "y")])
    _write(tmp_path, "tasks_r2_rule-zprime_C0b.csv", b + [row("q1#3", "fanout", 4.0, 9, 2, 2, 3000, "y")])
    tasks, _, _ = opt.build_tasks(opt.read_seed(tmp_path), None, adaptive=True)
    assert tasks[0].nodes[1].q == 0 and tasks[3].nodes[1].q == 0 and tasks[1].nodes[-1].q > 0


def test_system_prompts_fit_the_shared_prefix_allowance():
    from deadline_agent.multiagent import react_messages
    from deadline_agent.prompts import evidence_log_messages
    for shape, adaptive, msgs in (("fanout", False, evidence_log_messages("Q?", ["e"])),
                                  ("react", False, react_messages("Q?", "", final=True)),
                                  ("react", True, react_messages("Q?", "", final=True, adaptive=True))):
        shared = msgs[0]["content"] + msgs[1]["content"].split("Q?")[0]
        assert len(shared) <= opt.system_chars(shape, adaptive) + len("Question: ")
        assert opt.system_chars(shape, adaptive) == len(msgs[0]["content"])
