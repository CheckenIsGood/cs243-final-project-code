"""P4 (docs/experiment_plan.md Section 8.3; docs/stochastic_theory_ext.md Section 2): Theorem G with a RANDOM NUMBER
OF NODES. A self-terminating agent stops after node i with probability stop[i], revealed when node i ends
(PTask.stop). The proof of Thm G uses only that each task is a finite-state Markov work process with one available
node at a time, independent across tasks, and that lags are independent of everything else. These checks re-run
the Thm G chain of lemmas on tasks with random node counts. Exact rational arithmetic; fixed seeds."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction as F
from functools import lru_cache

from codesign.stochastic_theory import det, dist, opt_pmtn_dp
from codesign.stochastic_theory_ext import (
    DONE, PTask, chain_cp, expected_gittins_machines, expected_work, gittins, gittins_single_value, lb_cp_p,
    machine_ptask, p_realizations, quanta, realized_path, sim_gittins_machines, single_machine_opt, start_state,
    strip_release_and_lags, thmG_pathwise_bound, to_mtask, transitions, wsept_index,
)

from test_stochastic_theory_ext import _brute_index, _rd


def _stop_task(rng, pmax=3, lagmax=2, nmax=3):
    n = rng.choice([2, 2, 3] if nmax >= 3 else [2])
    stop = [rng.choice([F(0), F(1, 4), F(1, 2), F(3, 4)]) for _ in range(n - 1)]
    return machine_ptask(rng.randint(0, 2), rng.randint(1, 4), [_rd(rng, 1, pmax, rng.choice([1, 2])) for _ in range(n)],
                         [_rd(rng, 0, lagmax, rng.choice([1, 2])) for _ in range(n - 1)], stop)


def opt_na_m1(tasks) -> F:
    """Exact optimum of E[sum w C] over non-anticipatory preemptive policies on ONE machine with release dates and
    random lags, for machine-model work processes (unit work per step), including random node counts. State per
    task: (work-process state or DONE, time until available). Each unit step the policy runs one available task (or
    idles); waits count down; a finished node starts its lag, drawn from its law, after the step."""
    tasks = tuple(tasks)
    for T in tasks:
        assert all(nd.lump == 0 and nd.unit == 1 and nd.ctx == 0 for nd in T.nodes)

    def lag_law(T, s_before, s_after):
        if s_after == DONE or s_after[0] == s_before[0]:
            return [(0, F(1))]
        return [(int(v), p) for v, p in T.lags[s_before[0]]]

    @lru_cache(maxsize=None)
    def V(cfg):
        live = [t for t, (s, _) in enumerate(cfg) if s != DONE]
        if not live:
            return F(0)
        step_cost = sum(tasks[t].w for t in live)
        avail = [t for t in live if cfg[t][1] == 0]
        tick = tuple((s, max(0, wt - 1)) for s, wt in cfg)  # everyone not run: waits count down
        best = None
        for t in (avail or [None]):
            if t is None:  # nothing available: idle one unit
                v = V(tick)
            else:
                v = F(0)
                for p, _, nx in transitions(tasks[t], cfg[t][0]):
                    for lag, pl in lag_law(tasks[t], cfg[t][0], nx):
                        v += p * pl * V(tick[:t] + ((nx, lag),) + tick[t + 1:])
            if best is None or v < best:
                best = v
        return step_cost + best

    return V(tuple((start_state(T), int(T.r)) for T in tasks))


def test_new_dp_matches_the_existing_preemptive_dp_on_fixed_chains():
    rng = random.Random(11)
    from test_stochastic_theory_ext import _rt
    for _ in range(25):
        ts = [_rt(rng, pmax=3, lagmax=2) for _ in range(2)]
        assert opt_na_m1(ts) == opt_pmtn_dp([to_mtask(T) for T in ts], 1)


def test_stop_laws_are_consistent():
    rng = random.Random(12)
    for _ in range(40):
        T = _stop_task(rng)
        tot = ew = F(0)
        for prob, Ns, Ds in p_realizations([T]):
            tot += prob
            k = sum(1 for n in Ns[0] if n > 0)
            assert all(n > 0 for n in Ns[0][:k]) and all(n == 0 for n in Ns[0][k:])  # executed nodes are a prefix
            path = realized_path(T, Ns[0])
            assert len(path) == sum(Ns[0]) and path[-1][2] == DONE
            ew += prob * sum(Ns[0])
        assert tot == 1 and ew == expected_work(T)


def test_gittins_index_exact_and_quanta_decreasing_with_random_node_count():
    rng = random.Random(13)
    for _ in range(25):
        T = _stop_task(rng)
        T = PTask(F(0), T.w, T.nodes, tuple(det(0) for _ in T.lags), T.stop)
        x = start_state(T)
        assert gittins(T, x) == _brute_index(T, x)
        for prob, Ns, _ in p_realizations([T]):
            Q = quanta(T, Ns[0])
            assert all(Q[i][0] > Q[i + 1][0] for i in range(len(Q) - 1))
            assert sum(wk for _, wk, _ in Q) == sum(Ns[0])


def test_gittins_single_machine_optimal_with_random_node_count():
    """Lemma G2 / Gittins optimality: the quanta policy equals the exact single-machine optimum."""
    rng = random.Random(14)
    for _ in range(30):
        ts = strip_release_and_lags([_stop_task(rng) for _ in range(rng.choice([2, 3]))])
        assert gittins_single_value(ts) == single_machine_opt(ts)


def test_thmG_pathwise_bound_with_random_node_count():
    """Lemma G3 on every realization: C_J <= r_J + CP_J + (1/m) sum_{K != J} V_KJ, m in {1, 2, 3}."""
    rng = random.Random(15)
    checked = 0
    for _ in range(150):
        ts = [_stop_task(rng) for _ in range(rng.choice([2, 3]))]
        m = rng.choice([1, 2, 3])
        for prob, Ns, Ds in itertools.islice(p_realizations(ts), 8):
            C = sim_gittins_machines(ts, Ns, Ds, m)
            for c, b in zip(C, thmG_pathwise_bound(ts, Ns, Ds, m)):
                assert c <= b
                checked += 1
    assert checked > 1500


def test_thmG_two_approx_vs_exact_optimum_with_random_node_count():
    """E[ALG] <= LB_cp + Gitt_1 - sum w E[W] <= 2 OPT_na (m = 1, releases, lags, random node counts)."""
    rng = random.Random(16)
    worst = F(0)
    for _ in range(40):
        ts = [_stop_task(rng, pmax=2, lagmax=2, nmax=rng.choice([2, 3])) for _ in range(2)]
        alg = expected_gittins_machines(ts, 1)
        opt = opt_na_m1(ts)
        lb, g = lb_cp_p(ts), gittins_single_value(strip_release_and_lags(ts))
        ew = sum(T.w * expected_work(T) for T in ts)
        assert alg <= lb + g - ew and lb <= opt and g <= opt and alg <= 2 * opt
        worst = max(worst, alg / opt)
    print("worst E[ALG]/OPT_na with random node counts:", worst, float(worst))
    assert F(1) <= worst < F(3, 2)


def test_fixed_priority_fails_with_random_node_count():
    """Hypothesis check: a fixed (WSEPT) priority violates the Thm G bound when the node count is random (most
    tasks stop after a unit node, some continue to a long one). The stop decision needs the updated index."""
    long = dist((6, F(1)))
    for n in (3, 4):
        ts = [machine_ptask(0, 1, [det(1), long], [det(0)], [F(3, 4)]) for _ in range(n)]
        bound = lb_cp_p(ts) + gittins_single_value(ts) - sum(T.w * expected_work(T) for T in ts)
        assert expected_gittins_machines(ts, 1) <= bound < expected_gittins_machines(ts, 1, index=wsept_index)


def test_expected_remaining_index_is_not_optimal_but_gittins_is():
    """The P3 predictor zpred ranks by expected remaining work (SERPT-like). With random node counts it can be
    strictly worse than Gittins: three tasks that stop after a unit node w.p. 1/2 (else 6 more units) plus a
    3-unit job. Gittins attains the exact single-machine optimum, SERPT does not, and a fixed priority (the
    index at release, like Z' at the cap) is worse still."""
    from codesign.stochastic_theory_ext import DONE as _D

    def serpt(T, s):
        @lru_cache(maxsize=None)
        def R(x):
            return sum(p * (wk + (0 if nx == _D else R(nx))) for p, wk, nx in transitions(T, x))
        return T.w / R(s)

    ts = [machine_ptask(0, 1, [det(1), dist((6, F(1)))], [det(0)], [F(1, 2)]) for _ in range(3)]
    ts.append(machine_ptask(0, 1, [det(3)], []))
    opt = single_machine_opt(ts)
    assert opt == F(63, 2) == expected_gittins_machines(ts, 1)
    assert expected_gittins_machines(ts, 1, index=serpt) == 33 > opt
    assert expected_gittins_machines(ts, 1, index=wsept_index) == 36
