"""Machine checks for docs/aging_theory.md (aging priority r_J + gamma Z'_J/w_J on the Theorem D engine).
Each test is cited in the doc as [AG: name]. All arithmetic is exact (Fractions); instances use fixed seeds."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction as F

from codesign.aging_theory import (
    aging_expected_check, aging_order, aging_ratio_constant, backlog_family, backlog_weight_bound, charged_sum,
    inversion_excess, no_starvation_bound, overtakers_in_window, ratios, sharp_bound, spread_R, stream_family,
    stretch_phi,
)
from codesign.stochastic_theory import (
    HCfg, HNode, HTask, det, dist, h_bound, h_cp, h_Lmax, h_order, h_realizations, h_sizes, sim_hybrid, smith,
)

GAMMAS = (F(0), F(1, 4), F(1), F(4), None)  # None = gamma -> infinity (the index order of Theorem D)


def _rtask_h(rng, qmax=9, rmax=6):
    """Plan node -> tool fan-out (1-3 pieces with random lags) -> final node with the plan as parent context."""
    plan = HNode(q=rng.randint(1, qmax), X=rng.randint(1, 4))
    k = rng.randint(1, 3)
    pcs = tuple((dist(*[(v, 1) for v in rng.sample(range(0, 6), rng.choice([1, 2]))]), rng.randint(1, qmax))
                for _ in range(k))
    fin = HNode(q=sum(t for _, t in pcs) + rng.randint(0, 2), X=rng.randint(1, 3), rho=plan.l_plus, pieces=pcs)
    return HTask(F(rng.randint(0, rmax)), F(rng.randint(1, 4)), (plan, fin), ((0, 1, det(0)),))


def _cases(seed, n, kmax=5):
    rng = random.Random(seed)
    for _ in range(n):
        ts = [_rtask_h(rng) for _ in range(rng.randint(2, kmax))]
        L = h_Lmax(ts)
        Mp = rng.choice([None, L + rng.randint(L // 2, 3 * L), L + rng.randint(1, L // 2 + 1)])
        yield rng, ts, Mp


def test_lemmaAG1_sharpened_pathwise_bound_any_order_and_keep_policy():
    """C_J <= r_J + CP'_J + Z'_J + sum_{K in E_J u O_J} Z'_K <= Lemma D1's bound, for the aging order at every gamma,
    for random fixed orders, under every keep policy and preload; plus the no-starvation bound C_J <= T_J and the
    overtaking window. Dropping E_J or O_J breaks the bound (both sets are needed)."""
    checked = kick_runs = 0
    broken = {"E": 0, "O": 0}
    for rng, ts, Mp in _cases(21, 170):
        m = rng.choice([1, 2, 3])
        base = HCfg(alpha=F(1, 4), a=F(1), m=m, Mp=Mp)
        orders = [(g, aging_order(ts, base, g)) for g in GAMMAS]
        perm = list(range(len(ts)))
        rng.shuffle(perm)
        orders.append(("random", perm))
        for (g, o), (hold, pre) in itertools.product(orders, (("none", False), ("lru", True))):
            cfg = HCfg(alpha=base.alpha, a=base.a, m=m, Mp=Mp, hold=hold, preload=pre, seed=5)
            if g not in ("random", None):
                assert overtakers_in_window(ts, base, g, o)
            for prob, lag in itertools.islice(h_realizations(ts), 2):
                st = sim_hybrid(ts, lag, cfg, order=o)
                C = st["C"]
                kick_runs += st["kicks"] > 0
                sb = sharp_bound(ts, lag, base, o, C)
                hb = h_bound(ts, lag, base, o)
                T = no_starvation_bound(ts, lag, base, o)
                for J in range(len(ts)):
                    assert C[J] <= sb[J] <= hb[J]
                    assert C[J] <= T[J]
                    checked += 1
                for d in "EO":
                    broken[d] += any(c > b for c, b in zip(C, sharp_bound(ts, lag, base, o, C, drop=d)))
    assert checked > 10000 and kick_runs > 100
    assert broken["E"] > 50 and broken["O"] > 20


def test_lemmaAG3_decomposition_and_theoremAG4_exact_expectations():
    """Exact over all lag realizations, aging order, gamma in {0, 1/4, 1, 4, inf}:
    pathwise  sum w C <= sum w (r + CP') + Phi,  Phi <= Smith(Z') + Ext,  Ext <= (Gamma - 1)(Smith(Z') - sum w Z'),
              Ext <= G / gamma,  G <= N sum w (r - r_min);
    expected  E[ALG] <= (1+beta_cp) LB_cp + lam S + min{(E Gamma - 1) lam S, E N sum w (r - r_min) / gamma};
    Gamma <= R = max rho / min rho; Ext = 0 and Gamma = 1 for the index order (Theorem D is the gamma -> inf case);
    Gamma < gamma/(gamma - phi) whenever gamma > phi (stretch form); N <= the a-priori backlog bound."""
    n = stretch_cases = 0
    worst = F(0)
    for rng, ts, Mp in _cases(22, 110, kmax=4):
        cfg = HCfg(alpha=F(1, 4), a=F(1), m=rng.choice([1, 2]), Mp=Mp)
        R = spread_R(ts, cfg)
        for g in GAMMAS:
            r = aging_expected_check(ts, cfg, g)
            assert r["min_path_slack"] >= 0
            assert r["alg"] <= r["bound"]
            assert r["egam"] <= R
            if g is None:
                assert r["eext"] == 0 and r["egam"] == 1 and r["bound"] == r["thmD_bound"]
            worst = max(worst, r["alg"] / max(r["lbcp"], r["S"] / 2))
            o = r["order"]
            for prob, lag in itertools.islice(h_realizations(ts), 2):
                C = sim_hybrid(ts, lag, cfg, order=o)["C"]
                ie = inversion_excess(ts, cfg, o, C)
                if g is not None and g > 0:
                    assert all(ts[K].r < ts[J].r for K, J in ie["inv"])  # inversions only against earlier tasks
                    phi = stretch_phi(ts, cfg, C)
                    if g > phi:
                        assert ie["Gamma"] < g / (g - phi) or ie["Gamma"] == 1
                        stretch_cases += ie["Gamma"] > 1
                assert ie["N"] <= backlog_weight_bound(ts, lag, cfg, o)
            n += 1
    assert n == 550 and stretch_cases >= 10  # the stretch form is exercised with Gamma > 1
    assert worst < 2  # far below the proven constants (sanity of the checker, not part of the theorem)


def test_ratio_constant_uses_valid_lower_bounds():
    """The AG4 constant multiplies OPT lower bounds correctly: (1+bcp) LB_cp + lam S + extra <= const * OPT for any
    OPT >= max(LB_cp, S/2) and OPT >= sum w r (r >= 0); checked symbolically on the returned terms."""
    for rng, ts, Mp in _cases(23, 60, kmax=4):
        cfg = HCfg(alpha=F(1, 4), a=F(1), m=rng.choice([1, 2]), Mp=Mp)
        for g in GAMMAS:
            r = aging_expected_check(ts, cfg, g)
            opt_lb = max(r["lbcp"], r["S"] / 2)
            const = aging_ratio_constant(r["bcp"], r["lam"], r["egam"], r["eN"], g)
            # each term is bounded by its multiple of opt_lb: LB_cp <= OPT, S <= 2 OPT, sum w (r - r_min) <= LB_cp
            assert r["wr"] <= r["lbcp"]
            assert (1 + r["bcp"]) * r["lbcp"] + r["lam"] * r["S"] + r["extra"] <= const * opt_lb


def test_wrong_statement_thmD_verbatim_fails_for_aging_and_no_constant_ratio():
    """Plausible but FALSE: 'Theorem D's bound (1+beta_cp) LB_cp + lam S holds for the aging order' and 'aging has a
    constant ratio for fixed gamma'. Backlog family (k large tasks at 0, n = k^2 small ones just after the window):
    ALG_age exceeds the Theorem D bound, and ALG_age / max(LB_cp, S) grows linearly in k, while the index stays
    within a small constant of the same lower bound. AG4 (with its N/gamma term) still holds, nearly tight."""
    g = F(1, 2)
    prev = F(0)
    for k in (2, 4, 8):
        ts, lag, cfg = backlog_family(k, k * k, 40 * k, g)
        r = aging_expected_check(ts, cfg, g)
        assert r["alg"] > r["thmD_bound"]  # the verbatim Theorem D bound fails
        assert r["alg"] <= r["bound"] and r["min_path_slack"] >= 0  # Theorem AG4 holds
        assert r["eN"] == k
        lb = max(r["lbcp"], r["S"])  # unbounded memory: OPT >= Smith(sigma) = S
        idx = sum(sim_hybrid(ts, lag, cfg, order=aging_order(ts, cfg, None))["C"])
        ratio = r["alg"] / lb
        assert idx / lb < 2  # the index is near-optimal here
        assert ratio > F(5, 4) * k  # aging: linear in k = N, the AG4 extra term N/gamma = 2k
        assert ratio <= aging_ratio_constant(r["bcp"], r["lam"], r["egam"], r["eN"], g, unbounded_memory=True)
        assert ratio > prev
        prev = ratio
    # the larger gamma, the later the window closes and the smaller the loss at the same k
    ts, lag, cfg = backlog_family(8, 64, 640, F(2))
    r2 = aging_expected_check(ts, cfg, F(2))
    assert r2["alg"] / max(r2["lbcp"], r2["S"]) < prev


def test_wrong_statement_gamma_only_factor_fails():
    """Plausible but FALSE: 'aging loses at most a factor (1 + 1/gamma) on the Smith term', i.e.
    E[ALG] <= (1+beta_cp) LB_cp + (1 + 1/gamma) lam S. Fails on the backlog family (the loss depends on the backlog N,
    not on gamma alone)."""
    g = F(1, 2)
    ts, lag, cfg = backlog_family(8, 64, 320, g)
    r = aging_expected_check(ts, cfg, g)
    assert r["alg"] > (1 + r["bcp"]) * r["lbcp"] + (1 + 1 / g) * r["lam"] * r["S"]


def test_theoremAG2_index_starves_aging_does_not():
    """Stream family: a large task J at 0 and N small tasks saturating the prefill server. Under the index
    (gamma = inf) C_J grows with N (starvation); under aging C_J <= T_J and T_J does not depend on N once the
    stream outlasts the window gamma rho_J."""
    Ts, Cidx = [], []
    for N in (10, 20, 40, 80, 160):
        ts, lag, cfg = stream_family(N, 10)
        o = aging_order(ts, cfg, F(1))
        C = sim_hybrid(ts, lag, cfg, order=o)["C"]
        T = no_starvation_bound(ts, lag, cfg, o)
        assert C[0] <= T[0]
        assert all(c <= t for c, t in zip(C, T))
        Ts.append(T[0])
        oi = aging_order(ts, cfg, None)
        Cidx.append(sim_hybrid(ts, lag, cfg, order=oi)["C"][0])
        assert Cidx[-1] >= N  # J waits for the whole stream under the index
    assert len(set(Ts)) == 1  # aging: the same bound for every stream length
    assert Cidx == sorted(Cidx) and Cidx[-1] > 4 * Ts[0]


def test_aging_window_matches_client_rule_semantics():
    """Overtaking exactly inside the window (the client's zprime_age semantics, with gamma = kappa): a later task K
    is ranked above J iff r_K - r_J < gamma (rho_J - rho_K) (ties go to the lower task id)."""
    cfg = HCfg(alpha=F(1), a=F(1), m=1)
    big = HTask(F(0), F(1), (HNode(q=20, X=1),))
    for g in (F(0), F(1, 2), F(3)):
        for dt in (F(0), F(1), F(9), F(27), F(28), F(100)):
            small = HTask(dt, F(1), (HNode(q=1, X=1),))
            ts = [big, small]
            rho = ratios(ts, cfg)
            o = aging_order(ts, cfg, g)
            window = g * (rho[0] - rho[1])
            assert (o[0] == 1) == (dt < window)
    # gamma = 0 is task FCFS; gamma -> inf is the index order
    ts = [big, HTask(F(5), F(1), (HNode(q=1, X=1),))]
    assert aging_order(ts, cfg, F(0)) == [0, 1] and aging_order(ts, cfg, None) == [1, 0] == h_order(ts, cfg)
    assert aging_order(ts, cfg, F(10 ** 6)) == [1, 0]
