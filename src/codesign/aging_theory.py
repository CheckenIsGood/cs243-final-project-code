"""Exact machinery for docs/aging_theory.md: the aging priority r_J + gamma * Z'_J / w_J on the Theorem D engine.

The policy is policy P of docs/stochastic_theory.md Section 4.2 (priority-prefix admission with kicks, prefill
server, m decode machines, any keep policy), with the task order changed from Smith's rule on Z' (the index) to
the aging order pi_J = r_J + gamma * rho_J, rho_J = Z'_J / w_J, smaller first, ties by task id. gamma = 0 is task
FCFS; gamma = None stands for gamma -> infinity (the index order h_order). In the client the same rule is
`zprime_age` with `kappa` = gamma (here gamma, because kappa_y is the kick charge in the theory).

Everything reuses the exact simulator and bounds of codesign.stochastic_theory (Fractions throughout); nothing
there is modified.

Contents
- aging_order, ratios, priorities
- sharp_bound: Lemma AG1 (pathwise bound for ANY fixed task order, counting only tasks alive while J is)
- no_starvation_bound: Theorem AG2 (explicit per-task completion bound T_J, by recursion in release order)
- inversions / inversion_excess: the pairs on which a fixed order pays more than Smith's rule (Lemma AG3)
- aging_bound_terms, aging_expected_check: Theorem AG4 (aggregate bound) evaluated exactly over all lag
  realizations
- backlog_family: the lower-bound family (k large tasks, then n small ones) showing that the extra N/gamma term
  cannot be dropped, so no constant ratio independent of the instance holds for fixed gamma
- stream_family: the starvation family (the index starves a large task; aging does not)
"""

from __future__ import annotations

from fractions import Fraction as F
from typing import Sequence

from codesign.stochastic_theory import (
    HCfg, HNode, HTask, h_constants, h_cp, h_lower_bounds, h_order, h_realizations, h_sizes, sim_hybrid, smith,
)


# --------------------------------------------------------------------------------------------- order, ratios
def ratios(tasks: Sequence[HTask], cfg: HCfg) -> list[F]:
    """rho_J = Z'_J / w_J (the index of Theorem D, smaller first)."""
    Z, _, _ = h_sizes(tasks, cfg)
    return [z / T.w for z, T in zip(Z, tasks)]


def priorities(tasks, cfg, gamma) -> list[F]:
    """pi_J = r_J + gamma rho_J (gamma finite)."""
    rho = ratios(tasks, cfg)
    return [T.r + F(gamma) * p for T, p in zip(tasks, rho)]


def aging_order(tasks: Sequence[HTask], cfg: HCfg, gamma) -> list[int]:
    """Task order of the aging rule, highest priority first; ties by task id. gamma=None is the index order."""
    if gamma is None:
        return h_order(tasks, cfg)
    pi = priorities(tasks, cfg, gamma)
    return sorted(range(len(tasks)), key=lambda t: (pi[t], t))


def _pos(order):
    return {t: i for i, t in enumerate(order)}


# ------------------------------------------------------------------------- Lemma AG1 (sharpened Lemma D1)
def interferers(tasks, order, C, J) -> tuple[list[int], list[int]]:
    """(E_J, O_J) of Lemma AG1 for the realized completion times C:
    E_J = {K != J ranked above J : r_K <= r_J < C_K}  (earlier tasks still alive when J arrives),
    O_J = {K != J ranked above J : r_J < r_K < C_J}   (later tasks that overtake J before it completes)."""
    pos = _pos(order)
    rJ = tasks[J].r
    E = [K for K in range(len(tasks)) if K != J and pos[K] < pos[J] and tasks[K].r <= rJ < C[K]]
    O = [K for K in range(len(tasks)) if K != J and pos[K] < pos[J] and rJ < tasks[K].r < C[J]]
    return E, O


def sharp_bound(tasks, lag, cfg: HCfg, order, C, drop: str | None = None) -> list[F]:
    """Lemma AG1: C_J <= r_J + CP'_J + Z'_J + sum_{K in E_J u O_J} Z'_K, for any fixed task order.
    drop='E' or 'O' removes one set (mutations, which must fail somewhere)."""
    Z, _, _ = h_sizes(tasks, cfg)
    out = []
    for J, T in enumerate(tasks):
        E, O = interferers(tasks, order, C, J)
        S = (E if drop != "E" else []) + (O if drop != "O" else [])
        out.append(T.r + h_cp(T, lag[J], cfg, "alg") + Z[J] + sum(Z[K] for K in S))
    return out


# ------------------------------------------------------------------------ Theorem AG2 (no starvation)
def no_starvation_bound(tasks, lag, cfg: HCfg, order) -> list[F]:
    """Theorem AG2: T_J defined in release order by
    T_J = r_J + CP'_J + Z'_J + sum{Z'_K : K ranked above J, r_K < r_J < T_K, or r_K = r_J}
                             + sum{Z'_K : K ranked above J, r_K > r_J}.
    C_J <= T_J on every realization. For the aging order the last set is inside the window
    r_J < r_K <= r_J + gamma (rho_J - rho_K) (no task is overtaken by an unbounded stream)."""
    Z, _, _ = h_sizes(tasks, cfg)
    pos = _pos(order)
    n = len(tasks)
    T = [None] * n
    for J in sorted(range(n), key=lambda t: (tasks[t].r, t)):
        rJ = tasks[J].r
        tot = rJ + h_cp(tasks[J], lag[J], cfg, "alg") + Z[J]
        for K in range(n):
            if K == J or pos[K] > pos[J]:
                continue
            rK = tasks[K].r
            if rK > rJ or rK == rJ or T[K] > rJ:  # T[K] is set: r_K < r_J was processed earlier
                tot += Z[K]
        T[J] = tot
    return T


def overtakers_in_window(tasks, cfg, gamma, order) -> bool:
    """Every K ranked above J with r_K > r_J satisfies r_K - r_J <= gamma (rho_J - rho_K) (with equality only on
    a tie of pi broken in K's favor), hence r_K - r_J <= gamma rho_J."""
    rho = ratios(tasks, cfg)
    pos = _pos(order)
    g = F(gamma)
    for J in range(len(tasks)):
        for K in range(len(tasks)):
            if pos[K] < pos[J] and tasks[K].r > tasks[J].r:
                d = tasks[K].r - tasks[J].r
                if d > g * (rho[J] - rho[K]) or (d == g * (rho[J] - rho[K]) and K > J) or d > g * rho[J]:
                    return False
    return True


# ------------------------------------------------------------------------ Lemma AG3 (inversion excess)
def inversions(tasks, cfg, order, C) -> list[tuple[int, int]]:
    """Inv = pairs (K, J) with K in E_J u O_J (Lemma AG1) and rho_K > rho_J. These are the only pairs on which the
    charged sum pays more than Smith's rule (Lemma AG3, any fixed order). For the aging order every such K is in
    E_J and r_K < r_J when gamma > 0 (r_K <= r_J when gamma = 0)."""
    rho = ratios(tasks, cfg)
    out = []
    for J in range(len(tasks)):
        E, O = interferers(tasks, order, C, J)
        out += [(K, J) for K in E + O if rho[K] > rho[J]]
    return out


def stretch_phi(tasks, cfg, C) -> F:
    """phi = max_K (C_K - r_K) / rho_K (weighted Z'-stretch of the run). If gamma > phi, Gamma < gamma/(gamma-phi)."""
    rho = ratios(tasks, cfg)
    return max((c - T.r) / p for T, c, p in zip(tasks, C, rho))


def backlog_weight_bound(tasks, lag, cfg, order) -> F:
    """A priori bound on N (no simulation): N_J <= sum{w_K : K ranked above J, rho_K > rho_J, r_K = r_J or
    r_K < r_J < T_K}, with T from Theorem AG2 (C_K <= T_K)."""
    rho = ratios(tasks, cfg)
    T = no_starvation_bound(tasks, lag, cfg, order)
    pos = _pos(order)
    best = F(0)
    for J in range(len(tasks)):
        rJ = tasks[J].r
        tot = sum((tasks[K].w for K in range(len(tasks)) if K != J and pos[K] < pos[J] and rho[K] > rho[J]
                   and (tasks[K].r == rJ or tasks[K].r < rJ < T[K])), F(0))
        best = max(best, tot)
    return best


def charged_sum(tasks, cfg, order, C) -> F:
    """Phi = sum_J w_J (Z'_J + sum_{K in E_J u O_J} Z'_K): the interference part of Lemma AG1, summed."""
    Z, _, _ = h_sizes(tasks, cfg)
    tot = F(0)
    for J, T in enumerate(tasks):
        E, O = interferers(tasks, order, C, J)
        tot += T.w * (Z[J] + sum(Z[K] for K in E + O))
    return tot


def inversion_excess(tasks, cfg, order, C) -> dict:
    """Ext = sum_{(K,J) in Inv} w_J w_K (rho_K - rho_J), Gamma = max(1, max_Inv rho_K / rho_J),
    N = max_J sum_{K : (K,J) in Inv} w_K, and the release-gap form G = sum_Inv w_J w_K (r_J - r_K)."""
    rho = ratios(tasks, cfg)
    inv = inversions(tasks, cfg, order, C)
    ext = sum((tasks[J].w * tasks[K].w * (rho[K] - rho[J]) for K, J in inv), F(0))
    gam = max([F(1)] + [rho[K] / rho[J] for K, J in inv])
    NJ = [sum((tasks[K].w for K, J2 in inv if J2 == J), F(0)) for J in range(len(tasks))]
    G = sum((tasks[J].w * tasks[K].w * (tasks[J].r - tasks[K].r) for K, J in inv), F(0))
    return dict(inv=inv, ext=ext, Gamma=gam, N=max(NJ) if NJ else F(0), NJ=NJ, G=G)


def spread_R(tasks, cfg) -> F:
    """R = max rho / min rho (a deterministic bound on Gamma, valid for every fixed order, including FCFS)."""
    rho = ratios(tasks, cfg)
    return max(rho) / min(rho)


# ------------------------------------------------------------------------ Theorem AG4 (aggregate bound)
def aging_expected_check(tasks, cfg: HCfg, gamma, hold_cfg: HCfg | None = None) -> dict:
    """Evaluate every quantity of Theorem AG4 exactly over all lag realizations for the aging order.
    Returns E[ALG], LB_cp, S = S(sigma + A/M), constants, E[Ext], E[Gamma], E[N], Smith(Z'), and the pathwise
    residuals (each must be >= 0)."""
    order = aging_order(tasks, cfg, gamma)
    run_cfg = hold_cfg if hold_cfg is not None else cfg
    Z, _, _ = h_sizes(tasks, cfg)
    w = [T.w for T in tasks]
    smZ = smith(w, Z)
    rmin = min(T.r for T in tasks)
    wr = sum(T.w * (T.r - rmin) for T in tasks)
    alg = eext = egam = eN = F(0)
    min_path = None  # min over realizations of the pathwise slack of Lemma AG3 + Lemma AG1
    for prob, lag in h_realizations(tasks):
        C = sim_hybrid(tasks, lag, run_cfg, order=order)["C"]
        a = sum(T.w * c for T, c in zip(tasks, C))
        ie = inversion_excess(tasks, cfg, order, C)
        base = sum(T.w * (T.r + h_cp(T, lag[t], cfg, "alg")) for t, T in enumerate(tasks))
        phi = charged_sum(tasks, cfg, order, C)
        slack = min(
            base + phi - a,  # Lemma AG1 summed
            smZ + ie["ext"] - phi,  # Lemma AG3 (decomposition)
            (ie["Gamma"] - 1) * (smZ - sum(x * z for x, z in zip(w, Z))) - ie["ext"],  # Ext <= (Gamma-1)(Smith - diag)
            (ie["G"] / F(gamma) - ie["ext"]) if gamma not in (None, 0) else F(0),  # Ext <= G / gamma
            (ie["N"] * wr / F(gamma) - ie["G"] / F(gamma)) if gamma not in (None, 0) else F(0),  # G <= N sum w(r-rmin)
        )
        min_path = slack if min_path is None else min(min_path, slack)
        alg += prob * a
        eext += prob * ie["ext"]
        egam += prob * ie["Gamma"]
        eN += prob * ie["N"]
    lbcp, S = h_lower_bounds(tasks, cfg)
    bcp, b, th = h_constants(tasks, cfg)
    lam = max(1 + b, th)
    extra_gamma = (egam - 1) * lam * S
    extra_N = (eN * wr / F(gamma)) if gamma not in (None, 0) else None
    extra = extra_gamma if extra_N is None else min(extra_gamma, extra_N)
    bound = (1 + bcp) * lbcp + lam * S + extra
    return dict(alg=alg, lbcp=lbcp, S=S, bcp=bcp, beta=b, theta=th, lam=lam, eext=eext, egam=egam, eN=eN,
                smithZ=smZ, wr=wr, bound=bound, thmD_bound=(1 + bcp) * lbcp + lam * S, min_path_slack=min_path,
                extra=extra, order=order)


def aging_ratio_constant(bcp, lam, egam, eN, gamma, unbounded_memory: bool = False) -> F:
    """Theorem AG4 constant: (1 + beta_cp) + c lam + min{c (E Gamma - 1) lam, E N / gamma}, c = 2 (c = 1 with
    unbounded memory, where S = Smith(sigma) <= OPT). Uses OPT >= LB_cp >= sum w r (r >= 0), OPT >= S / c."""
    c = 1 if unbounded_memory else 2
    alt = c * (egam - 1) * lam
    if gamma not in (None, 0):
        alt = min(alt, eN / F(gamma))
    return (1 + bcp) + c * lam + alt


# ------------------------------------------------------------------------ lower-bound and starvation families
def backlog_family(k: int, n: int, Q: int, gamma: F):
    """k large tasks (q = Q, X = 1) at time 0, then n small tasks (q = 1, X = 1) all released just after the
    aging window gamma (rho_large - rho_small) closes, so they queue behind every large task. Unit weights,
    alpha = a = 1, m = 1, unbounded memory (beta = beta_cp = 0, theta = 1). Under the index the small tasks preempt;
    under aging they wait ~ kQ each, while their release dates are only ~ gamma Q."""
    cfg = HCfg(alpha=F(1), a=F(1), m=1)
    big = [HTask(F(0), F(1), (HNode(q=Q, X=1),)) for _ in range(k)]
    zb, zs = F(Q + 1), F(2)  # Z' = alpha q + c X
    r_small = F(gamma) * (zb - zs) + F(1, 2)
    small = [HTask(r_small, F(1), (HNode(q=1, X=1),)) for _ in range(n)]
    ts = big + small
    return ts, [{} for _ in ts], cfg


def stream_family(N: int, Q: int, gap: F = F(1)):
    """One large task J (q = Q, X = 1) at time 0 and a stream of N small tasks (q = 1, X = 1) released every `gap`
    from time 1/2: with gap = alpha the stream keeps the prefill server busy, so under the index J waits for the
    whole stream (C_J grows with N); under aging J completes by T_J, independent of N."""
    cfg = HCfg(alpha=F(1), a=F(1), m=1)
    J = HTask(F(0), F(1), (HNode(q=Q, X=1),))
    ys = [HTask(F(1, 2) + i * gap, F(1), (HNode(q=1, X=1),)) for i in range(N)]
    ts = [J] + ys
    return ts, [{} for _ in ts], cfg
