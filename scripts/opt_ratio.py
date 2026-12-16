"""ALG / LB: each GPU run against a lower bound on the engine optimum OPT (docs/stochastic_theory.md Section 4.1).

Promised in report/main.tex ("Remaining Challenges and Plan", item 4) and docs/experiment_plan.md Section 4
("realized lower bounds ... ALG/LB for H5"). Uses only the logged per-task CSVs (no GPU).

Bound (valid against every non-anticipatory engine schedule at speed 1 with memory M, i.e. the UNRESTRICTED
benchmark of Theorem D, which may prefill returned fan-out pieces before the node is available):

  (L1^0) C_J >= r_J + CP0_J on every lag realization, CP0_J = sum over J's LLM chain of
         alpha q0_y + (a + c) X_y plus the lags on the path. Hence sum_J (r_J + E CP0_J) <= E[OPT].
  (L2)   GPU time: OPT dominates one machine with sizes sigma_J = sum_y alpha q_y + c X_y, so with release dates
         and unit weights SRPT(sigma; r) <= OPT (exact optimum of 1|r_j,pmtn|sum C_j); Smith(sigma) too.
  (L3)   memory area: A_J = sum_y l-_y (a + c) X_y; SRPT(A/M; r) <= OPT.
  (L2+L3) S(sigma + A/M) / 2 <= OPT (concurrent open shop).
  LB = max of the four (a max of valid lower bounds is one).

What is logged per task (tasks_*.csv): arrival, end, latency, shape, model_calls, n_preloads, n_tools, the final
call's prompt tokens and its answer text. NOT logged: the realized tool lags, and the prompt / completion token
counts of non-final calls (and the final's completion count). So, conservatively:
  - X_y >= 1 for every non-final call; X_final >= a certified count from the answer text (see answer_tokens_lb);
  - q0_y = 0 for every node (Section 4.1: "q0 = 0 is always valid"); prefill matters only in sigma and the area;
  - only the final node's prompt (minus an upper bound on prefix tokens shared with other tasks) enters sigma and
    the area; a task whose question is also drawn by another task of the same run gets 0 there;
  - lags: E-variant uses the exact expectation of the DelayModel law (max of n i.i.d. for a fan-out, n means for a
    ReAct chain) -> a lower bound on E[OPT]; strict variant uses the support minimum (0.5 s) per lag -> a lower
    bound on OPT for EVERY realization (hence on this run's realization).
  - token counts / structure differ slightly across configs (greedy decoding is not batch invariant), so per seed
    the bound takes the minimum over configs of every count; the LB is then valid for every config's instance.

Ratios reported per config:  flow = sum(C - r) / sum(CP0)  (the latency objective the sweeps measure; the CP term
is per task, so this is a valid ratio per task class too), and obj = sum C / LB (Theorem D's objective sum w C,
absolute times from the run start, which the proven constant refers to).

Usage (from the repo root):
  python scripts/opt_ratio.py results/sweep_a --kv kv1000 [--out results/opt_ratio/sweep_a.md]
  python scripts/opt_ratio.py results/sweep --kv kv1000 --ntools-from results/sweep_a/kv1000   (no n_tools column)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Shared prefix of the final prompt across tasks (chat template + system + "Question: "): its token count is at most
# its character count (every token covers >= 1 byte; the text is ASCII). Copied from deadline_agent.prompts /
# multiagent so this file has no import side effects; checked against the source in tests/test_opt_ratio.py.
TEMPLATE_CHARS = 96  # "<|im_start|>system\n" ... "<|im_end|>\n<|im_start|>user\n" + "Question: " (generous)
RULE_NAMES = {"fcfs": "vLLM FCFS", "zprime": "Z' (ours)", "task_fcfs": "Continuum-like", "plas": "Autellix-like",
              "area": "LAMPS-like", "zprime_nokick": "Z' w/o kick", "gpu_work": "GPU work only",
              "zprime_age": "Z' + aging", "zpred": "Z' predicted", "gittins": "Gittins", "oracle": "oracle length",
              "zpred_age": "zpred + aging"}


# ----------------------------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class Cal:
    a: float  # s, batch-1 step overhead
    c: float  # s per running sequence per step
    alpha: float  # s per prefill token

    @property
    def step(self) -> float:
        """Every decode step takes at least a + c (one running sequence)."""
        return self.a + self.c


def load_cal(profile: Path) -> Cal:
    p = json.loads(profile.read_text())
    return Cal(p["a"], p["c"], p.get("alpha", 1.14e-4))


# ------------------------------------------------------------------------------------------------ lag laws
def _fr(x):
    return x if isinstance(x, Fraction) else Fraction(str(x)) if isinstance(x, float) else Fraction(x)


@dataclass(frozen=True)
class MixUniform:
    """deadline_agent.tools.DelayModel: Uniform[lo, hi] w.p. 1 - p, Uniform[slo, shi] w.p. p (exact arithmetic)."""
    lo: Fraction
    hi: Fraction
    p: Fraction = Fraction(0)
    slo: Fraction = Fraction(0)
    shi: Fraction = Fraction(0)

    @classmethod
    def of(cls, lo, hi, p=0, slo=0, shi=0):
        return cls(*map(_fr, (lo, hi, p, slo, shi)))

    def comps(self):
        out = [(1 - self.p, self.lo, self.hi)]
        if self.p > 0:
            out.append((self.p, self.slo, self.shi))
        return out

    def cdf(self, x: Fraction) -> Fraction:
        s = Fraction(0)
        for w, lo, hi in self.comps():
            s += w * (Fraction(0) if x <= lo else Fraction(1) if x >= hi else (x - lo) / (hi - lo))
        return s

    def min_support(self) -> Fraction:
        return min(lo for _, lo, _ in self.comps())

    def e_max(self, n: int) -> Fraction:
        """E[max of n i.i.d. draws] = int_0^xmax (1 - F(x)^n) dx, exact: F is piecewise linear between the
        breakpoints, and int over [x0, x1] of F^n = (x1 - x0)(F1^(n+1) - F0^(n+1)) / ((n+1)(F1 - F0))."""
        if n <= 0:
            return Fraction(0)
        pts = sorted({Fraction(0)} | {b for _, lo, hi in self.comps() for b in (lo, hi)})
        tot = Fraction(0)
        for x0, x1 in zip(pts, pts[1:]):
            f0, f1 = self.cdf(x0), self.cdf(x1)
            intg = (x1 - x0) * f0**n if f1 == f0 else (x1 - x0) * (f1 ** (n + 1) - f0 ** (n + 1)) / ((n + 1) * (f1 - f0))
            tot += (x1 - x0) - intg
        return tot


@dataclass(frozen=True)
class Discrete:
    """Finite law ((value, prob), ...): used by the tests to compare with codesign.stochastic_theory."""
    pairs: tuple

    def cdf_at(self, v):
        return sum((p for x, p in self.pairs if x <= v), Fraction(0))

    def min_support(self):
        return min(x for x, p in self.pairs if p > 0)

    def e_max(self, n: int):
        if n <= 0:
            return Fraction(0)
        vals = sorted({x for x, _ in self.pairs})
        tot, prev = Fraction(0), Fraction(0)
        for v in vals:
            f = self.cdf_at(v)
            tot += v * (f**n - prev**n)
            prev = f
        return tot


# --------------------------------------------------------------------------------------------- task bounds
@dataclass
class LNode:
    """An LLM node on a task's chain, with LOWER bounds on its token counts. q0: prompt tokens that arrive only at
    availability (enter the critical path); q: prompt tokens the task itself must prefill (sigma); lminus: tokens
    the node holds while decoding (area); X: decode tokens; lag_n: number of i.i.d. tool lags on the arc INTO this
    node whose max is waited for (0 = none; a ReAct step has 1, a fan-out final n)."""
    X: int = 1
    q0: int = 0
    q: int = 0
    lminus: int = 0
    lag_n: int = 0


@dataclass
class LTask:
    r: float
    nodes: list = field(default_factory=list)  # chain, in execution order
    w: float = 1


def cp0(T: LTask, cal, lag, mode: str = "E"):
    """r-relative critical path of (L1^0): sum of node lengths alpha q0 + (a + c) X plus the arc lags. mode 'E'
    gives E[CP0] (exact, CP0 is a sum over a chain so expectation is linear); 'min' the realization-free minimum
    (every lag at the support minimum)."""
    s = 0
    for nd in T.nodes:
        s += cal.alpha * nd.q0 + (cal.a + cal.c) * nd.X
        if nd.lag_n:
            s += lag.e_max(nd.lag_n) if mode == "E" else lag.min_support()
    return s


def sigma_area(T: LTask, cal):
    sig = sum(cal.alpha * nd.q + cal.c * nd.X for nd in T.nodes)
    area = sum(nd.lminus * (cal.a + cal.c) * nd.X for nd in T.nodes)
    return sig, area


def smith(ws, sizes):
    idx = sorted(range(len(ws)), key=lambda i: (-(ws[i] / sizes[i]) if sizes[i] > 0 else -float("inf"), i))
    cum = tot = 0
    for i in idx:
        cum += sizes[i]
        tot += ws[i] * cum
    return tot


def srpt(rel, sizes):
    """Optimal sum of completion times on one machine with release dates and preemption (unit weights): SRPT."""
    import heapq
    jobs = sorted(zip(rel, sizes))
    t, i, tot, heap = None, 0, 0, []
    while i < len(jobs) or heap:
        if not heap:
            t = jobs[i][0] if t is None else max(t, jobs[i][0])
        while i < len(jobs) and jobs[i][0] <= t:
            heapq.heappush(heap, jobs[i][1])
            i += 1
        p = heapq.heappop(heap)
        nxt = jobs[i][0] if i < len(jobs) else None
        if nxt is not None and t + p > nxt:
            heapq.heappush(heap, p - (nxt - t))
            t = nxt
        else:
            t = t + p
            tot += t
    return tot


def lower_bounds(tasks, cal, lag, M):
    """Per-task E[CP0] and min CP0, and the four global lower bounds on sum C (expected / strict)."""
    cpE = [cp0(T, cal, lag, "E") for T in tasks]
    cpm = [cp0(T, cal, lag, "min") for T in tasks]
    sa = [sigma_area(T, cal) for T in tasks]
    rel, ws = [T.r for T in tasks], [T.w for T in tasks]
    unit = all(w == 1 for w in ws)
    load = {
        "smith_sigma": smith(ws, [s for s, _ in sa]),
        "open_shop": smith(ws, [s + a / M for s, a in sa]) / 2,
    }
    if unit:
        load["srpt_sigma"] = srpt(rel, [s for s, _ in sa])
        load["srpt_area"] = srpt(rel, [a / M for _, a in sa])
    cpE_sum = sum(w * (r + c) for w, r, c in zip(ws, rel, cpE))
    cpm_sum = sum(w * (r + c) for w, r, c in zip(ws, rel, cpm))
    return dict(cpE=cpE, cpm=cpm, sigma=[s for s, _ in sa], area=[a for _, a in sa], load=load,
                lbE=max([cpE_sum] + list(load.values())), lbS=max([cpm_sum] + list(load.values())),
                cpE_sum=cpE_sum, cpm_sum=cpm_sum)


# ------------------------------------------------------------------------------------ certified token counts
def _boundaries(s: str) -> int:
    """Lower bound on the number of tokens of s under a byte-level BPE whose merges never cross the Qwen2/3
    pre-tokenizer pieces: no vocabulary token contains a letter immediately followed by a non-letter (letter runs
    end every piece that contains them), so each such position is a token boundary in ANY tokenization. Only
    ASCII pairs are counted (JSON may escape non-ASCII characters)."""
    n = 1
    for x, y in zip(s, s[1:]):
        if x.isascii() and x.isalpha() and y.isascii() and not y.isalpha():
            n += 1
    return n


def answer_tokens_lb(answer: str | None) -> int:
    """Decode tokens of the final call: its output contains the JSON '{"answer":"' + answer + '"}' (the parsed
    value; extra whitespace or text only adds boundaries). Without a parsed answer, 1."""
    if not answer:
        return 1
    return _boundaries('{"answer":"' + answer.replace("\\", "\\\\").replace('"', '\\"') + '"}')


# ---------------------------------------------------------------------------------------------- run logs
FNAME = re.compile(r"tasks_r[\d.]+_(?P<pol>.+)_(?P<cfg>[A-Za-z0-9]+)\.csv$")


def read_seed(d: Path):
    runs = {}
    for f in sorted(d.glob("tasks_*.csv")):
        m = FNAME.search(f.name)
        if not m:
            continue
        pol = m["pol"]
        rule = pol[5:] if pol.startswith("rule-") else pol
        rule = rule.split("_pre-")[0]
        runs[m["cfg"]] = (rule, list(csv.DictReader(f.open())))
    return runs


def system_chars(shape: str, adaptive: bool) -> int:
    from deadline_agent.multiagent import REACT_AUTO_SYSTEM, REACT_SYSTEM
    from deadline_agent.prompts import FINAL_SYSTEM
    return len(FINAL_SYSTEM if shape == "fanout" else REACT_AUTO_SYSTEM if adaptive else REACT_SYSTEM)


def build_tasks(runs, borrow: dict | None, adaptive: bool):
    """One LTask per task id, from the minimum over configs of every logged count (valid for every config)."""
    cfgs = list(runs)
    by = {c: {r["task_id"]: r for r in rows} for c, (_, rows) in runs.items()}
    ids = [t for t in by[cfgs[0]] if all(t in by[c] for c in cfgs)]
    bases = defaultdict(int)
    for t in ids:
        bases[t.split("#")[0]] += 1
    tasks, meta = [], []
    for t in ids:
        rows = [by[c][t] for c in cfgs]
        shape = rows[0]["shape"]
        arr = [float(r["arrival"]) for r in rows]
        assert max(arr) - min(arr) < 1e-6, f"arrival differs across configs for {t}"
        if "n_tools" in rows[0]:
            n = min(int(r["n_tools"]) for r in rows)
        elif borrow is not None and t in borrow:
            n = borrow[t]
        else:
            n = 1 if shape == "fanout" else None  # ReAct: from model_calls below
        k = min(int(r["model_calls"]) - int(r.get("n_preloads") or 0) for r in rows)  # LLM calls on the chain
        if n is None:
            n = k - 1  # fixed-width ReAct: width steps + final
        P = min(int(r["final_prompt_tokens"]) for r in rows)
        Xf = min(answer_tokens_lb(r["answer"] if r["status"] == "ontime" else None) for r in rows)
        shared = 0 if bases[t.split("#")[0]] == 1 else None  # None: question drawn twice in this run
        P_own = 0 if shared is None else max(0, P - TEMPLATE_CHARS - system_chars(shape, adaptive))
        if shape == "fanout":
            nodes = [LNode(X=1), LNode(X=Xf, q=P_own, lminus=P_own, lag_n=n)]
        else:  # ReAct chain: k - 1 steps (n of them followed by a search), then the final
            steps = [LNode(X=1, lag_n=0)] + [LNode(X=1, lag_n=1) for _ in range(k - 2)]
            nodes = steps + [LNode(X=Xf, q=P_own, lminus=P_own, lag_n=1)]
            assert sum(nd.lag_n for nd in nodes) <= n + 1
            # exactly n lags on the chain: the DONE step (adaptive, n < cap) follows a search too, the final follows
            # the last search only if no DONE step came after it
            lags = [nd for nd in nodes if nd.lag_n]
            for nd in lags[n:]:
                nd.lag_n = 0
        tasks.append(LTask(float(rows[0]["arrival"]), nodes))
        meta.append(dict(task_id=t, shape=shape, n=n, k=k))
    lat = {c: [float(by[c][m["task_id"]]["latency"]) for m in meta] for c in cfgs}
    return tasks, meta, lat


def task_class(m, adaptive):
    n = m["n"]
    if not adaptive:
        return f"{m['shape']}-{n}"
    b = "1" if n <= 1 else "2" if n == 2 else "3-4" if n <= 4 else "5-8"
    return f"{m['shape']} n={b}"


# --------------------------------------------------------------------------------------- Theorem D constant
def thmD_unrestricted_constant(cfg: dict, cal: Cal, M_tokens: int):
    """Theorem D (engine, unrestricted benchmark): min(1 + beta_cp0, 2 + beta) + 2 max(1 + beta, theta), on the node
    token counts the client's index uses (codesign.client.task_nodes / adaptive_nodes with ShapeEst; max output
    lengths reserved, as Section 4 allows); the fan-out final is a node with pieces (q0 = 0)."""
    from codesign.client import ShapeEst, adaptive_nodes, task_nodes
    e = ShapeEst(result_tokens=cfg.get("result_cap", 1000))
    widths = cfg["width"] if isinstance(cfg["width"], dict) else {s: [cfg["width"]] for s in cfg["shapes"]}
    nodes = []  # (rho, q, X, q0)
    for s in cfg["shapes"]:
        for w in widths[s]:
            for n in (range(1, w + 1) if cfg.get("adaptive") else [w]):
                ys = adaptive_nodes(s, n, w, e) if cfg.get("adaptive") else task_nodes(s, w, e)
                for i, (rho, q, X) in enumerate(ys):
                    pieces = s == "fanout" and i == len(ys) - 1
                    nodes.append((rho, q, X, 0 if pieces else q))
    return thmD_constant_nodes(nodes, cal, M_tokens)


def thmD_constant_nodes(nodes, cal, M_tokens: int):
    """The same from a list of node types (rho, q, X, q0); M_tokens = the policy's memory M'."""
    L = max(rho + q + X for rho, q, X, _ in nodes)
    M = M_tokens - L
    if M <= 0:
        return dict(L_max=L, M=M, constant=float("inf"))
    al, a, c = cal.alpha, cal.a, cal.c
    bcp0 = max(al * (q + rho - q0) / (al * q0 + a * X) for rho, q, X, q0 in nodes)
    beta = max((al * rho + al * (rho + q + X + L)) / (al * q + c * X) for rho, q, X, _ in nodes)
    theta = max((rho + q + X) / (rho + q) for rho, q, X, _ in nodes)
    return dict(L_max=L, M=M, beta_cp0=bcp0, beta=beta, theta=theta,
                constant=min(1 + bcp0, 2 + beta) + 2 * max(1 + beta, theta))


# ------------------------------------------------------------------------------------------------ report
def fmt(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def analyze(root: Path, kv: str, kv_tokens: int | None, borrow_dir: Path | None, order: list | None):
    base = root / kv if kv else root
    seeds = sorted((p for p in base.glob("s*") if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    if not seeds:
        raise SystemExit(f"no seed dirs under {base}")
    cfg0 = json.loads((seeds[0] / "config.json").read_text())
    cal = load_cal(ROOT / cfg0.get("profile", "results/calibration/batch_profile.json"))
    lag = MixUniform.of(*cfg0.get("delay", [0.5, 4.0, 0.3, 4.0, 12.0]))
    if kv_tokens is None:
        m = re.match(r"kv(\d+)$", base.name)
        if not m:
            raise SystemExit("pass --kv-tokens (cannot infer KV capacity from the directory name)")
        kv_tokens = int(m[1]) * 16  # --num-gpu-blocks-override x block size 16
    adaptive = bool(cfg0.get("adaptive"))
    per = defaultdict(lambda: defaultdict(list))  # cfg -> key -> per-seed values
    cls = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))  # cfg -> class -> [sum lat, sum cpE, n]
    rules, binds, seeds_used = {}, defaultdict(int), []
    for sd in seeds:
        runs = read_seed(sd)
        if not runs:
            continue
        borrow = None
        if borrow_dir is not None and (borrow_dir / sd.name).is_dir():
            b = read_seed(borrow_dir / sd.name)
            borrow = {}
            for _, (_, rows) in b.items():
                for r in rows:
                    if "n_tools" in r:
                        borrow[r["task_id"]] = min(borrow.get(r["task_id"], 10**9), int(r["n_tools"]))
        tasks, meta, lat = build_tasks(runs, borrow, adaptive)
        lb = lower_bounds(tasks, cal, lag, kv_tokens)
        seeds_used.append(sd.name)
        which = max([("cp", lb["cpE_sum"])] + list(lb["load"].items()), key=lambda kv_: kv_[1])[0]
        binds[which] += 1
        rel = [T.r for T in tasks]
        for c, (rule, _) in runs.items():
            rules[c] = rule
            L = lat[c]
            sumC = sum(r + x for r, x in zip(rel, L))
            p = per[c]
            p["n"].append(len(L))
            p["lat"].append(sum(L) / len(L))
            p["cpE"].append(sum(lb["cpE"]) / len(L))
            p["flowE"].append(sum(L) / sum(lb["cpE"]))
            p["flowS"].append(sum(L) / sum(lb["cpm"]))
            p["objE"].append(sumC / lb["lbE"])
            p["objS"].append(sumC / lb["lbS"])
            p["sumL"].append(sum(L))
            p["sumCP"].append(sum(lb["cpE"]))
            p["sumCPm"].append(sum(lb["cpm"]))
            p["sumC"].append(sumC)
            p["lbE"].append(lb["lbE"])
            p["lbS"].append(lb["lbS"])
            p["below"].append(sum(x < e for x, e in zip(L, lb["cpE"])))
            for m_, x, e in zip(meta, L, lb["cpE"]):
                k = task_class(m_, adaptive)
                cls[c][k][0] += x
                cls[c][k][1] += e
                cls[c][k][2] += 1
        best = [min(lat[c][i] for c in runs) for i in range(len(meta))]
        per["_load"]["best_sum"].append(sum(best))
        per["_load"]["best_below"].append(sum(x < e for x, e in zip(best, lb["cpE"])))
        per["_load"]["n"].append(len(meta))
        for k_, v in lb["load"].items():
            per["_load"][k_].append(v)
        per["_load"]["cpE_sum"].append(lb["cpE_sum"])
        per["_load"]["cpm_sum"].append(lb["cpm_sum"])
        per["_load"]["sum_r"].append(sum(rel))
    cfgs = [c for c in (order or []) if c in rules] + sorted(c for c in rules if c not in (order or []))
    Y = thmD_unrestricted_constant(cfg0, cal, kv_tokens)
    return dict(per=per, cls=cls, rules=rules, cfgs=cfgs, seeds=seeds_used, cal=cal, lag=lag, kv_tokens=kv_tokens,
                Y=Y, binds=dict(binds), adaptive=adaptive, cfg0=cfg0, base=base)


def render(res, title: str) -> str:
    per, cls, cfgs, lag, cal = res["per"], res["cls"], res["cfgs"], res["lag"], res["cal"]
    Y = res["Y"]
    out = [f"# ALG / LB on OPT: {title}", ""]
    out.append(f"Data: `{res['base']}` seeds {', '.join(res['seeds'])}; KV capacity M = {res['kv_tokens']} tokens; "
               f"a = {cal.a:.6f}, c = {cal.c:.6f}, alpha = {cal.alpha:.3g} s/token; tool lag law: U[{float(lag.lo)}, "
               f"{float(lag.hi)}] w.p. {float(1 - lag.p)}, U[{float(lag.slo)}, {float(lag.shi)}] w.p. {float(lag.p)} "
               f"(E = {float(lag.e_max(1)):.3f} s, min {float(lag.min_support())} s). "
               f"Generated by `scripts/opt_ratio.py`; see `results/opt_ratio/README.md` for the bound.")
    out.append("")
    out.append("- **flow E** = sum of latencies / sum of E[CP0] (per-task critical path, expected lags): the latency "
               "objective; valid against E[OPT] over the lag law.")
    out.append("- **flow min** = the same with every lag at its 0.5 s support minimum: valid for every lag "
               "realization (so for this run's), but very weak.")
    out.append("- **obj E / obj min** = sum of absolute completion times C_J (from the run start) / LB, LB = "
               "max(sum(r + CP0), SRPT(sigma), SRPT(A/M), S(sigma + A/M)/2): Theorem D's objective.")
    out.append("- Ratios pooled over seeds (sum / sum); brackets: min-max of the per-seed ratios.")
    out.append("")
    out.append("- **lat < E[CP0]**: share of tasks that finished faster than their expected critical path (possible: "
               "their realized lags were below the mean; a large share would mean the E-bound overstates the "
               "realized one).")
    out.append("")
    out.append("| config | rule | seeds | n | mean latency (s) | mean E[CP0] (s) | flow E | flow min | obj E | obj min | lat < E[CP0] |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cfgs:
        p = per[c]
        pool = lambda a_, b_: sum(p[a_]) / sum(p[b_])  # noqa: E731
        rng = lambda k: f"[{min(p[k]):.2f}, {max(p[k]):.2f}]"  # noqa: E731
        out.append(f"| {c} | {RULE_NAMES.get(res['rules'][c], res['rules'][c])} | {len(p['n'])} | {sum(p['n'])} | "
                   f"{sum(p['sumL']) / sum(p['n']):.1f} | {sum(p['sumCP']) / sum(p['n']):.1f} | "
                   f"**{pool('sumL', 'sumCP'):.2f}** {rng('flowE')} | {pool('sumL', 'sumCPm'):.1f} | "
                   f"{pool('sumC', 'lbE'):.2f} {rng('objE')} | {pool('sumC', 'lbS'):.2f} | "
                   f"{100 * sum(p['below']) / sum(p['n']):.0f}% |")
    out.append("")
    L0 = per["_load"]
    out.append(f"Per-task best over all configs (not one schedule; a floor for any single config): sum of min "
               f"latencies / sum E[CP0] = **{sum(L0['best_sum']) / sum(sum(per[c]['sumCP']) for c in cfgs[:1]):.2f}**; "
               f"{100 * sum(L0['best_below']) / sum(L0['n']):.0f}% of tasks have a best latency below E[CP0].")
    out.append("")
    out.append("Per-seed flow E (sum latency / sum E[CP0]):")
    out.append("")
    out.append("| config | " + " | ".join(res["seeds"]) + " |")
    out.append("|---|" + "---|" * len(res["seeds"]))
    for c in cfgs:
        out.append(f"| {c} | " + " | ".join(f"{x:.2f}" for x in per[c]["flowE"]) + " |")
    out.append("")
    L = per["_load"]
    out.append("Lower bounds on sum C per seed (s): which one binds.")
    out.append("")
    out.append("| seed | sum r | sum(r + E CP0) | sum(r + min CP0) | SRPT(sigma) | SRPT(A/M) | S(sigma + A/M)/2 | Smith(sigma) |")
    out.append("|---|---|---|---|---|---|---|---|")
    for i, s in enumerate(res["seeds"]):
        out.append(f"| {s} | {L['sum_r'][i]:.0f} | {L['cpE_sum'][i]:.0f} | {L['cpm_sum'][i]:.0f} | "
                   f"{L['srpt_sigma'][i]:.0f} | {L['srpt_area'][i]:.0f} | {L['open_shop'][i]:.0f} | "
                   f"{L['smith_sigma'][i]:.0f} |")
    out.append("")
    out.append(f"Binding bound (expected variant), seeds: {res['binds']}.")
    out.append("")
    classes = sorted({k for c in cfgs for k in cls[c]}, key=lambda k: (k.split("-")[0].split(" ")[0], len(k), k))
    out.append("Per task class: flow E = sum latency / sum E[CP0] (class mean E[CP0] in s).")
    out.append("")
    out.append("| class | n/seed-pool | mean E[CP0] | " + " | ".join(cfgs) + " |")
    out.append("|---|---|---|" + "---|" * len(cfgs))
    for k in classes:
        ref = cls[cfgs[0]][k]
        out.append(f"| {k} | {ref[2]} | {ref[1] / ref[2]:.1f} | " +
                   " | ".join(f"{cls[c][k][0] / cls[c][k][1]:.2f}" if cls[c][k][2] else "-" for c in cfgs) + " |")
    out.append("")
    if Y.get("M", 0) > 0:
        out.append(f"Proven constant (Theorem D, engine, unrestricted benchmark, on the client's token estimates with "
                   f"max output lengths; M' = {res['kv_tokens']}, L_max = {Y['L_max']}, M = M' - L_max = {Y['M']}): "
                   f"beta_cp0 = {Y['beta_cp0']:.3f}, beta = {Y['beta']:.2f}, theta = {Y['theta']:.2f} -> "
                   f"**{Y['constant']:.1f}** (for a policy at speed 3 with memory M', against OPT at speed 1 with "
                   f"memory M).")
    else:
        out.append(f"Proven constant: vacuous here (L_max = {Y['L_max']} >= M' = {res['kv_tokens']}).")
    out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path, help="e.g. results/sweep_a")
    ap.add_argument("--kv", default="", help="subdirectory, e.g. kv1000")
    ap.add_argument("--kv-tokens", type=int, default=None, help="KV capacity in tokens (default: kvN -> 16 N)")
    ap.add_argument("--ntools-from", type=Path, default=None,
                    help="seed dirs of a run of the same workload with an n_tools column (min over its configs)")
    ap.add_argument("--order", nargs="*", default=["C0a", "C0b", "C9", "C8", "A8", "A4", "A2", "A1", "C1", "C1s",
                                                    "C2s", "C2ps", "C2", "Pz", "Pg", "Po"])
    ap.add_argument("--out", type=Path, default=None, help="markdown output (default: print only)")
    ap.add_argument("--json", type=Path, default=None, help="also write the per-config numbers as JSON")
    a = ap.parse_args()
    res = analyze(a.root, a.kv, a.kv_tokens, a.ntools_from, a.order)
    md = render(res, f"{a.root.name}/{a.kv}" if a.kv else a.root.name)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        js = {c: {k: v for k, v in res["per"][c].items()} for c in res["cfgs"]}
        js["_constant"] = res["Y"]
        js["_load"] = dict(res["per"]["_load"])
        a.json.write_text(json.dumps(js, indent=1, default=float))


if __name__ == "__main__":
    main()
