"""Client side of the co-design (docs/vllm_codesign_spec.md Section 1, docs/experiment_plan.md Section 3).

CodesignLayer plugs into deadline_agent.multiagent.run_agent_task as its serving layer. Per model request it
sets the vLLM priority (lower runs first) and the `vllm_xargs` the CodesignScheduler reads
(cd_task, cd_preload, cd_ttl). Priority rules:

  fcfs       0 for every request (ties by request arrival: stock behaviour)
  zprime     ours: fixed task index Z'_J / w_J, computed once at release from token-count estimates (Thm D)
  task_fcfs  Continuum-like: task (program) arrival time
  plas       Autellix-like: attained service of the task so far (program-level least attained service)
  area       LAMPS-like: this request's memory-time area (prompt + max_tokens) x max_tokens x step time
  zprime_age ours with aging: r_J + kappa * Z'_J / w_J (task arrival plus kappa times the index). Fixed per task.
             A task can be overtaken only by tasks that arrive less than kappa * Z'_J / w_J after it, so no task
             waits forever; kappa = 0 is task FCFS, kappa -> infinity is zprime.
  zprime_nokick  ablation: Z' without the kick (preemption) charge alpha(l+ + L_max); keeps prefill, decode, area
  gpu_work   ablation: smallest estimated task first, by GPU work only (prefill + decode terms of Z', no memory)
  zprime_nomem  ablation: Z' without the memory-time term aXl+/M (keeps prefill, decode, kick)
  mem_kick   heuristic: only the memory-time and kick terms of Z' (scripts/term_analysis.py: same order as Z' on E1
             and E6, i.e. the prefill and decode terms never reorder tasks there)
  out_x_ctx  heuristic, no calibration: sum over calls of output tokens x context tokens (X l+), in 1e6 tokens^2;
             orders tasks like the memory-time term alone
  ctx_tokens heuristic, no calibration: total prompt + recomputed context tokens sum (q + rho), in 1e3 tokens
  zpred      predictor (experiment_plan 8.3 P2): expected REMAINING Z' given the task's progress, from the learned
             distribution of its length N (searches) per agent type. Updated at every model call.
  gittins    predictor: Gittins index over the same distribution: min over quanta "the next j model calls" of
             E[Z' spent in the quantum] / P(the task finishes within it). Updated at every model call.
             For a task that is not adaptive, N = width is known and both rules reduce to remaining Z'.
  zpred_age  predictor with aging: r_J + kappa * (zpred index). Updated at every model call, like zpred. A task
             K arriving after J is served before J's next call only if r_K - r_J < kappa * (zpred_J - zpred_K)
             <= kappa * zpred_J at that moment; kappa = 0 is task FCFS, kappa -> infinity is zpred.

Faithful baselines (final report; docs/experiment_plan.md Section 9):
  mlfq       Autellix (PLAS, Luo et al. 2025 Sec. 4.2.2): a call goes to the queue Q_i whose service range holds its
             program's attained service so far; strict priority across queues, FCFS (call arrival) within a queue.
             The paper gives no thresholds: we use K = mlfq_k queues with geometric ranges [0, b), [b, 2b), ...,
             [b 2^(K-2), inf), b = mlfq_base seconds. Service = model time of the program's finished calls, updated
             when a call finishes. Not implemented: time-slice demotion of running calls, anti-starvation, swap.
  lamps      LAMPS (Shahout et al. 2024 Sec. 4): rank = area under this call's memory-over-time curve, under the
             handling strategy chosen for the tool call that follows it. Strategy = argmin of INFERCEPT's waste:
             preserve T*L vs discard T_fwd(L)*(L + C_other) (swap is not available here). Area = decode area
             O*s*(C + O/2), plus L*T if preserved, or the recompute area T_fwd(L)*L if discarded. T = per-API-type
             mean duration (learned online from observed waits; prior tool_mean); O = per-(shape, phase) mean output
             length (learned online; prior max_tokens). Preserved calls are pinned (cd_ttl) until the task returns.
             The starvation counter (100 scheduler iterations) is engine-side (vllm_sched starve_iters).

Times are seconds; VLLMBackend converts priority to integer milliseconds.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from deadline_agent.clock import now
from deadline_agent.model_client import messages_tokens

RULES = ("fcfs", "zprime", "task_fcfs", "plas", "area", "zprime_age", "zprime_nokick", "gpu_work", "zpred",
         "gittins", "oracle", "zpred_age", "mlfq", "lamps", "zprime_nomem", "mem_kick", "out_x_ctx", "ctx_tokens")
STATIC_RULES = ("zprime", "zprime_nokick", "gpu_work", "zprime_nomem", "mem_kick", "out_x_ctx", "ctx_tokens")


@dataclass
class Calib:
    a: float = 0.027767  # s, step overhead
    c: float = 0.000543  # s per running sequence
    alpha: float = 1.14e-4  # s per prefill token


@dataclass
class ShapeEst:
    """Token-count estimates known at release (the theory's 'token counts known at release' assumption)."""
    plan_prompt: int = 160
    plan_out: int = 128
    result_tokens: int = 1000  # per tool result
    final_out: int = 64
    step_out: int = 48  # react step
    base_prompt: int = 120  # system + question
    report_out: int = 768  # "report" tasks: output of the final call (exact: the client sets min_tokens = max_tokens)
    report_system: int = 60  # extra system-prompt tokens of the report final call


def task_nodes(shape: str, width: int, e: ShapeEst) -> list[tuple[int, int, int]]:
    """LLM nodes of a task as (rho, q, X): parent context recomputed under evict-always, new prompt, max output."""
    if shape == "fanout":
        return [(0, e.plan_prompt, e.plan_out), (0, e.base_prompt + width * e.result_tokens, e.final_out)]
    if shape == "report":  # a fan-out whose final call writes a long report of known length
        return [(0, e.plan_prompt, e.plan_out), (0, e.base_prompt + e.report_system + width * e.result_tokens,
                                                 e.report_out)]
    if shape == "react":
        out, ctx = [], 0
        for t in range(width):
            q = e.base_prompt if t == 0 else e.step_out + e.result_tokens
            out.append((ctx, q, e.step_out))
            ctx += q + (e.step_out if t else e.step_out)
        out.append((ctx, e.step_out + e.result_tokens + 40, e.final_out))
        return out
    raise ValueError(shape)


def adaptive_nodes(shape: str, n: int, cap: int, e: ShapeEst) -> list[tuple[int, int, int]]:
    """LLM nodes of a self-terminating task that makes n searches (cap = width). Fan-out: as task_nodes. ReAct: n
    search steps, then (if n < cap) one more step that writes DONE after reading the last result, then the final."""
    if shape != "react" or n >= cap:
        return task_nodes(shape, n, e)
    out, ctx = task_nodes("react", n, e)[:-1], 0
    for rho, q, X in out:
        ctx = rho + q + X
    out.append((ctx, e.step_out + e.result_tokens, e.step_out))  # the DONE step
    ctx += e.step_out + e.result_tokens + e.step_out
    out.append((ctx, 40, e.final_out))
    return out


SEARCH_MARK = '] search("'  # prompts.raw_block: one per tool result in a prompt
# Count only blocks that start a line: a model that writes its query in the log's own "[c1] search(...)" format
# would otherwise count twice (seen on GPU, P3 seed 2: progress past the cap made the Gittins index infinite).
SEARCH_RE = re.compile(r'^\[[^\]\n]*\] search\("', re.M)


def searches_done(msgs) -> int:
    return sum(len(SEARCH_RE.findall(m["content"])) for m in msgs)


def zterms(nodes, cal: Calib, M_tokens: int, L_max: int) -> dict[str, float]:
    """The four terms of Z' summed over a task's nodes (prefill, decode, kick, memory), plus plain token counts."""
    M = max(1, M_tokens - L_max)
    t = dict(prefill=0.0, decode=0.0, kick=0.0, memory=0.0, out_x_ctx=0.0, ctx_tokens=0.0)
    for rho, q, X in nodes:
        lp = rho + q + X
        t["prefill"] += cal.alpha * (q + rho)
        t["decode"] += cal.c * X
        t["kick"] += cal.alpha * (lp + L_max)
        t["memory"] += cal.a * X * lp / M
        t["out_x_ctx"] += X * lp / 1e6
        t["ctx_tokens"] += (q + rho) / 1e3
    return t


def zprime(nodes, cal: Calib, M_tokens: int | None, L_max: int, kick: bool = True) -> float:
    """Z'_J = sum_y alpha(q+rho) + kappa_y + cX + aX l+/M, kappa_y = alpha(l+ + L_max) (Thm D, Section 4.2).
    M_tokens=None drops both memory terms (GPU work only); kick=False drops only kappa_y (ablations)."""
    z = 0.0
    for rho, q, X in nodes:
        lp = rho + q + X
        z += cal.alpha * (q + rho) + cal.c * X
        if M_tokens:
            M = max(1, M_tokens - L_max)
            z += cal.a * X * lp / M
            if kick:
                z += cal.alpha * (lp + L_max)
    return z


@dataclass
class CodesignLayer:
    rule: str = "fcfs"
    cal: Calib = field(default_factory=Calib)
    est: ShapeEst = field(default_factory=ShapeEst)
    M_tokens: int | None = None  # server KV capacity M' (tokens)
    L_max: int = 0
    ttl: float = 0.0  # cd_ttl for requests followed by a tool wait (0 = none)
    tag_preloads: bool = True
    kappa: float = 0.0  # zprime_age / zpred_age: seconds of priority per second of index
    service: dict = field(default_factory=dict)  # task -> attained service (s), for plas
    index: dict = field(default_factory=dict)  # task -> Z'/w, for zprime
    # zpred / gittins: per agent type, counts of the realized length N (searches). prior: pseudo-counts
    # {shape: {n: count}}; empty = uniform over 1..width. learn: update the counts online from final calls.
    prior: dict = field(default_factory=dict)
    learn: bool = True
    seen: dict = field(default_factory=dict)  # shape -> {n: count}, learned online
    # mlfq (Autellix): number of queues and the first queue's service range (s)
    mlfq_k: int = 6
    mlfq_base: float = 2.0
    # lamps: prior mean tool duration (s); online means of API durations and output lengths; pin time if preserved
    tool_mean: float = 4.0
    api_obs: dict = field(default_factory=dict)  # api type -> [sum, n]
    out_obs: dict = field(default_factory=dict)  # (shape, phase) -> [sum, n]
    last_call: dict = field(default_factory=dict)  # task -> (shape, phase) of its call in flight
    last_done: dict = field(default_factory=dict)  # task -> (finish time, api type) when a tool wait follows
    lamps_pin_s: float = 60.0
    lamps_counts: dict = field(default_factory=dict)  # strategy -> count (diagnostics)

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}; one of {RULES}")

    # ServingLayer interface used by run_agent_task
    def priority(self, at, stage: str) -> float:
        return 0.0

    def keep(self, at, stage: str) -> bool:
        return True

    def task_index(self, at) -> float:
        """Z'_J / w_J for zprime and zprime_age; the ablated or heuristic index for the other STATIC_RULES."""
        if at.task_id not in self.index:
            nodes = task_nodes(at.shape, at.width, self.est)
            if self.rule in ("zprime_nomem", "mem_kick", "out_x_ctx", "ctx_tokens"):
                t = zterms(nodes, self.cal, self.M_tokens or 10**9, self.L_max)
                z = {"zprime_nomem": t["prefill"] + t["decode"] + t["kick"], "mem_kick": t["memory"] + t["kick"],
                     "out_x_ctx": t["out_x_ctx"], "ctx_tokens": t["ctx_tokens"]}[self.rule]
            else:
                M = None if self.rule == "gpu_work" else self.M_tokens
                z = zprime(nodes, self.cal, M, self.L_max, kick=self.rule != "zprime_nokick")
            self.index[at.task_id] = z / max(at.value, 1e-9)
        return self.index[at.task_id]

    def request_extra(self, at, stage: str, phase: str, msgs, max_tokens: int, backend) -> dict:
        xa: dict = {"cd_task": at.task_id}
        if phase == "preload":
            prio = 1e9  # lowest; preloads are also gated in the engine when cd_preload is set
            if self.tag_preloads:
                xa["cd_preload"] = 1
        elif self.rule == "fcfs":
            prio = 0.0
        elif self.rule in STATIC_RULES:
            prio = self.task_index(at)
        elif self.rule in ("zpred", "gittins", "oracle", "zpred_age"):
            done = min(searches_done(msgs), at.width)  # searches made so far
            if phase == "final" and self.learn and getattr(at, "adaptive", False):
                c = self.seen.setdefault(at.shape, {})
                c[done] = c.get(done, 0) + 1  # the final call reveals N
            prio = self.predicted_index(at, phase, done)
            if self.rule == "zpred_age":
                prio = at.arrival + self.kappa * prio
        elif self.rule == "task_fcfs":
            prio = at.arrival
        elif self.rule == "zprime_age":
            prio = at.arrival + self.kappa * self.task_index(at)
        elif self.rule == "plas":
            prio = self.service.get(at.task_id, 0.0)
        elif self.rule == "mlfq":
            prio = float(self.mlfq_queue(self.service.get(at.task_id, 0.0)))  # ties: call arrival (vLLM)
        elif self.rule == "lamps":
            prio, ttl = self.lamps_rank(at, phase, msgs, max_tokens, backend)
            if ttl > 0:
                xa["cd_ttl"] = ttl
        else:  # area
            p = messages_tokens(backend, msgs)
            prio = (p + max_tokens) * max_tokens * (self.cal.a + self.cal.c) / 1000.0
        if self.ttl > 0 and phase in ("plan", "step"):  # a tool wait follows these calls
            xa["cd_ttl"] = self.ttl
        self.last_call[at.task_id] = (at.shape, phase)
        return {"priority": prio, "vllm_xargs": xa}

    # -- Autellix (mlfq) ----------------------------------------------------------------------------------------
    def mlfq_queue(self, service: float) -> int:
        i, hi = 0, self.mlfq_base
        while i < self.mlfq_k - 1 and service >= hi:
            i, hi = i + 1, hi * 2
        return i

    # -- LAMPS ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mean(obs: dict, key, prior: float) -> float:
        s, n = obs.get(key, (0.0, 0))
        return s / n if n else prior

    def lamps_rank(self, at, phase: str, msgs, max_tokens: int, backend) -> tuple[float, float]:
        """(priority, cd_ttl): LAMPS's memory-over-time area of this call; cd_ttl > 0 pins it (preserve)."""
        tid = at.task_id
        if tid in self.last_done:  # this call ends a tool wait: record the API duration for its type
            t0, api = self.last_done.pop(tid)
            o = self.api_obs.setdefault(api, [0.0, 0])
            o[0] += max(0.0, now() - t0)
            o[1] += 1
        C = messages_tokens(backend, msgs)
        O = min(max_tokens, self._mean(self.out_obs, (at.shape, phase), max_tokens))
        s = self.cal.a + self.cal.c  # one decode step
        area = O * s * (C + O / 2)
        ttl = 0.0
        if phase in ("plan", "step"):  # a tool call follows
            L = C + O
            T = self._mean(self.api_obs, f"{at.shape}:{phase}", self.tool_mean)
            t_fwd = self.cal.alpha * L
            c_other = max(0, (self.M_tokens or L) - L)  # under memory pressure the rest of the cache is in use
            if T * L < t_fwd * (L + c_other):  # preserve wastes less than discard
                area += L * T
                ttl = self.lamps_pin_s
                strat = "preserve"
            else:
                area += t_fwd * L
                strat = "discard"
            self.lamps_counts[strat] = self.lamps_counts.get(strat, 0) + 1
        return area / 1000.0, ttl


    # -- predictor (zpred / gittins) ------------------------------------------------------------------------
    def length_dist(self, at) -> dict[int, float]:
        """P(N = n) for the task's agent type: prior pseudo-counts plus the lengths seen so far."""
        if not getattr(at, "adaptive", False):
            return {at.width: 1.0}
        if self.rule == "oracle" and getattr(at, "forced_n", None) is not None:
            return {at.forced_n: 1.0}  # told the true length (replay): the upper bound for the predictors
        base = self.prior.get(at.shape) or {n: 1.0 for n in range(1, at.width + 1)}
        c = {n: base.get(n, 0.0) + self.seen.get(at.shape, {}).get(n, 0) for n in range(1, at.width + 1)}
        tot = sum(c.values())
        return {n: v / tot for n, v in c.items() if v > 0}

    def node_costs(self, at, n: int) -> list[float]:
        """Z' contribution of each LLM node, in execution order, for a task of this type with n searches."""
        nodes = adaptive_nodes(at.shape, n, at.width, self.est)
        return [zprime([y], self.cal, self.M_tokens, self.L_max) for y in nodes]

    def remaining_costs(self, at, phase: str, done: int) -> dict[int, tuple[float, list[float]]]:
        """{n: (P(N = n | progress), Z' of the remaining nodes from the one about to run)}."""
        if phase == "final":
            n = done if getattr(at, "adaptive", False) else at.width
            return {n: (1.0, self.node_costs(at, n)[-1:])}
        if at.shape in ("fanout", "report") and phase != "plan":  # after the plan N is known
            n = done if getattr(at, "adaptive", False) else at.width
            return {n: (1.0, self.node_costs(at, n)[1:])}
        start = done if at.shape == "react" else 0  # ReAct: the step after `done` searches is node `done`
        cond = {n: p for n, p in self.length_dist(at).items() if n >= max(done, 1)}
        tot = sum(cond.values())
        if tot <= 0:  # the task outran every length in the distribution: treat it as at the cap
            cond, tot = {at.width: 1.0}, 1.0
        return {n: (p / tot, self.node_costs(at, n)[start:]) for n, p in cond.items()}

    def predicted_index(self, at, phase: str, done: int) -> float:
        rem = self.remaining_costs(at, phase, done)
        w = max(at.value, 1e-9)
        if self.rule in ("zpred", "oracle", "zpred_age"):
            return sum(p * sum(c) for p, c in rem.values()) / w
        best = math.inf  # Gittins: the quantum is the next j model calls
        for j in range(1, max(len(c) for _, c in rem.values()) + 1):
            cost = sum(p * sum(c[:j]) for p, c in rem.values())
            p_fin = sum(p for p, c in rem.values() if len(c) <= j)
            if p_fin > 0:
                best = min(best, cost / p_fin)
        if not math.isfinite(best):  # defensive: never send an infinite priority
            best = sum(p * sum(c) for p, c in rem.values())
        return best / w

    def on_done(self, at, g) -> None:
        s = self.cal.alpha * g.prompt_tokens + (self.cal.a + self.cal.c) * g.completion_tokens
        self.service[at.task_id] = self.service.get(at.task_id, 0.0) + s
        if self.rule == "lamps":
            shape, phase = self.last_call.get(at.task_id, (at.shape, ""))
            o = self.out_obs.setdefault((shape, phase), [0.0, 0])
            o[0] += g.completion_tokens
            o[1] += 1
            if phase in ("plan", "step"):
                self.last_done[at.task_id] = (now(), f"{shape}:{phase}")


def delay_quantile(delay, p: float, dt: float = 0.01) -> float:
    pmf = delay.pmf(dt)
    acc = 0.0
    for i, w in enumerate(pmf):
        acc += w
        if acc >= p:
            return i * dt
    return len(pmf) * dt
