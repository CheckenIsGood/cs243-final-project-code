"""CPU experiment (docs/experiment_plan.md Section 8.3): when does the Gittins index beat expected remaining Z'?

Self-terminating agents on the simulated engine (deadline_agent.engine_sim: continuous batching, priority admission,
KV capacity in tokens, no prefix caching). The number of searches of every task is imposed (forced_n, the length
replay of P3 v2), drawn from a length MIX, so every rule sees the same arrivals and the same work within a seed. The
predictor rules (zpred, gittins) are not told the length: they learn its distribution online, as on the GPU.

Rules: fcfs (stock vLLM), zprime (Z' at the cap of 8), plas (Autellix-like: least attained service), zpred,
gittins, oracle (told the length). Mixes give the ReAct length law; fan-out uses the law measured in P3.
Usage: python scripts/sim_gittins.py [--seeds 10] [--rate 2.0] [--mixes measured bimodal] [--out results/sim_gittins]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analyze_sweep import boot_ci_seeds  # noqa: E402
from codesign.client import Calib, CodesignLayer, ShapeEst, task_nodes  # noqa: E402
from deadline_agent.clock import run_virtual  # noqa: E402
from deadline_agent.datasets import load_tasks  # noqa: E402
from deadline_agent.engine_sim import SimBackend, SimEngine  # noqa: E402
from deadline_agent.multiagent import make_workload, serve  # noqa: E402
from deadline_agent.tools import DelayModel  # noqa: E402

# measured in P3 (all configs pooled, seeds 2-4): searches per task
FANOUT = {1: 94, 2: 51, 3: 263, 4: 697, 5: 427, 8: 118}
MIXES = {
    "measured": {1: 520, 2: 814, 3: 175, 4: 70, 5: 8, 6: 18, 7: 15, 8: 48},  # P3: 97% within 4 searches
    "bimodal": {1: 80, 8: 20},  # most stop at once, some run to the cap: where Gittins and the mean disagree most
    "spread": {1: 30, 2: 20, 4: 20, 8: 30},
}
RULES = ["fcfs", "zprime", "plas", "zpred", "gittins", "oracle"]
CAL = Calib(0.0278, 0.000543, 1.14e-4)  # A40, Qwen3-8B (midterm profile)
M_TOKENS, RESULT_CAP, CAP = 16_000, 1000, 8


def draw(law: dict[int, float], rng: random.Random) -> int:
    ks, ws = zip(*sorted(law.items()))
    return rng.choices(ks, ws)[0]


def workload(tasks, rate, duration, seed, mix):
    wl = make_workload(tasks, rate, duration, seed, shapes=("fanout", "react"),
                       width={"fanout": [CAP], "react": [CAP]}, slack=(1000, 1000), adaptive=True)
    rng = random.Random(f"len-{seed}")
    return [replace(x, forced_n=draw(MIXES[mix] if x.shape == "react" else FANOUT, rng)) for x in wl]


def one(tasks, rule, seed, mix, rate, duration):
    wl = workload(tasks, rate, duration, seed, mix)
    e = ShapeEst(result_tokens=RESULT_CAP)
    L_max = max(rho + q + X for s in ("fanout", "react") for rho, q, X in task_nodes(s, CAP, e))
    layer = CodesignLayer(rule, CAL, e, M_TOKENS, L_max)

    async def go():
        eng = SimEngine(a=CAL.a, c=CAL.c, prefill_s_per_tok=CAL.alpha, policy="priority", kv_capacity=M_TOKENS)
        be = SimBackend(eng, out_tokens={"step": 32, "plan": 80, "final": 16})
        try:
            return await serve(wl, be, layer, DelayModel(0.5, 4.0, 0.3, 4.0, 12.0), seed=1, inline_tools=True,
                               top_k=10, result_cap=RESULT_CAP)
        finally:
            await eng.aclose()

    res = run_virtual(go())
    bad = [r for r in res if r.status != "ontime"]
    if bad:
        raise RuntimeError(f"{rule} seed {seed} {mix}: {len(bad)} tasks not ontime, e.g. {bad[0].status}")
    return {r.task_id: (r.end - r.arrival, r.shape, r.n_tools) for r in res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=90)
    ap.add_argument("--mixes", nargs="+", default=["measured", "bimodal", "spread"], choices=sorted(MIXES))
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--out", default="results/sim_gittins")
    a = ap.parse_args()
    pairs = load_tasks("heldout", 400, manifest_path="data/manifests/multitenant.json", n_heldout=400,
                       distractor_passages=90)
    tasks = [t for t, _ in pairs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mix in a.mixes:
        lat = defaultdict(dict)  # rule -> {(seed, task): latency}
        cls = {}
        for seed in range(a.seeds):
            for rule in a.rules:
                for t, (x, shape, n) in one(tasks, rule, seed, mix, a.rate, a.duration).items():
                    lat[rule][(seed, t)] = x
                    cls[(seed, t)] = f"{shape} {'1' if n == 1 else '2-4' if n <= 4 else '5+'}"
        print(f"\nmix {mix} (ReAct law {MIXES[mix]}), rate {a.rate}, {a.seeds} seeds; mean latency (s), "
              "saved vs fcfs and vs zpred with 95% seed-bootstrap CI (* excludes 0)")
        classes = sorted(set(cls.values()))
        print(f"{'rule':8s} {'mean':>6s} {'p50':>6s} {'p90':>6s}  {'saved vs fcfs':>22s}  {'saved vs zpred':>22s}  "
              + "  ".join(f"{c:>11s}" for c in classes))
        summary[mix] = {}
        for rule in a.rules:
            d = lat[rule]
            xs = sorted(d.values())
            row = dict(mean=st.mean(xs), p50=xs[len(xs) // 2], p90=xs[int(0.9 * (len(xs) - 1))])
            cells = []
            for base in ("fcfs", "zpred"):
                if rule == base or base not in lat:
                    cells.append("-")
                    continue
                by = defaultdict(list)
                for k, v in d.items():
                    by[k[0]].append(lat[base][k] - v)
                m = st.mean(x for v in by.values() for x in v)
                lo, hi = boot_ci_seeds(list(by.values()), n=2000)
                row[f"saved_vs_{base}"] = [m, lo, hi]
                cells.append(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}")
            per = {c: st.mean(v for k, v in d.items() if cls[k] == c) for c in classes}
            row["by_class"] = per
            summary[mix][rule] = row
            print(f"{rule:8s} {row['mean']:6.1f} {row['p50']:6.1f} {row['p90']:6.1f}  {cells[0]:>22s}  "
                  f"{cells[1]:>22s}  " + "  ".join(f"{per[c]:11.1f}" for c in classes))
    (out / f"summary_r{a.rate:g}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
