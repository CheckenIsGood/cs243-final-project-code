"""Which terms of Z' matter? Offline analysis for the final report (docs/final_plan.md, Part A). No GPU needed.

Z'_J = sum over the task's model calls y of four terms (src/codesign/client.py, zprime):
    prefill  alpha (q + rho)          decode  c X
    kick     alpha (l + L_max)        memory  a X l / M'      (l = rho + q + X, M' = M - L_max)

A1. Term shares: each term's share of Z' for every agent type of a workload.
A2. Candidate rules: every fixed per-task priority (single terms, Z' minus one term, plain token counts, arrival
    order, aging) is scored by its PREDICTED LOSS against Z'. Exchange argument (single machine, sum of completion
    times): for any order, sum_J C_J - sum_J C_J(shortest first) = sum over inverted pairs |p_i - p_j|. With Z' as
    the size p, a rule loses exactly the size gap of every pair it orders differently from Z'; a term that reorders
    no pair cannot change the schedule. We count only pairs that competed (lifetimes overlapped in the vLLM run of the
    same seed), and report the loss per task in Z'-seconds.
A3. Check: predicted loss against the measured seconds per task lost by the ablations we ran (E1 = results/sweep_a,
    E6 = results/longout).
A5. Threshold: predicted loss of "GPU work only" (no memory terms) as the report agents' output length and the KV
    size vary, i.e. when the memory term starts to reorder tasks.

Usage: python scripts/term_analysis.py    (writes results/term_analysis.json and prints the tables)
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from codesign.client import Calib, ShapeEst, task_nodes

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CAL = Calib()
KV_TOKENS = 16000  # 1000 blocks x 16 tokens: the 16k cache of E1/E6

WORKLOADS = {  # name -> (run root, shapes and widths, report_out)
    "E1": (RES / "sweep_a", {"fanout": [2, 4, 8], "react": [2, 4, 6]}, 768),
    "E6": (RES / "longout", {"fanout": [2, 4, 8], "react": [2, 4, 6], "report": [2, 4]}, 768),
}
# measured seconds per task that each rule LOSES against ours (C0b), same runs (report/figs/progress_fig_data.json)
MEASURED = {
    "E1": {"GPU work only (prefill+decode)": 1.0, "Z' - kick": -0.1, "arrival order (task FCFS)": 12.1,
           "aging r + 8 Z'": -1.0},
    "E6": {"GPU work only (prefill+decode)": 17.3, "Z' - kick": 3.7, "aging r + 8 Z'": 6.5},
}


def terms(shape: str, width: int, e: ShapeEst, L_max: int, M: int = KV_TOKENS) -> dict[str, float]:
    """The four Z' terms of one task, summed over its model calls, plus plain token counts."""
    Mp = max(1, M - L_max)
    t = defaultdict(float)
    for rho, q, X in task_nodes(shape, width, e):
        lp = rho + q + X
        t["prefill"] += CAL.alpha * (q + rho)
        t["decode"] += CAL.c * X
        t["kick"] += CAL.alpha * (lp + L_max)
        t["memory"] += CAL.a * X * lp / Mp
        t["calls"] += 1
        t["ctx_tokens"] += q + rho
        t["out_tokens"] += X
        t["out_x_ctx"] += X * lp
    t["zprime"] = t["prefill"] + t["decode"] + t["kick"] + t["memory"]
    return dict(t)


def l_max(widths: dict, e: ShapeEst) -> int:
    return max(rho + q + X for s, ws in widths.items() for w in ws for rho, q, X in task_nodes(s, w, e))


CANDIDATES = {  # name -> function(term dict, arrival) giving the priority (smaller first)
    "Z' (ours)": lambda t, r: t["zprime"],
    "Z' - kick": lambda t, r: t["zprime"] - t["kick"],
    "Z' - memory": lambda t, r: t["zprime"] - t["memory"],
    "Z' - prefill": lambda t, r: t["zprime"] - t["prefill"],
    "Z' - decode": lambda t, r: t["zprime"] - t["decode"],
    "GPU work only (prefill+decode)": lambda t, r: t["prefill"] + t["decode"],
    "memory + kick": lambda t, r: t["memory"] + t["kick"],
    "prefill only": lambda t, r: t["prefill"],
    "memory only": lambda t, r: t["memory"],
    "kick only": lambda t, r: t["kick"],
    "context tokens": lambda t, r: t["ctx_tokens"],
    "output tokens": lambda t, r: t["out_tokens"],
    "output x context": lambda t, r: t["out_x_ctx"],
    "number of model calls": lambda t, r: t["calls"],
    "arrival order (task FCFS)": lambda t, r: r,
    "aging r + 8 Z'": lambda t, r: r + 8 * t["zprime"],
}


def load_tasks(root: Path, widths: dict) -> dict[str, list[dict]]:
    """Per seed, the tasks of the vLLM (C0a) run: shape, width, arrival, end."""
    out = {}
    for f in sorted((root / "kv1000").glob("s*/tasks_*_C0a.csv")):
        rows = []
        for row in csv.DictReader(f.open()):
            if row["latency"] in ("", "None"):
                continue
            sh = row["shape"]
            w = int(row["n_tools"]) if sh in ("fanout", "report") else int(row["model_calls"]) - 1
            if w not in widths[sh]:
                continue
            rows.append(dict(shape=sh, width=w, arrival=float(row["arrival"]), end=float(row["end"])))
        out[f.parts[-2]] = rows
    return out


def predicted_loss(tasks: dict[str, list[dict]], tdict, rule) -> dict:
    """Sum over competing pairs that `rule` orders differently from Z' of the Z' gap (ties count half), per task."""
    loss, n, pairs, inv = 0.0, 0, 0, 0
    for seed, rows in tasks.items():
        n += len(rows)
        z = [tdict[(r["shape"], r["width"])]["zprime"] for r in rows]
        h = [rule(tdict[(r["shape"], r["width"])], r["arrival"]) for r in rows]
        for i, j in combinations(range(len(rows)), 2):
            a, b = rows[i], rows[j]
            if a["end"] < b["arrival"] or b["end"] < a["arrival"]:
                continue  # never waiting at the same time
            pairs += 1
            gap = abs(z[i] - z[j])
            if gap == 0:
                continue
            if h[i] == h[j]:
                loss += gap / 2
                inv += 0.5
            elif (h[i] < h[j]) != (z[i] < z[j]):
                loss += gap
                inv += 1
    return dict(loss_per_task=loss / n, inverted_frac=inv / max(1, pairs), pairs=pairs, tasks=n)


def threshold_sweep(base_widths: dict) -> list[dict]:
    """Predicted loss of GPU-work-only on an E6-like mix (fixed arrival-free all-pairs mix, equal counts per type) as
    the report output length and the KV size vary."""
    out = []
    for M in (12800, 16000, 32000, 64000):
        for rep in (64, 128, 256, 384, 512, 768, 1024, 1536):
            e = ShapeEst(report_out=rep)
            Lm = l_max(base_widths, e)
            if M - Lm < 1000:
                continue
            ts = [terms(s, w, e, Lm, M) for s, ws in base_widths.items() for w in ws]
            loss = inv = 0.0
            for a, b in combinations(ts, 2):
                gap = abs(a["zprime"] - b["zprime"])
                ga, gb = a["prefill"] + a["decode"], b["prefill"] + b["decode"]
                if (ga < gb) != (a["zprime"] < b["zprime"]):
                    loss += gap
                    inv += 1
            ratio = [t["memory"] / (t["prefill"] + t["decode"]) for t in ts]
            out.append(dict(M=M, report_out=rep, loss=loss / len(ts), inverted_pairs=int(inv),
                            pairs=len(ts) * (len(ts) - 1) // 2, spread=max(ratio) / min(ratio)))
    return out


def main():
    result = {}
    for name, (root, widths, rep) in WORKLOADS.items():
        e = ShapeEst(report_out=rep)
        Lm = l_max(widths, e)
        tdict = {(s, w): terms(s, w, e, Lm) for s, ws in widths.items() for w in ws}
        shares = {f"{s} {w}": {k: round(v[k] / v["zprime"], 3) for k in ("prefill", "decode", "kick", "memory")}
                  | {"zprime_s": round(v["zprime"], 2),
                     "memory_over_work": round(v["memory"] / (v["prefill"] + v["decode"]), 2)}
                  for (s, w), v in tdict.items()}
        tasks = load_tasks(root, widths)
        scores = {c: predicted_loss(tasks, tdict, f) for c, f in CANDIDATES.items()}
        result[name] = dict(L_max=Lm, M_prime=KV_TOKENS - Lm, shares=shares, scores=scores,
                            measured=MEASURED.get(name, {}))
        print(f"\n=== {name}: L_max={Lm}, M'={KV_TOKENS - Lm}, {scores['Z\' (ours)']['tasks']} tasks, "
              f"{scores['Z\' (ours)']['pairs']} competing pairs")
        print(f"{'type':10s} {'Z′ (s)':>7s} " + " ".join(f"{k:>8s}" for k in ("prefill", "decode", "kick", "memory"))
              + "  mem/work")
        for k, v in shares.items():
            print(f"{k:10s} {v['zprime_s']:7.2f} " + " ".join(f"{v[t]:8.1%}" for t in ("prefill", "decode", "kick",
                                                                                         "memory"))
                  + f"  {v['memory_over_work']:8.2f}")
        rs = [v["memory_over_work"] for v in shares.values()]
        result[name]["spread"] = max(rs) / min(rs)
        print(f"spread of memory/work across types: {max(rs) / min(rs):.1f}")
        print(f"{'rule':34s} {'pred. loss':>10s} {'inverted':>9s} {'measured':>9s}")
        for c, s in sorted(scores.items(), key=lambda kv: kv[1]["loss_per_task"]):
            m = MEASURED.get(name, {}).get(c)
            print(f"{c:34s} {s['loss_per_task']:10.3f} {s['inverted_frac']:9.1%} "
                  f"{'' if m is None else f'{m:+.1f}':>9s}")
    result["threshold"] = threshold_sweep(WORKLOADS["E6"][1])
    print("\n=== GPU-work-only predicted loss, E6 mix (one task per type), by report output and KV size")
    for r in result["threshold"]:
        print(f"M={r['M']:6d} report_out={r['report_out']:5d} loss/task={r['loss']:.3f} "
              f"inverted {r['inverted_pairs']}/{r['pairs']}  spread(memory/work)={r['spread']:.1f}")
    (RES / "term_analysis.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
