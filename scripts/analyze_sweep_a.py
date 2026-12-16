"""Sweep A table (docs/experiment_plan.md Section 8.2): index ablation + aging, one KV cap.

For every config: mean / median / p90 over all tasks; seconds saved per task vs C0a (stock vLLM) and vs C0b (the
index), with a two-level (seed, then task) bootstrap CI and the same pairing by (seed, task_id) as
analyze_sweep.py; and the six-turn ReAct class (mean, p90, and its paired change vs C0a), which is what aging is
meant to fix. Run it on one root only, so every comparison is on the same host (Sweep A reruns C0a/C0b/C1).
Usage: python scripts/analyze_sweep_a.py results/sweep_a [--kv kv1000] [--md out.md]
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_sweep import boot_ci_seeds  # noqa: E402

ORDER = ["C0a", "C0b", "C1", "C1s", "C2s", "C2ps", "C8", "C9", "A1", "A2", "A4", "A8", "C1c", "C2q", "C2pl", "Pz"]
LABEL = {"C0a": "vLLM (FCFS)", "C0b": "Z' (ours)", "C1": "Continuum-like", "C1s": "task FCFS",
         "C2s": "Autellix-like", "C2ps": "LAMPS-like", "C8": "GPU work only", "C9": "Z' w/o kick term",
         "A1": "aging k=1", "A2": "aging k=2", "A4": "aging k=4", "A8": "aging k=8",
         "C1c": "Continuum (cost-model TTL)", "C2q": "Autellix (queues)", "C2pl": "LAMPS (full ranking)",
         "Pz": "predictor (ours)"}


def task_class(row) -> str:
    if row["shape"] == "fanout":
        return "fanout"
    return f"react-{int(row['model_calls']) - 1}"


def load(root: Path, kv: str):
    lat = defaultdict(dict)  # cfg -> {(seed, task_id): latency}
    cls = {}
    for f in sorted((root / kv).glob("s*/tasks_*.csv")):
        seed, cfg = f.parts[-2], f.stem.rsplit("_", 1)[-1]
        for row in csv.DictReader(f.open()):
            if row["latency"] in ("", "None"):
                continue
            lat[cfg][(seed, row["task_id"])] = float(row["latency"])
            cls.setdefault((seed, row["task_id"]), task_class(row))
    return lat, cls


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def saved(base: dict, d: dict, keys=None):
    """Mean seconds saved per task (base - cfg) and its seed-level bootstrap CI."""
    by_seed = defaultdict(list)
    for k, v in d.items():
        if k in base and (keys is None or k in keys):
            by_seed[k[0]].append(base[k] - v)
    xs = [x for v in by_seed.values() for x in v]
    if not xs:
        return None
    lo, hi = boot_ci_seeds(list(by_seed.values()), n=2000)
    return st.mean(xs), lo, hi, len(by_seed)


def fmt(r):
    if r is None:
        return "-"
    m, lo, hi, k = r
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]{star}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--kv", default="kv1000")
    ap.add_argument("--md", default=None, help="also write the table as markdown here")
    a = ap.parse_args()
    lat, cls = load(Path(a.root), a.kv)
    cfgs = [c for c in ORDER if c in lat] + sorted(c for c in lat if c not in ORDER)
    r6 = {k for k, c in cls.items() if c == "react-6"}
    head = ["config", "rule", "seeds", "n", "mean", "p50", "p90", "saved vs C0a (s)", "saved vs C0b (s)",
            "ReAct-6 mean", "ReAct-6 p90", "ReAct-6 saved vs C0a"]
    rows = []
    for c in cfgs:
        d = lat[c]
        xs = list(d.values())
        x6 = [v for k, v in d.items() if k in r6]
        rows.append([c, LABEL.get(c, ""), str(len({s for s, _ in d})), str(len(xs)), f"{st.mean(xs):.1f}",
                     f"{q(xs, 0.5):.1f}", f"{q(xs, 0.9):.1f}",
                     fmt(saved(lat.get("C0a", {}), d)) if c != "C0a" else "-",
                     fmt(saved(lat.get("C0b", {}), d)) if c != "C0b" else "-",
                     f"{st.mean(x6):.1f}" if x6 else "-", f"{q(x6, 0.9):.1f}" if x6 else "-",
                     fmt(saved(lat.get("C0a", {}), d, r6)) if c != "C0a" else "-"])
    w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    print(f"{a.root} {a.kv}: + = faster than the baseline; * = 95% CI excludes 0 (seed-level bootstrap)")
    for r in [head] + rows:
        print("  ".join(x.ljust(w[i]) for i, x in enumerate(r)))
    if a.md:
        md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows]
        Path(a.md).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
