"""P3 table (docs/experiment_plan.md Section 8.3): predictor rules on self-terminating agents (PRESET=adaptive).

For every config: mean / median / p90 over all tasks, seconds saved per task vs C0a (FCFS) and vs C0b (Z' at the
cap, the index a client that is not told the length can compute), with the same (seed, task_id) pairing and
seed-level bootstrap CI as analyze_sweep_a.py; then the mean latency per realized-length class (n_tools, read
from the C0a run of the same seed, so every config is split on the same tasks).
Usage: python scripts/analyze_p3.py results/p3 [--kv kv1000] [--md out.md]
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

from analyze_sweep_a import fmt, q, saved

ORDER = ["C0a", "C0b", "C1", "C2s", "A8", "Pz", "Pg", "Po"]
LABEL = {"C0a": "vLLM (FCFS)", "C0b": "Z' at the cap", "C1": "Continuum-like", "A8": "cap Z' + aging k=8",
         "Pz": "expected remaining Z'", "Pg": "Gittins",
         "C2s": "Autellix-like (PLAS)", "Po": "oracle (told the length)"}


def length_class(row) -> str:
    n = int(row["n_tools"])
    if row["shape"] == "fanout":
        return "fanout 1-3" if n <= 3 else "fanout 4+"
    return "react 1" if n <= 1 else "react 2" if n == 2 else "react 3+"


CLASSES = ["fanout 1-3", "fanout 4+", "react 1", "react 2", "react 3+"]


def load(root: Path, kv: str):
    lat, cls = defaultdict(dict), {}
    for f in sorted((root / kv).glob("s*/tasks_*.csv")):
        seed, cfg = f.parts[-2], f.stem.rsplit("_", 1)[-1]
        for row in csv.DictReader(f.open()):
            if row["latency"] in ("", "None"):
                continue
            lat[cfg][(seed, row["task_id"])] = float(row["latency"])
            if cfg == "C0a":
                cls[(seed, row["task_id"])] = length_class(row)
    return lat, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--kv", default="kv1000")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    lat, cls = load(Path(a.root), a.kv)
    cfgs = [c for c in ORDER if c in lat] + sorted(c for c in lat if c not in ORDER)
    count = {k: sum(v == k for v in cls.values()) for k in CLASSES}
    head = (["config", "rule", "seeds", "n", "mean", "p50", "p90", "saved vs C0a (s)", "saved vs C0b (s)"]
            + [f"{k} (n={count[k]})" for k in CLASSES])
    rows = []
    for c in cfgs:
        d = lat[c]
        xs = list(d.values())
        per = []
        for k in CLASSES:
            v = [x for t, x in d.items() if cls.get(t) == k]
            per.append(f"{st.mean(v):.1f}" if v else "-")
        rows.append([c, LABEL.get(c, ""), str(len({s for s, _ in d})), str(len(xs)), f"{st.mean(xs):.1f}",
                     f"{q(xs, 0.5):.1f}", f"{q(xs, 0.9):.1f}",
                     fmt(saved(lat.get("C0a", {}), d)) if c != "C0a" else "-",
                     fmt(saved(lat.get("C0b", {}), d)) if c != "C0b" else "-"] + per)
    w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    print(f"{a.root} {a.kv}: + = faster than the baseline; * = 95% CI excludes 0 (seed-level bootstrap); "
          "class columns: mean latency (s), classes from the C0a run")
    for r in [head] + rows:
        print("  ".join(x.ljust(w[i]) for i, x in enumerate(r)))
    if a.md:
        md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
        Path(a.md).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
