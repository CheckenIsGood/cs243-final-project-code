#!/usr/bin/env bash
# Second GPU batch (docs/experiment_plan.md Section 8.3/8.5), run ON a 2-GPU pod under nohup, after pod_setup.sh
# and after copying results/p3 (the P3 reference runs) to the pod. Resumable: finished cells are skipped.
#   1. natural adaptive runs: C0a for seeds 5-8 (the length references for replay) and Autellix-like (C2s) for
#      seeds 2-8 (does an unknown-length scheduler match our predictor on the natural workload?)
#   2. P3 v2, length replay: every config does the same work per seed; adds C2s and the oracle (Po); 7 seeds
#   3. memory terms under a tighter cap (fixed workload): Z' vs GPU-work-only vs no-kick, plus FCFS, at 800 blocks
# GPU rotation by seed is on (cd_sweep.sh ROTATE=1).
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs
echo "STEP1 $(date +%T)"
PRESET=adaptive OUT=results/p3 CAPS=1000 SEEDS="2 3 4 5 6 7 8" RATE=2.0 ROUNDS="C0a C2s" scripts/cd_sweep.sh
echo "STEP2 $(date +%T)"
PRESET=replay OUT=results/p3r CAPS=1000 SEEDS="2 3 4 5 6 7 8" RATE=2.0 \
  ROUNDS="C0a C0b;C1 C2s;Pz Pg;Po A8" scripts/cd_sweep.sh
echo "STEP3 $(date +%T)"
OUT=results/sweep_m CAPS=800 SEEDS="2 3 4 5 6" ROUNDS="C0b C8;C9 C0a" scripts/cd_sweep.sh
echo "BATCH2_EXIT $(date +%T)"
