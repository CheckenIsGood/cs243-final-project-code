#!/usr/bin/env bash
# Third GPU batch (docs/experiment_plan.md Section 8.6), run ON a 2-GPU pod under nohup, after pod_setup.sh, the
# model download, and copying results/p3 (the replay references) to the pod. Resumable: finished cells are skipped.
# Steps in priority order (the most important result first, in case the batch has to stop early):
#   1. long outputs ("longout" preset, fixed workload): does Z' (memory-time terms) beat GPU-work-only (C8) when
#      some agents write long reports? Plus FCFS, no-kick, Autellix-like and aging.
#   2. swap-based preemption on the same workload: Thm D's admission (prefix + kicks, C3) with and without CPU KV
#      offloading (C3x), against the index on stock admission (C0b, from step 1).
#   3. aging on the predictor (zpred_age, kappa 4/8/16) on the replay workload, with Pz rerun on this host.
#   4. arrival-rate sweep on the replay workload (rates 1.0 and 1.5: the same tasks as rate 2.0, spread out).
# GPU rotation by seed is on (cd_sweep.sh ROTATE=1).
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs
LRATE=${LRATE:-0.6}
echo "STEP1 $(date +%T)"
PRESET=longout OUT=results/longout CAPS=1000 SEEDS="2 3 4 5 6" RATE=$LRATE ROUNDS="C0a C0b;C8 C9;C2s A8" scripts/cd_sweep.sh
echo "STEP2 $(date +%T)"
PRESET=longout OUT=results/longout CAPS=1000 SEEDS="2 3 4 5 6" RATE=$LRATE ROUNDS="C3 C3x;C0bx" scripts/cd_sweep.sh
echo "STEP3 $(date +%T)"
PRESET=replay OUT=results/p3a CAPS=1000 SEEDS="2 3 4 5 6 7 8" RATE=2.0 ROUNDS="Pz Pa8;Pa4 Pa16" scripts/cd_sweep.sh
echo "STEP4 $(date +%T)"
for r in 1.0 1.5; do
  PRESET=replay OUT=results/p3r_rate$r CAPS=1000 SEEDS="2 3 4 5" RATE=$r ROUNDS="C0a C2s;Pz Po" scripts/cd_sweep.sh
done
echo "BATCH3_EXIT $(date +%T)"
