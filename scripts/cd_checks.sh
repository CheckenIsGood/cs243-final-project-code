#!/usr/bin/env bash
# Pre-sweep checks on a 2-GPU pod (run ON the pod, under nohup). docs/experiment_plan.md Section 8.2 / 8.3 P1.
#   GPU 0: sanity rerun of the midterm cell C0b, seed 2, 16k (1000 blocks), fixed-structure workload. Its mean and
#          median should match results/sweep/kv1000/s2 (midterm) within run-to-run noise.
#   GPU 1: adaptive smoke run (PRESET=adaptive, C0b, seed 2, 16k): how many turns / searches Qwen3-8B takes when
#          it decides its own length (n_tools in the tasks CSV).
set -uo pipefail
cd /workspace/codesign
SEED=${SEED:-2} RATE=${RATE:-1.0} DUR=${DUR:-90} KVB=${KVB:-1000}
export MAXLEN=12288
mkdir -p results/logs results/sanity results/adaptive_smoke
scripts/cd_serve.sh 0 9000 "$KVB" C0b &
scripts/cd_serve.sh 1 9001 "$KVB" C0b &
wait
for p in 9000 9001; do curl -sf http://127.0.0.1:$p/health > /dev/null || { echo "NOT_UP $p"; exit 1; }; done
scripts/cd_run.sh 9000 C0b "$SEED" "results/sanity/kv$KVB/s$SEED" "$RATE" "$DUR" > results/logs/check_sanity.log 2>&1 &
PRESET=adaptive scripts/cd_run.sh 9001 C0b "$SEED" "results/adaptive_smoke/kv$KVB/s$SEED" "$RATE" "$DUR" \
  > results/logs/check_adaptive.log 2>&1 &
wait
echo "CHECKS_DONE $(date +%T)"
grep -h '^{' results/logs/check_sanity.log | tail -1
grep -h '^{' results/logs/check_adaptive.log | tail -1
