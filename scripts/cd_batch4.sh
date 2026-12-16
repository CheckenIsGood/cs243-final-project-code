#!/usr/bin/env bash
# Fourth GPU batch (final report): the faithful baselines (Continuum cost-model TTL C1c, Autellix queues C2q,
# LAMPS area + strategy + starvation counter C2pl), rerun with vLLM and ours on one pod so every comparison is
# paired on the same host. Run ON the pod under nohup after pod_setup.sh. Resumable (cd_sweep.sh skips done cells).
#   0. smoke: 40 s of each new config (engine code paths only exercised on vLLM)
#   1. E1 base workload, 16k KV, 1 task/s, 7 seeds (old Autellix-like C2s for an old-vs-new check on this host)
#   2. E3 unknown lengths (length replay), 2 tasks/s, 7 seeds (Pz = our predictor)
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs
echo "STEP0 $(date +%T)"
OUT=results/smoke_f CAPS=1000 SEEDS="99" RATE=1.0 DUR=40 ROUNDS="C1c C2pl;C2q C0a" scripts/cd_sweep.sh
for c in C1c C2pl; do python3 -c "import json; d=json.load(open('results/smoke_f/kv1000/s99/cdstats_${c}_s99.json')); print('SMOKE $c', {k: v for k, v in d.items() if k not in ('config', 't') and v})"; done
grep -h "^LAMPS" results/logs/run_s99_C2pl_s99.log | tail -1
[ "${SMOKE_ONLY:-0}" = 1 ] && { echo BATCH4_SMOKE_EXIT; exit 0; }
echo "STEP1 $(date +%T)"
OUT=results/sweep_f CAPS=1000 SEEDS="2 3 4 5 6 7 8" RATE=1.0 ROUNDS="C1c C2q;C2pl C0a;C0b C2s" scripts/cd_sweep.sh
echo "STEP2 $(date +%T)"
PRESET=replay OUT=results/p3f CAPS=1000 SEEDS="2 3 4 5 6 7 8" RATE=2.0 \
  ROUNDS="C1c C2q;C2pl C0a;Pz C2s" scripts/cd_sweep.sh
echo "BATCH4_EXIT $(date +%T)"
