#!/usr/bin/env bash
# Eighth GPU batch (final report, tail framing): does aging fix the tail beyond Base? Run ON a pod under nohup;
# resumable. Same seeds, rates and caps as the earlier runs of each workload. vLLM and the workload's strongest
# tail baseline are rerun in the same seeds on the same host, so every comparison is paired within this batch.
#   PART=L  Long-Output (longout, 0.45 tasks/s, 16k), seeds 2-6
#   PART=C  Continuum-Favored (roomy, 1.0 tasks/s, 64k, short tools), seeds 2-5
#   PART=F  LAMPS-Favored (lampsturf, 0.6 tasks/s, 32k), seeds 2-5
# Policies: A2 = Z'+Age(2), A2x = Z'+Age(2)+FA+Offload, C0a = vLLM, C1c = Continuum, C0b = Z', C2ps = LAMPS-Order,
# C3x = Z'+FA+Offload, and the offloading controls C0ax = vLLM+Offload, C1cx = Continuum+Offload.
# The sweep is resumable, so rerunning a part with more rounds runs only the missing cells.
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs
PART=${PART:?set PART}
echo "PART $PART START $(date +%T)"
case $PART in
  L) PRESET=longout OUT=results/b8_longout CAPS=1000 SEEDS="${SEEDS:-2 3 4 5 6}" RATE=0.45 \
       ROUNDS="${ROUNDS:-A2 A2x;C0a C1c;C0b C3x;C0ax C1cx}" scripts/cd_sweep.sh ;;
  C) PRESET=roomy OUT=results/b8_continuum CAPS=4000 SEEDS="${SEEDS:-2 3 4 5}" RATE=1.0 DELAY="0.3 1.5 0.0 1.5 1.5" \
       ROUNDS="${ROUNDS:-A2 A2x;C0a C1c;C0ax C1cx;C3x C0b}" scripts/cd_sweep.sh ;;
  F) PRESET=lampsturf OUT=results/b8_lamps CAPS=2000 SEEDS="${SEEDS:-2 3 4 5}" RATE=0.6 \
       ROUNDS="${ROUNDS:-A2 A2x;C0a C2ps}" scripts/cd_sweep.sh ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo "PART $PART EXIT $(date +%T)"
