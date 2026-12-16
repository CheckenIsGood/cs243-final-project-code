#!/usr/bin/env bash
# Fifth GPU batch (final report, docs/final_plan.md). Run ON a pod under nohup; resumable (cd_sweep.sh skips done
# cells). Which part runs is chosen by PART; seeds by SEEDS, so the seeds can be split across pods while every
# config of a seed runs on the same host (paired comparisons).
#   PART=B  long outputs (E6 "longout", 0.45 tasks/s) with the faithful baselines, plus vLLM, ours and
#           ours + full admission + CPU offload rerun on the same host
#   PART=A  term ablations on E1 (base workload) and E6 (long outputs); configs set by AROUNDS
#   PART=C1 Autellix home turf; PART=C2 Continuum home turf; PART=C3 LAMPS home turf (presets in
#           scripts/real_multiagent.py)
#   PART=P  short pilot runs of a preset at several rates (P_PRESET, P_RATES, P_CAPS, P_DELAY, P_ROUNDS)
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs
PART=${PART:?set PART}
SEEDS=${SEEDS:?set SEEDS}
echo "PART $PART SEEDS $SEEDS START $(date +%T)"
case $PART in
  B)  PRESET=longout OUT=results/longout_f CAPS=1000 SEEDS="$SEEDS" RATE=0.45 \
        ROUNDS="C0a C0b;C3x C1c;C2q C2pl" scripts/cd_sweep.sh ;;
  A)  OUT=results/sweep_t CAPS=1000 SEEDS="$SEEDS" RATE=1.0 ROUNDS="${AROUNDS_E1:?}" scripts/cd_sweep.sh
      [ -n "${AROUNDS_E6:-}" ] && PRESET=longout OUT=results/longout_f CAPS=1000 SEEDS="${SEEDS_E6:-$SEEDS}" \
        RATE=0.45 ROUNDS="$AROUNDS_E6" scripts/cd_sweep.sh ;;
  C1) PRESET=${C1_PRESET:-heavytail} OUT=results/home_autellix CAPS=1000 SEEDS="$SEEDS" RATE=${C1_RATE:?} \
        ROUNDS="${C1_ROUNDS:?}" scripts/cd_sweep.sh ;;
  C2) PRESET=${C2_PRESET:-roomy} OUT=results/home_continuum CAPS=${C2_CAPS:?} SEEDS="$SEEDS" RATE=${C2_RATE:?} \
        DELAY=${C2_DELAY:?} ROUNDS="${C2_ROUNDS:?}" scripts/cd_sweep.sh ;;
  C3) PRESET=${C3_PRESET:-lampsturf} OUT=results/home_lamps CAPS=${C3_CAPS:?} SEEDS="$SEEDS" RATE=${C3_RATE:?} \
        ROUNDS="${C3_ROUNDS:?}" scripts/cd_sweep.sh ;;
  P)  # pilots for the home-turf presets: short runs to pick a load at which tasks queue
      export DELAY="${P_DELAY:-}"
      for r in ${P_RATES:?}; do
        PRESET=$P_PRESET OUT=results/pilot_${P_PRESET}_r$r CAPS=${P_CAPS:-1000} SEEDS="$SEEDS" RATE=$r DUR=${P_DUR:-60} \
          ROUNDS="${P_ROUNDS:-C0a C0b}" scripts/cd_sweep.sh
      done ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo "PART $PART EXIT $(date +%T)"
