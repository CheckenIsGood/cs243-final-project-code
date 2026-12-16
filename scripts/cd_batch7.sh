#!/usr/bin/env bash
# Seventh GPU batch (final report; predictions written beforehand in docs/final_plan.md "Batch 7"). Run ON a pod
# under nohup; resumable (cd_sweep.sh skips done cells). PART picks the experiment; seeds run one at a time, all
# configs of a seed on the same host (paired comparisons), so a cut run keeps whole seeds.
#   PART=A1  long outputs (longout) at 32k: does dropping the kick term help when preemptions are rare?
#   PART=A2  LAMPS home turf at 16k: the kick term should no longer hurt; keep-or-discard still loses
#   PART=A3  LAMPS home turf at 64k: does keep-or-discard pay with spare memory?
#   PART=B   long outputs at 0.35 and 0.55 tasks/s with the faithful baselines
#   PART=C   second model (MODEL, default Qwen/Qwen3-14B): calibrate, then E1 and E6 at the same utilisation
#   PART=D   Autellix home turf at 2.0 tasks/s
set -uo pipefail
cd /workspace/codesign
mkdir -p results/logs results/calibration
PART=${PART:?set PART}
SEEDS=${SEEDS:?set SEEDS}
echo "PART $PART SEEDS $SEEDS START $(date +%T)"
case $PART in
  A1) PRESET=longout OUT=results/b7_longout32k CAPS=2000 SEEDS="$SEEDS" RATE=0.45 \
        ROUNDS="C0a C0b;C9 T3" scripts/cd_sweep.sh ;;
  A2) PRESET=lampsturf OUT=results/b7_lamps16k CAPS=1000 SEEDS="$SEEDS" RATE=0.6 \
        ROUNDS="C0a C0b;C9 C2ps;C2pl C8" scripts/cd_sweep.sh ;;
  A3) PRESET=lampsturf OUT=results/b7_lamps64k CAPS=4000 SEEDS="$SEEDS" RATE=0.6 \
        ROUNDS="C0a C2pl;C2ps C0b;C9 C8" scripts/cd_sweep.sh ;;
  B)  for r in ${B_RATES:-0.55 0.35}; do
        PRESET=longout OUT=results/b7_longout_r$r CAPS=1000 SEEDS="$SEEDS" RATE=$r \
          ROUNDS="C0a C0b;C3x C2pl;C1c C2q" scripts/cd_sweep.sh
      done ;;
  C)  source /opt/venv/bin/activate
      export MODEL=${MODEL:-Qwen/Qwen3-14B} PROFILE=results/calibration/batch_profile_14b.json
      if [ ! -s "$PROFILE" ]; then
        MAXLEN=12288 scripts/cd_serve.sh 0 9000 "" C0a || { echo "CALIB_SERVER_FAILED"; exit 1; }
        python scripts/profile_batch.py --base-url http://127.0.0.1:9000 --model "$MODEL" --out-path "$PROFILE" \
          || { echo "CALIB_FAILED"; exit 1; }
        pkill -f "vllm serv[e].*--port 9000"; sleep 10
      fi
      read A14 ALPHA14 < <(python -c "import json; p=json.load(open('$PROFILE')); print(p['a'], p.get('alpha', 1.14e-4))")
      export TTL_ALPHA=$ALPHA14
      # same utilisation as the 8B runs: scale the arrival rate by the per-step time ratio a(8B)/a(14B)
      R1=$(python -c "print(round(1.0 * 0.027767 / $A14, 3))"); R6=$(python -c "print(round(0.45 * 0.027767 / $A14, 3))")
      # Override (2026-12-14, after the first 14B seed ran at 0.306 with vLLM at 25 s vs 50 s for 8B): the fitted a
      # is inflated by a jump in per-token time from B=1 to B=2 (r2 0.90); the B=1 per-token time and the slope c
      # both put 14B at 1.96x the 8B cost, so the rates are 1.0/1.96 and 0.45/1.96.
      R1=${R1_14B:-$R1}; R6=${R6_14B:-$R6}
      echo "CALIB a=$A14 alpha=$ALPHA14 -> rates E1 $R1, E6 $R6"
      # longer arrival windows than the 8B runs (90 s), so a seed still has enough tasks at the lower rates
      OUT=results/b7_14b_e1 CAPS=1000 SEEDS="$SEEDS" RATE=$R1 DUR=${DUR_E1:-180} \
        ROUNDS="C0a C0b;C1c C2q;C2pl T3" scripts/cd_sweep.sh
      PRESET=longout OUT=results/b7_14b_e6 CAPS=1000 SEEDS="$SEEDS" RATE=$R6 DUR=${DUR_E6:-270} \
        ROUNDS="C0a C0b;C1c C2q;C2pl T3" scripts/cd_sweep.sh ;;
  D)  PRESET=heavytail OUT=results/b7_heavytail_r2 CAPS=1000 SEEDS="$SEEDS" RATE=2.0 \
        ROUNDS="C0a C2q;Pz Pg" scripts/cd_sweep.sh ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo "PART $PART EXIT $(date +%T)"
