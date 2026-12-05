#!/usr/bin/env bash
# CPU stages on the scenario pool (server).  Usage: bash tools/cpu_chain.sh [hunt_budget] [first_stage]
# Stages: train evaluate zones hunt_random hunt retrain cp hunt_cp outcomes danger interventions explain atlas
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
B=${1:-6000}
FROM=${2:-train}
STAGES=(train evaluate zones hunt_random hunt retrain cp hunt_cp outcomes danger interventions explain atlas)
go=0
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a logs/cpu_chain.log; }
for s in "${STAGES[@]}"; do
  [ "$s" = "$FROM" ] && go=1
  [ $go = 1 ] || continue
  log "$s"
  case $s in
    train)        $PY -m predict.train > logs/train_E.log 2>&1 ;;
    evaluate)     $PY -m eval.evaluate > logs/evaluate.log 2>&1 ;;
    zones)        $PY -m eval.zone_quality --noisy 0 > logs/zone_quality_gt.log 2>&1
                  $PY -m eval.zone_quality --noisy 1 > logs/zone_quality_noisy.log 2>&1 ;;
    hunt_random)  $PY -m hunt.map_elites --mode random --budget $B --seed 101 --tag C_random > logs/hunt_random.log 2>&1 ;;
    hunt)         $PY -m hunt.map_elites --mode mapelites --budget $B --seed 202 --tag C_hunt > logs/hunt_C.log 2>&1 ;;
    retrain)      $PY -m hunt.retrain --tag C_hunt > logs/retrain.log 2>&1 ;;
    cp)           $PY -m eval.evaluate --only cp > logs/evaluate_cp.log 2>&1 ;;
    hunt_cp)      $PY -m hunt.map_elites --mode mapelites --budget $B --seed 303 --strategy Cp --model entry_Cp --tag Cp_hunt > logs/hunt_Cp.log 2>&1 ;;
    outcomes)     $PY -m eval.outcome > logs/outcome.log 2>&1 ;;
    danger)       $PY site/danger_map.py > logs/danger_map.log 2>&1 ;;
    interventions) $PY site/interventions.py > logs/interventions.log 2>&1 ;;
    explain)      $PY -m predict.explain > logs/explain.log 2>&1 ;;
    atlas)        $PY -m hunt.atlas --make > logs/atlas.log 2>&1 ;;
  esac
done
log "done"
