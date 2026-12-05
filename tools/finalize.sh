#!/usr/bin/env bash
# Final assembly on the server after tools/cpu_chain.sh and the hero renders:
#   bash tools/finalize.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a logs/finalize.log; }
log "perception eval";   $PY -m eval.perception_eval  > logs/perception_eval.log 2>&1 || log "  perception eval FAILED"
log "atlas renders"
if [ -f data/hunt/atlas_manifest.json ]; then
  $PY - <<'PY' > /tmp/atlas_jobs.txt
import json
for s in json.load(open("data/hunt/atlas_manifest.json"))["shots"]:
    print(s["id"], s["cam"], round(s["t"], 2))
PY
  while read -r id cam t; do
    [ -d "data/render_checks/dataset/$cam/${id}_atlas/rgb" ] && continue
    $PY tools/render_queue.py --ids "$id" --preset dataset --cam "$cam" --t0 "$t" --t1 "$(echo "$t + 0.1" | bc)" --tag atlas >> logs/atlas_render.log 2>&1
  done < /tmp/atlas_jobs.txt
fi
log "atlas";             $PY -m hunt.atlas --build    > logs/atlas_build.log 2>&1 || log "  atlas FAILED"
log "charts";            $PY -m viz.charts            > logs/charts.log 2>&1 || log "  charts FAILED"
log "hero stills/replay"; $PY -m viz.hero --stills --replay > logs/hero_stills.log 2>&1 || log "  hero stills FAILED"
log "reaction stimuli";  $PY tools/reaction_test.py --make --frame deck/visuals/hero_still.png > logs/reaction_make.log 2>&1 || log "  reaction FAILED"
log "glance stimuli";    $PY tools/glance_test.py --make > logs/glance_make.log 2>&1 || log "  glance FAILED"
log "numbers";           $PY -m eval.numbers          > logs/numbers.log 2>&1 || log "  numbers FAILED"
log "report";            $PY -m eval.report           > logs/report.log 2>&1 || log "  report FAILED"
log "vo";                $PY -m video.vo --script > logs/vo.log 2>&1 && $PY -m video.vo --process >> logs/vo.log 2>&1 || log "  vo FAILED"
log "video";             $PY -m video.build           > logs/video.log 2>&1 || log "  video FAILED"
log "package";           $PY tools/package.py         > logs/package.log 2>&1 || log "  package FAILED"
log "done"
