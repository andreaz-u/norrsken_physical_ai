#!/usr/bin/env bash
# Render workstream tail (after the hero shots): refreshed contact sheet, dataset pass 2 while the GPU is free,
# and a second fine-tune on all stills -> models/headstart_fl_v2.pt (v1 stays at models/headstart_fl.pt).
cd ~/hs_forklift
until .venv/bin/python -c "import sys; sys.path.insert(0,'.'); from tools.hero_watch import heroes_done; sys.exit(0 if heroes_done() else 1)"; do sleep 30; done
echo "$(date) heroes done"
.venv/bin/python tools/contact_sheet.py > logs/contact_sheet.log 2>&1
echo "$(date) contact sheet refreshed"
nohup setsid .venv/bin/python tools/render_queue.py --set data/render_set.json --subset pass2 --preset dataset > logs/worker_p2a.log 2>&1 < /dev/null &
until [ -z "$(pgrep -f '[r]ender_queue.py stills')" ]; do sleep 30; done
echo "$(date) stills done: $(ls data/renders/stills/*/rgb/*.jpg | wc -l) images"
.venv/bin/python perception/finetune.py train --epochs 50 --weights-out models/headstart_fl_v2.pt \
    --metrics-out outputs/detector_finetune_v2.json --run-name fl_v2 > logs/finetune2.log 2>&1
echo "$(date) fine-tune v2 exit $?"
