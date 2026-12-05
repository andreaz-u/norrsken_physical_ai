#!/usr/bin/env bash
# Stage 4 orchestration (render workstream): fine-tune as soon as >= 1200 still images exist, then dataset clips.
cd ~/hs_forklift
until [ $(ls data/renders/stills/*/rgb/*.jpg 2>/dev/null | wc -l) -ge 1200 ]; do sleep 20; done
echo "$(date) stills >= 1200 -> stop stills workers, start fine-tune"
for p in $(pgrep -f "[r]ender_queue.py stills"); do kill -- -$(ps -o pgid= -p $p | tr -d " ") 2>/dev/null; done
sleep 5
.venv/bin/python perception/finetune.py train --epochs 40 > logs/finetune1.log 2>&1 &
FT=$!
sleep 90   # let the fine-tune claim its GPU slot first
nohup setsid .venv/bin/python tools/render_queue.py --set data/render_set.json --preset dataset > logs/worker1.log 2>&1 < /dev/null &
wait $FT
echo "$(date) fine-tune exit $?"
cp outputs/detector_finetune.json outputs/detector_finetune_pass1.json
nohup setsid .venv/bin/python tools/render_queue.py --set data/render_set.json --preset dataset --reverse > logs/worker2.log 2>&1 < /dev/null &
nohup setsid .venv/bin/python tools/render_queue.py stills --set data/stills_set.json > logs/worker3.log 2>&1 < /dev/null &
echo "$(date) resumed dataset x2 + stills"
