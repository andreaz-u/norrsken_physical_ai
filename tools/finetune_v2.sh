#!/usr/bin/env bash
cd ~/hs_forklift
.venv/bin/python perception/finetune.py train --epochs 50 --weights-out models/headstart_fl_v2.pt \
    --metrics-out outputs/detector_finetune_v2.json --run-name fl_v2 > logs/finetune2.log 2>&1
echo "$(date) fine-tune v2 exit $?" >> logs/tail_chain.log
