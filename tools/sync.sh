#!/usr/bin/env bash
# Laptop <-> GPU server sync. Laptop is source of truth for code; server for generated artefacts.
#   tools/sync.sh push   # code -> server
#   tools/sync.sh pull   # data/outputs/logs/submission (+ files the server rewrites) -> laptop
#   tools/sync.sh both
set -euo pipefail
HOST=${HEADSTART_HOST:-local-vps}
REMOTE=${HEADSTART_REMOTE:-hs_forklift}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
push() {
  rsync -az --delete-after \
    --exclude '.venv' --exclude 'secrets/' --exclude '.git/' --exclude '__pycache__/' --exclude 'data/' --exclude 'outputs/' \
    --exclude 'logs/' --exclude 'submission/' --exclude '.done/' --exclude 'assets/' --exclude 'models/' \
    --exclude 'configs/noise_calibrated.yaml' --exclude 'README.md' --exclude 'runs/' --exclude 'video/vo/' \
    --exclude 'docs/media/' --exclude 'docs/index.html' --exclude 'docs/tests/glance/' --exclude 'docs/tests/reaction/' \
    --exclude 'deck/visuals/' --exclude 'deck/submission/' --exclude 'deck/content.json' \
    --exclude 'video/vo_script.md' --exclude 'video/RECORD_VO.md' --exclude 'video/demo_edit.blend' \
    --exclude 'deck/node_modules/' \
    "$HERE/" "$HOST:$REMOTE/"
  # README is rewritten by eval/report.py on the server: only push if the laptop copy is newer
  rsync -azu "$HERE/README.md" "$HOST:$REMOTE/README.md" 2>/dev/null || true
}
pull() {
  for d in data outputs logs submission .done assets models; do
    rsync -azuL "$HOST:$REMOTE/$d/" "$HERE/$d/" 2>/dev/null || true
  done
  rsync -azu "$HOST:$REMOTE/configs/noise_calibrated.yaml" "$HERE/configs/" 2>/dev/null || true
  rsync -azu "$HOST:$REMOTE/README.md" "$HERE/" 2>/dev/null || true
  for d in video/vo docs/media docs/tests/glance docs/tests/reaction deck/visuals; do
    mkdir -p "$HERE/$d"; rsync -azu "$HOST:$REMOTE/$d/" "$HERE/$d/" 2>/dev/null || true
  done
  for f in docs/index.html deck/content.json video/vo_script.md video/RECORD_VO.md video/demo_edit.blend; do
    rsync -azu "$HOST:$REMOTE/$f" "$HERE/$f" 2>/dev/null || true
  done
}
case "${1:-both}" in
  push) push ;;
  pull) pull ;;
  both) push; pull ;;
  *) echo "usage: $0 push|pull|both"; exit 1 ;;
esac
