#!/usr/bin/env bash
# Build overlays + previews for each hero shot as soon as its render exists (runs until every shot has a preview).
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while true; do
  todo=$(.venv/bin/python - <<'PY'
import json, pathlib
m = json.loads(pathlib.Path("data/hero/manifest.json").read_text())
ready, left = [], 0
for s in m["shots"]:
    r = pathlib.Path(f"data/render_checks/hero/{s['cam']}/{s['id']:05d}_projection") if s.get("projection") else pathlib.Path(f"data/renders/hero/{s['cam']}/{s['id']:05d}")
    if pathlib.Path(f"data/hero/{s['shot']}/preview.mp4").exists():
        continue
    left += 1
    if (r / "meta.json").exists():
        ready.append(s["shot"])
print(",".join(ready) + "|" + str(left))
PY
)
  ready=${todo%|*}; left=${todo#*|}
  [ "$left" = "0" ] && { echo "all hero previews done"; break; }
  if [ -n "$ready" ]; then .venv/bin/python -m viz.hero --overlays --only "$ready" >> logs/hero_overlays.log 2>&1; else sleep 60; fi
done
