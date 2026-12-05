"""Watch data/hero/manifest.json and render every listed hero shot at the hero preset (resumable).

    python tools/hero_watch.py [--preset hero] [--now]

Manifest: [{"shot": "...", "id": 90001, "cam": "cam_D"}, ...] or {"shots": [...]}. An entry with
"projection": true and "zone_json" renders with the zone projection to data/render_checks/<preset>/<cam>/<id>_projection/
(so it never overwrites the plain shot of the same id). A shot renders once its scenario JSON exists; output
data/renders/<preset>/<cam>/<id>/. Hero jobs have GPU priority (tools/gpu_queue.py). Unless --now, it waits
until the dataset clips of data/render_set.json are done (they have priority). Polls every 60 s, runs until killed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.render_queue import clip_dir, render_clip, scen_path  # noqa: E402


def dataset_done() -> bool:
    rs = ROOT / "data" / "render_set.json"
    if not rs.exists():
        return True
    clips = json.loads(rs.read_text())["clips"]
    return all((clip_dir(c["id"], "dataset", c["cam"]) / "meta.json").exists() for c in clips)


def heroes_done(preset="hero") -> bool:
    man = ROOT / "data" / "hero" / "manifest.json"
    if not man.exists():
        return False
    d = json.loads(man.read_text())
    shots = d["shots"] if isinstance(d, dict) else d
    return all((clip_dir(int(s["id"]), preset, s["cam"], "projection" if s.get("projection") else None)
                / "meta.json").exists() or not scen_path(int(s["id"])).exists() for s in shots)


def atlas_loop():
    """Failure-atlas stills: data/hunt/atlas_manifest.json entries {id, cam, t} -> one dataset-preset frame at t
    (--t0 t --t1 t+0.1 --tag atlas) in data/render_checks/dataset/<cam>/<id>_atlas/. Starts after the hero shots."""
    man = ROOT / "data" / "hunt" / "atlas_manifest.json"
    failed: dict = {}
    while True:
        if man.exists() and heroes_done():
            d = json.loads(man.read_text())
            items = d["entries"] if isinstance(d, dict) and "entries" in d else (d["shots"] if isinstance(d, dict)
                                                                                 else d)
            for s in items:
                sid, cam, t = int(s["id"]), s["cam"], float(s["t"])
                key = (sid, cam)
                if failed.get(key, 0) >= 2 or not scen_path(sid).exists() or \
                        (clip_dir(sid, "dataset", cam, "atlas") / "meta.json").exists():
                    continue
                print(time.strftime("%H:%M:%S"), "atlas", sid, cam, t, flush=True)
                try:
                    out = render_clip(sid, "dataset", cam, t0=t, t1=t + 0.1, tag="atlas")
                    (out / "atlas_entry.json").write_text(json.dumps(s))
                except Exception as e:  # noqa: BLE001
                    failed[key] = failed.get(key, 0) + 1
                    print("  FAILED", sid, e, flush=True)
                    with open(ROOT / "logs" / "render_failures.log", "a") as f:
                        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} atlas {sid} {cam} {str(e)[-1500:]}\n")
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="hero")
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--atlas", action="store_true", help="watch data/hunt/atlas_manifest.json instead")
    a = ap.parse_args()
    if a.atlas:
        atlas_loop()
        return
    man = ROOT / "data" / "hero" / "manifest.json"
    failed: dict = {}
    while True:
        if man.exists() and (a.now or dataset_done()):
            d = json.loads(man.read_text())
            shots = d["shots"] if isinstance(d, dict) else d
            for s in shots:
                sid, cam = int(s["id"]), s["cam"]
                proj = bool(s.get("projection"))
                tag = "projection" if proj else None          # -> data/render_checks/hero/<cam>/<id>_projection/
                zj = s.get("zone_json") if proj else None
                if zj and not Path(zj).is_absolute():
                    zj = str(ROOT / zj)
                key = (sid, cam, tag)
                if failed.get(key, 0) >= 2 or not scen_path(sid).exists() or \
                        (clip_dir(sid, a.preset, cam, tag) / "meta.json").exists() or (zj and not Path(zj).exists()):
                    continue
                print(time.strftime("%H:%M:%S"), "hero", s.get("shot"), sid, cam, tag, flush=True)
                try:
                    out = render_clip(sid, a.preset, cam, tag=tag, zone_json=zj)
                    (out / "shot.json").write_text(json.dumps(s))
                    print("  done", out, flush=True)
                except Exception as e:  # noqa: BLE001
                    failed[key] = failed.get(key, 0) + 1
                    print("  FAILED", sid, e, flush=True)
                    with open(ROOT / "logs" / "render_failures.log", "a") as f:
                        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} hero {sid} {cam} {str(e)[-1500:]}\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
