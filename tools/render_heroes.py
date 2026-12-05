"""Render every hero shot in data/hero/manifest.json at the hero preset (projection shot: tagged, with the zone JSON).

    python tools/render_heroes.py [--only s5_fixed,s5_headstart]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    man = json.loads((ROOT / "data/hero/manifest.json").read_text())
    for sh in man["shots"]:
        if a.only and sh["shot"] not in a.only.split(","):
            continue
        cmd = [sys.executable, str(ROOT / "tools/render_queue.py"), "--ids", str(sh["id"]), "--preset", "hero", "--cam", sh["cam"]]
        if sh.get("projection"):
            cmd += ["--tag", "projection", "--zone-json", str(ROOT / sh["zone_json"])]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=False, cwd=ROOT)
