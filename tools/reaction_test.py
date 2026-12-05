"""Cab-alert reaction test (ask volunteers first; ~3 min each).

    python tools/reaction_test.py --make                    # docs/tests/reaction/cab_{full,slow,stop}.png
    open docs/tests/reaction.html in a browser (or the GitHub Pages copy); volunteers download reaction_*.json
    python tools/reaction_test.py --aggregate results/*.json   -> outputs/reaction_test.json (feeds the driver model)

Label honestly: lab reaction to a screen, not a real forklift cab.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hsutil import p, write_json


def make(frame: str | None):
    from PIL import Image
    from viz.cab import cab_display
    fr = Image.open(frame) if frame else None
    out = p("docs/tests/reaction")
    out.mkdir(parents=True, exist_ok=True)
    for m in ("FULL", "SLOW", "STOP"):
        cab_display(fr, m, size=(1280, 720)).save(out / f"cab_{m.lower()}.png")
    print("stimuli ->", out)


def aggregate(files):
    rts, by, vols = [], {"slow": [], "stop": []}, 0
    fs = 0
    for f in files:
        d = json.loads(Path(f).read_text())
        vols += 1
        for t in d["trials"]:
            if t.get("false_start"):
                fs += 1
                continue
            r = t["rt_ms"] / 1000.0
            if 0.1 <= r <= 3.0:            # drop anticipations and lapses
                rts.append(r)
                by[t["colour"]].append(r)
    if not rts:
        raise SystemExit("no valid trials")
    out = dict(n_volunteers=vols, n_trials=len(rts), false_starts=fs, median_s=float(np.median(rts)),
               p90_s=float(np.percentile(rts, 90)), median_amber_s=float(np.median(by["slow"])) if by["slow"] else None,
               median_red_s=float(np.median(by["stop"])) if by["stop"] else None, samples_s=[round(r, 3) for r in rts],
               note="lab reaction to a screen alert (with beep), not a real forklift cab")
    write_json(p("outputs/reaction_test.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k != "samples_s"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--frame", default=None, help="an overlay composite to show on the cab screen")
    ap.add_argument("--aggregate", nargs="*")
    a = ap.parse_args()
    if a.make:
        make(a.frame)
    if a.aggregate:
        aggregate(sorted(sum((glob.glob(x) for x in a.aggregate), [])))
