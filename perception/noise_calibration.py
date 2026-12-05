"""Noise calibration: perception on the rendered test clips vs ground truth -> configs/noise_calibrated.yaml.

    python -m perception.noise_calibration
Robust statistics (the Gaussian noise model should not be driven by a few mismatched detections):
  position sigma = 1.4826 x median absolute deviation per axis after removing the median bias (RMS also reported),
  dropout = 1 - recall when geometrically visible, ID switches per second, phantom tracks per minute,
  forklift sigma (box bottom-centre vs the front-axle reference after removing the median bias), load flag flip rate.
Per light x clothing; cells with < 6 clips or < 200 matched positions fall back to the overall value.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import yaml

from hsutil import p, write_json


def robust_sigma(e: np.ndarray) -> float | None:
    if len(e) < 20:
        return None
    r = e - np.median(e, 0)
    return float(np.mean(1.4826 * np.median(np.abs(r), 0)))


def main():
    rows = [pickle.loads(f.read_bytes())["quality"] for f in sorted(p("data/tracks").glob("*/*.pkl"))]
    if not rows:
        raise SystemExit("no perception results in data/tracks")
    pe = np.concatenate([r["pos_err"] for r in rows if len(r["pos_err"])])
    fe = np.concatenate([r["fl_err"] for r in rows if len(r["fl_err"])])
    dur = sum(r["duration_s"] for r in rows)
    load = [r["load_acc"] for r in rows if r["load_acc"] is not None]
    d = dict(pos_sigma_m=robust_sigma(pe), dropout=1.0 - sum(r["hit"] for r in rows) / max(sum(r["present"] for r in rows), 1),
             id_switch_per_s=sum(r["id_switches"] for r in rows) / dur, ghost_per_min=sum(r["n_ghost_tracks"] for r in rows) / (dur / 60),
             fl_pos_sigma_m=robust_sigma(fe), load_flip=1.0 - float(np.mean(load)) if load else None)
    d = {k: round(float(v), 4) for k, v in d.items() if v is not None}
    by = {}
    for lt in ("bright", "dim", "backlight"):
        for cl in ("hivis", "dark"):
            rr = [r for r in rows if r["light"] == lt and r["clothing"] == cl]
            e = np.concatenate([r["pos_err"] for r in rr if len(r["pos_err"])]) if any(len(r["pos_err"]) for r in rr) else np.zeros((0, 2))
            if len(rr) < 6 or len(e) < 200:
                by[f"{lt}|{cl}"] = {}
                continue
            du = sum(r["duration_s"] for r in rr)
            by[f"{lt}|{cl}"] = {k: round(float(v), 4) for k, v in dict(
                pos_sigma_m=robust_sigma(e), dropout=1.0 - sum(r["hit"] for r in rr) / max(sum(r["present"] for r in rr), 1),
                id_switch_per_s=sum(r["id_switches"] for r in rr) / du, ghost_per_min=sum(r["n_ghost_tracks"] for r in rr) / (du / 60)).items()
                if v is not None}
    rms = dict(person_rms_m=float(np.sqrt(np.mean(np.sum((pe - np.median(pe, 0)) ** 2, 1)) / 2)),
               forklift_rms_m=float(np.sqrt(np.mean(np.sum((fe - np.median(fe, 0)) ** 2, 1)) / 2)))
    out = dict(source="data/tracks/*/*.pkl (perception on rendered test clips)", n_clips=len(rows),
               forklift_bias_m=np.median(fe, 0).round(3).tolist(), robust=True, rms_for_reference=rms, default=d, by_cond=by)
    p("configs/noise_calibrated.yaml").write_text("# written by perception/noise_calibration.py — do not edit\n" + yaml.safe_dump(out, sort_keys=False))
    write_json(p("outputs/noise_calibration.json"), out)
    print(yaml.safe_dump(out, sort_keys=False))


if __name__ == "__main__":
    main()
