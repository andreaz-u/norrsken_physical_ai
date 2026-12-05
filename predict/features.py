"""Features for the entry predictor E: P(person enters the zone within 3 s)."""
from __future__ import annotations

import math

import numpy as np

from sim.kinematics import point_in_sweep

FEATS = ["d_zone", "dd_zone", "closing", "ttc_zone", "rel_vx", "rel_vy", "lon_x", "lat_y", "speed_p", "age_s",
         "edge_d", "head_cos", "fl_v", "fl_loaded", "fl_yaw", "fl_dir", "conf"]


def track_features(zone: dict, st: dict, trks: list[dict], prev_d: dict, edge_d: np.ndarray, hz: float) -> np.ndarray:
    """One row per active track. prev_d: tid -> previous d_zone (updated in place)."""
    if not trks:
        return np.zeros((0, len(FEATS)))
    px = np.array([t["x"] for t in trks])
    py = np.array([t["y"] for t in trks])
    d, k = point_in_sweep(px, py, zone["xs"], zone["ys"], zone["hds"], zone["rect"])
    c, s = math.cos(st["heading"]), math.sin(st["heading"])
    fvx = st["v"] * st["dir"] * c
    fvy = st["v"] * st["dir"] * s
    rows = []
    for j, t in enumerate(trks):
        pd = prev_d.get(t["tid"])
        dd = 0.0 if pd is None else (d[j] - pd) * hz
        prev_d[t["tid"]] = float(d[j])
        rvx, rvy = t["vx"] - fvx, t["vy"] - fvy
        dx, dy = t["x"] - st["x"], t["y"] - st["y"]
        zx, zy = zone["xs"][k[j]] - t["x"], zone["ys"][k[j]] - t["y"]
        sp = math.hypot(t["vx"], t["vy"])
        nz = math.hypot(zx, zy)
        hc = (t["vx"] * zx + t["vy"] * zy) / (sp * nz) if sp > 0.1 and nz > 1e-3 else 0.0
        closing = -dd
        ttc = d[j] / closing if closing > 0.05 and d[j] > 0 else (0.0 if d[j] <= 0 else 10.0)
        rows.append([d[j], dd, closing, min(ttc, 10.0), c * rvx + s * rvy, -s * rvx + c * rvy, c * dx + s * dy,
                     -s * dx + c * dy, sp, t["age"] / hz, float(edge_d[j]), hc, st["v"], st["loaded"],
                     st["yaw_rate"], st["dir"], t["conf"]])
    return np.asarray(rows, float)
