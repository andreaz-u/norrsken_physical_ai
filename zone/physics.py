"""P: the physics zone. The stopping envelope along the forklift's current path.

    length = v * t_react + v^2 / (2 * a_brake(load)) + margin
    bent along the current turn (constant curvature = yaw_rate / speed), the whole footprint swept along that
    arc so the counterweight's swing-out in a turn is inside the zone, grows when loaded (lower deceleration and
    longer front), collapses to footprint + margin when stopped. Path-aware: only the travel direction counts.
"""
from __future__ import annotations

import math

import numpy as np

from sim.kinematics import arc_poses, footprint_local, point_in_sweep


class PhysicsZone:
    def __init__(self, cfg: dict, margin: float | None = None, path_aware: bool = True, shrink: bool = True):
        Z = cfg["zone"]
        self.F = cfg["forklift"]
        self.t_r = Z["t_react_s"]
        self.a0 = Z["a_brake_mps2"]
        self.lf = Z["load_factor"]
        self.margin = Z["margin_default_m"] if margin is None else margin
        self.lat = Z["lateral_margin_m"]
        self.stop_margin = Z["stop_margin_m"]
        self.stopped = Z["stopped_mps"]
        self.max_len = Z["max_len_m"]
        self.step = Z["path_step_m"]
        self.path_aware = path_aware
        self.shrink = shrink

    def a_brake(self, loaded: bool) -> float:
        return self.a0 * (self.lf if loaded else 1.0)

    def length(self, v: float, loaded: bool) -> float:
        v = abs(v)
        return min(v * self.t_r + v * v / (2 * self.a_brake(loaded)) + self.margin, self.max_len)

    def t_stop(self, v: float, loaded: bool) -> float:
        return self.t_r + abs(v) / self.a_brake(loaded)

    def build(self, st: dict) -> dict:
        """st: x, y, heading, v (>=0), dir (+1/-1), yaw_rate, loaded. Returns the zone as a set of footprint poses."""
        loaded = bool(st["loaded"])
        v = abs(st["v"])
        if v < self.stopped:
            if self.shrink:
                rect = footprint_local(self.F, loaded, margin=self.stop_margin, lateral=self.stop_margin)
                return dict(kind="stopped", xs=np.array([st["x"]]), ys=np.array([st["y"]]),
                            hds=np.array([st["heading"]]), d=np.array([0.0]), rect=rect, length=0.0, v=v)
            v_eff = 0.0
        else:
            v_eff = v
        L = self.length(v_eff, loaded)
        rect = footprint_local(self.F, loaded, margin=0.0, lateral=self.lat)
        if not self.path_aware:
            # ablation: a bubble of the same length in every direction (no direction, no bend)
            r = footprint_local(self.F, loaded, margin=L, lateral=L)
            return dict(kind="bubble", xs=np.array([st["x"]]), ys=np.array([st["y"]]), hds=np.array([st["heading"]]),
                        d=np.array([0.0]), rect=r, length=L, v=v)
        kappa = st["yaw_rate"] / max(v_eff, 0.3) if v_eff > 0 else 0.0
        kappa = float(np.clip(kappa, -1 / 1.2, 1 / 1.2))
        xs, ys, hds, d = arc_poses(st["x"], st["y"], st["heading"], st["dir"], kappa, L, self.step)
        return dict(kind="moving", xs=xs, ys=ys, hds=hds, d=d, rect=rect, length=L, v=v, kappa=kappa)

    @staticmethod
    def dist(zone: dict, px, py) -> np.ndarray:
        """Signed distance of points to the zone (negative inside)."""
        if len(np.atleast_1d(px)) == 0:
            return np.zeros(0)
        d, _ = point_in_sweep(np.asarray(px, float), np.asarray(py, float), zone["xs"], zone["ys"], zone["hds"], zone["rect"])
        return d


def zone_polygon(zone: dict, n_every: int = 1):
    """Shapely polygon of the zone (union of swept rectangles) for drawing / area metrics."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from sim.kinematics import rect_corners
    polys = []
    for k in range(0, len(zone["xs"]), n_every):
        polys.append(Polygon(rect_corners(zone["xs"][k], zone["ys"][k], zone["hds"][k], zone["rect"])))
    if len(zone["xs"]) > 1 and (len(zone["xs"]) - 1) % n_every:
        polys.append(Polygon(rect_corners(zone["xs"][-1], zone["ys"][-1], zone["hds"][-1], zone["rect"])))
    return unary_union(polys).buffer(0.02).buffer(-0.02)
