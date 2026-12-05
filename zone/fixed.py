"""B: a constant-size zone that moves with the forklift (fixed length ahead in the travel direction, straight,
no speed / load / turn dependence, no shrink)."""
from __future__ import annotations

import numpy as np

from sim.kinematics import footprint_local, signed_dist_rect


class FixedZone:
    def __init__(self, cfg: dict, length: float | None = None):
        self.F = cfg["forklift"]
        self.L = cfg["zone"]["fixed"]["default_length_m"] if length is None else length
        self.lat = cfg["zone"]["lateral_margin_m"]

    def build(self, st: dict) -> dict:
        xr, xf, hw = footprint_local(self.F, bool(st["loaded"]), lateral=self.lat)
        d = st["dir"] if abs(st["v"]) > 0.15 else 1
        rect = (xr, xf + self.L, hw) if d > 0 else (xr - self.L, xf, hw)
        return dict(kind="fixed", xs=np.array([st["x"]]), ys=np.array([st["y"]]), hds=np.array([st["heading"]]),
                    d=np.array([0.0]), rect=rect, length=self.L)

    @staticmethod
    def dist(zone, px, py):
        return signed_dist_rect(np.asarray(px, float), np.asarray(py, float), zone["xs"][0], zone["ys"][0],
                                zone["hds"][0], zone["rect"])
