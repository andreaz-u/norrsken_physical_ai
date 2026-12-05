"""A: the fixed fence. Painted areas around the intersection and the dock. The forklift slows whenever it and any
person are inside the same fenced area; a proximity STOP fires when a person is within `stop_radius` of it."""
from __future__ import annotations

import numpy as np

from sim import world
from sim.kinematics import footprint_local, signed_dist_rect


class Fence:
    def __init__(self, cfg: dict, seg: str, stop_radius: float | None = None):
        self.F = cfg["forklift"]
        self.rects = world.FENCES[seg]
        self.r = cfg["zone"]["fence"]["default_stop_radius_m"] if stop_radius is None else stop_radius

    def which(self, x, y) -> np.ndarray:
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        out = np.full(x.shape, -1)
        for k, r in enumerate(self.rects):
            out = np.where((out < 0) & world.in_rect(x, y, r), k, out)
        return out

    def decide(self, st: dict, px, py) -> tuple[str, np.ndarray]:
        """Returns (mode, per-person cause code: 2 stop / 1 slow / 0 none)."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        if len(px) == 0:
            return "FULL", np.zeros(0, int)
        rect = footprint_local(self.F, bool(st["loaded"]))
        d = signed_dist_rect(px, py, st["x"], st["y"], st["heading"], rect)
        fk = self.which(st["x"], st["y"])[0]
        pk = self.which(px, py)
        moving = abs(st["v"]) > 0.15
        stop = (d <= self.r) & moving
        slow = (fk >= 0) & (pk == fk)
        code = np.where(stop, 2, np.where(slow, 1, 0))
        return ("STOP" if stop.any() else ("SLOW" if slow.any() else "FULL")), code
