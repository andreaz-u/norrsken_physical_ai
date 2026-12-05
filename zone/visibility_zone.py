"""V: the visibility-aware zone ("the zone knows what it can't see").

Floor cells no camera sees are computed from camera geometry. Only *possibly occupied* unseen space counts
(verified-empty rule: reachable unseen from a source or from where a track was lost). From it we take the
walking distance D (around racks and stacks) to every floor cell. Along the forklift's predicted path, a speed v
is safe if no point the forklift would sweep before stopping, d(v) = v t_r + v^2/2a + margin, lies within
min(v_walk * t_stop(v), 1 m) walking distance of possibly-occupied unseen space (unseen space in the zone or one
step beside it; a person farther away is seen before they reach the path, which is the entry predictor's job). The speed cap is the largest such v;
if the forklift is faster, SLOW to the cap ("CAN'T SEE · SLOWING").
"""
from __future__ import annotations

import numpy as np

from sim import visibility as vis
from sim.kinematics import arc_poses, rect_corners


class VisibilityField:
    """Per scenario + camera set: static unseen space, possibly-occupied space and walking distance to it."""

    def __init__(self, sc: dict, cfg: dict, cams: list[str] | None = None, verified_empty: bool = True,
                 grid_res: float | None = None):
        self.cfg = cfg
        self.grid = vis.Grid(sc["segment"], grid_res or cfg["world"]["grid_m"])
        cam_d = [sc["cameras"][c] for c in (cams or sc["base_cams"])]
        P = cfg["person"]
        self.walk = vis.walkable_mask(self.grid, sc["layout"])
        self.seen = vis.seen_map(self.grid, cam_d, sc["layout"], P["probe_heights_m"], P["visible_frac"])
        self.unseen = (~self.seen) & self.walk
        self.sources = vis.source_mask(self.grid, self.walk)
        self.verified_empty = verified_empty
        self.occ0 = vis.possibly_occupied(self.unseen, self.walk, self.sources, None, verified_empty)
        self.max_m = 6.0
        self.D_unseen = vis.reach_distance(self.unseen, self.walk, self.grid.res, 2.0)
        self.D0 = vis.reach_distance(self.occ0, self.walk, self.grid.res, self.max_m)
        self._cache_key = None
        self._D = self.D0
        self.occ = self.occ0

    def update(self, t: float, lost_events: list) -> None:
        """lost_events: [(x, y, t_lost)]; recompute only when the set of active seeds changes."""
        if not self.verified_empty:
            return
        Z = self.cfg["zone"]
        # a track lost in open view is a detector dropout; only a track lost within one step of unseen space
        # means someone may have walked behind something
        act = tuple((round(x, 1), round(y, 1), round(tl, 1)) for x, y, tl in lost_events
                    if 0 <= t - tl <= Z["lost_track_memory_s"] and self.D_unseen_at(x, y) <= 1.0)
        # seeds grow with time; recompute every 0.5 s while any seed is active
        key = (act, round(t * 2) / 2 if act else None)
        if key == self._cache_key:
            return
        self._cache_key = key
        if not act:
            self._D, self.occ = self.D0, self.occ0
            return
        seeds = vis.lost_track_seeds(self.grid, list(act), t, Z["v_walk_max_mps"], Z["lost_track_memory_s"])
        occ_s = vis.possibly_occupied(self.unseen, self.walk, np.zeros_like(self.walk), seeds, True)
        self.occ = self.occ0 | occ_s
        Ds = vis.reach_distance(occ_s, self.walk, self.grid.res, self.max_m)
        self._D = np.minimum(self.D0, Ds)

    def D_unseen_at(self, x, y) -> float:
        return float(self.grid.sample(self.D_unseen, np.array([x]), np.array([y]), fill=np.inf)[0])

    def D_at(self, x, y):
        return self.grid.sample(self._D, x, y, fill=np.inf)

    def occ_at(self, x, y):
        return self.grid.sample(self.occ, x, y, fill=False)


class VisibilityZone:
    def __init__(self, cfg: dict, pzone):
        Z = cfg["zone"]
        self.P = pzone
        self.v_walk = Z["v_walk_max_mps"]
        self.reach_max = Z["unseen_reach_max_m"]
        self.vgrid = np.array(Z["v_cap_grid_mps"], float)
        self.tol = 0.15

    def evaluate(self, st: dict, field: VisibilityField) -> dict:
        loaded = bool(st["loaded"])
        v = abs(st["v"])
        Lmax = self.P.length(self.vgrid[-1], loaded)
        if abs(st["v"]) < self.P.stopped:
            # stopped: the cap only matters once moving; evaluate along the heading in the travel direction
            kappa = 0.0
        else:
            kappa = float(np.clip(st["yaw_rate"] / max(v, 0.3), -1 / 1.2, 1 / 1.2))
        xs, ys, hds, d = arc_poses(st["x"], st["y"], st["heading"], st["dir"], kappa, Lmax, 0.25)
        rect = self.P.build(dict(st, v=max(v, 0.5)))["rect"]
        cs = rect_corners(xs, ys, hds, rect)                     # (K,4,2)
        # new ground: the leading edge (3 points across); the rear corners only matter when turning (tail swing)
        if st["dir"] > 0:
            a_, b_ = cs[:, 1], cs[:, 2]
            r_ = cs[:, [0, 3]]
        else:
            a_, b_ = cs[:, 0], cs[:, 3]
            r_ = cs[:, [1, 2]]
        lead = np.stack([a_, 0.5 * (a_ + b_), b_], 1)
        pts = np.concatenate([lead, r_], 1) if abs(kappa) > 0.05 else lead
        Dk = field.D_at(pts[..., 0], pts[..., 1]).min(1)          # walking distance to possibly occupied
        unseen_k = field.occ_at(pts[..., 0], pts[..., 1]).any(1)
        caps_ok = []
        for vc in self.vgrid:
            dv = self.P.length(vc, loaded)
            rv = min(self.v_walk * self.P.t_stop(vc, loaded), self.reach_max)
            caps_ok.append(not np.any(Dk[d <= dv] <= rv))
        caps_ok = np.array(caps_ok)
        if caps_ok.all():                       # no unseen space reachable at any speed: no cap
            return dict(v_cap=np.inf, slow=False, unseen_in_zone=False, unseen_d=[], hatched_from=None)
        v_cap = float(self.vgrid[caps_ok].max()) if caps_ok.any() else float(self.vgrid[0])
        # monotone: if a lower speed is unsafe, everything above it is unsafe too
        if not caps_ok.all():
            first_bad = int(np.argmin(caps_ok))
            v_cap = float(self.vgrid[first_bad - 1]) if first_bad > 0 else float(self.vgrid[0])
        L_now = self.P.length(v, loaded)
        in_zone = d <= L_now
        r_now = min(self.v_walk * self.P.t_stop(v, loaded), self.reach_max)
        return dict(v_cap=v_cap, slow=v > v_cap + self.tol, unseen_in_zone=bool((unseen_k & in_zone).any()),
                    unseen_d=d[unseen_k & in_zone].tolist()[:1], hatched_from=float(d[(Dk <= r_now) & in_zone].min())
                    if ((Dk <= r_now) & in_zone).any() else None)
