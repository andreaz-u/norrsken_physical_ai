"""Floor visibility, person visibility and "possibly occupied" unseen space.

* 2.5-D line of sight: segment camera -> probe point against axis-aligned occluder boxes plus the forklift as an
  oriented box. A floor cell / person is *seen* by a camera when >= visible_frac of the body probe points
  (feet, hip, chest, head) are inside the image and unoccluded. Camera sets are fused by taking the max.
* Unseen space that matters ("verified empty", false-alarm control 8): an unseen floor cell is *possibly
  occupied* only if a person could have walked into it without being seen: it is connected through unseen,
  walkable cells to a source (the open warehouse beyond the map edge, a personnel door) or to the place where
  a track was lost recently. Unseen pockets that were watched empty stay verified empty.
* Reach: walking distance (around racks and stacks, 8-connected grid) from possibly-occupied space.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from sim import world
from sim.kinematics import cam_mats, project


class Grid:
    def __init__(self, seg: str, res: float = 0.25):
        b = world.GRID_BOUNDS           # one grid for the whole building (cameras form one system)
        self.x0, self.x1 = b["xmin"], b["xmax"]
        self.y0, self.y1 = b["ymin"], b["ymax"]
        self.res = res
        self.nx = int(round((self.x1 - self.x0) / res))
        self.ny = int(round((self.y1 - self.y0) / res))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * res
        self.X, self.Y = np.meshgrid(xs, ys)          # (ny, nx)
        self.seg = seg

    def idx(self, x, y):
        i = np.floor((np.asarray(y) - self.y0) / self.res).astype(int)
        j = np.floor((np.asarray(x) - self.x0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)
        return np.clip(i, 0, self.ny - 1), np.clip(j, 0, self.nx - 1), ok

    def sample(self, arr, x, y, fill=0):
        i, j, ok = self.idx(x, y)
        return np.where(ok, arr[i, j], fill)


# ----------------------------------------------------------------------------- line of sight

def _slab(C, P, boxes, t_hi=0.98):
    """C (3,), P (N,3), boxes (M,6) -> (N,) bool blocked."""
    N = P.shape[0]
    if len(boxes) == 0:
        return np.zeros(N, bool)
    B = np.asarray(boxes, float)[None]           # (1,M,6)
    d = (P - C)[:, None, :]                       # (N,1,3)
    t0 = np.zeros((N, B.shape[1]))
    t1 = np.full((N, B.shape[1]), t_hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        for ax in range(3):
            lo, hi = B[..., 2 * ax], B[..., 2 * ax + 1]
            dd = d[..., ax]
            ta, tb = (lo - C[ax]) / dd, (hi - C[ax]) / dd
            tmin, tmax = np.minimum(ta, tb), np.maximum(ta, tb)
            par = np.abs(dd) < 1e-12
            inside = (C[ax] >= lo) & (C[ax] <= hi)
            tmin = np.where(par, np.where(inside, -np.inf, np.inf), tmin)
            tmax = np.where(par, np.where(inside, np.inf, -np.inf), tmax)
            t0 = np.maximum(t0, tmin)
            t1 = np.minimum(t1, tmax)
    return np.any(t0 < t1, axis=1)


def _oriented_block(C, P, fx, fy, fh, rect, height):
    """Blocked by the forklift box (oriented, yaw fh, vehicle-frame rect, height)."""
    c, s = np.cos(fh), np.sin(fh)
    def loc(Q):
        dx, dy = Q[..., 0] - fx, Q[..., 1] - fy
        return np.stack([c * dx + s * dy, -s * dx + c * dy, Q[..., 2]], -1)
    xr, xf, hw = rect
    return _slab(loc(C[None])[0], loc(P), [[xr, xf, -hw, hw, 0.0, height]])


def in_frame(cam, P, margin=0.0):
    K, R, C = cam_mats(cam)
    u, v, z = project(K, R, C, P)
    W, H = cam["width_px"], cam["height_px"]
    return (z > 0.3) & (u >= -margin) & (u < W + margin) & (v >= -margin) & (v < H + margin)


def visible_frac(cam, px, py, boxes, probe_h, fl=None) -> np.ndarray:
    """Fraction of probe points seen, for points (N,). fl = (x, y, heading, rect, height) or None."""
    _, _, C = cam_mats(cam)
    px, py = np.asarray(px, float), np.asarray(py, float)
    cnt = np.zeros(px.shape)
    for h in probe_h:
        P = np.stack([px, py, np.full(px.shape, h)], -1)
        ok = in_frame(cam, P)
        blk = np.zeros(px.shape, bool)
        if ok.any():
            blk[ok] = _slab(C, P[ok], boxes)
            if fl is not None:
                sub = ok & ~blk
                if sub.any():
                    blk[sub] = _oriented_block(C, P[sub], *fl)
        cnt += ok & ~blk
    return cnt / len(probe_h)


# ----------------------------------------------------------------------------- floor maps

def walkable_mask(grid: Grid, layout: dict) -> np.ndarray:
    m = np.zeros((grid.ny, grid.nx), bool)
    B = world.BUILDING
    m |= (grid.X > B["xmin"]) & (grid.X < B["xmax"]) & (grid.Y > B["ymin"] - 1) & (grid.Y < B["ymax"])
    T = world.TRAILER
    m |= (grid.X >= T["xmin"]) & (grid.X < T["xmax"]) & (grid.Y > T["ymin"]) & (grid.Y < T["ymax"])
    for r in world.blocked_footprints(world.all_boxes(layout)):
        m &= ~((grid.X > r[0]) & (grid.X < r[1]) & (grid.Y > r[2]) & (grid.Y < r[3]))
    return m


def source_mask(grid: Grid, walk: np.ndarray) -> np.ndarray:
    """Where unseen people can come from: the open south edge (warehouse continues) and the personnel door."""
    s = np.zeros_like(walk)
    s[0, :] = True
    pd = world.PERSON_DOOR
    s |= (np.abs(grid.X - pd["x"]) < 0.8) & (grid.Y > pd["y"] - 0.5)
    return s & walk


def seen_map(grid: Grid, cams: list[dict], layout: dict, probe_h, frac: float, fl=None, mask=None) -> np.ndarray:
    """(ny,nx) bool: a person standing in the cell is seen by at least one camera."""
    boxes = [b for b, _ in world.all_boxes(layout)]
    sel = np.ones((grid.ny, grid.nx), bool) if mask is None else mask
    out = np.zeros((grid.ny, grid.nx), bool)
    best = np.zeros(int(sel.sum()))
    for cam in cams:
        best = np.maximum(best, visible_frac(cam, grid.X[sel], grid.Y[sel], boxes, probe_h, fl))
    out[sel] = best >= frac
    return out


def forklift_shadow(grid: Grid, cams: list[dict], layout: dict, probe_h, frac, fl, static_seen, radius=14.0):
    """Cells seen in the static map but hidden behind the forklift at this pose."""
    near = static_seen & (np.hypot(grid.X - fl[0], grid.Y - fl[1]) < radius)
    if not near.any():
        return np.zeros_like(static_seen)
    best = np.zeros(int(near.sum()))
    xs, ys = grid.X[near], grid.Y[near]
    for cam in cams:
        _, _, C = cam_mats(cam)
        cnt = np.zeros(len(xs))
        for h in probe_h:
            P = np.stack([xs, ys, np.full(len(xs), h)], -1)
            ok = in_frame(cam, P)
            blk = np.zeros(len(xs), bool)
            if ok.any():
                blk[ok] = _oriented_block(C, P[ok], *fl)
            cnt += ok & ~blk
        # static occlusion already passed (cell is statically seen); approximate the per-probe AND
        best = np.maximum(best, cnt / len(probe_h))
    sh = np.zeros_like(static_seen)
    sh[near] = best < frac
    return sh


_K8 = np.ones((3, 3), bool)


def possibly_occupied(unseen: np.ndarray, walk: np.ndarray, sources: np.ndarray, seeds: np.ndarray | None,
                      verified_empty: bool = True) -> np.ndarray:
    """Unseen, walkable cells a hidden person could be in."""
    U = unseen & walk
    if not verified_empty:
        return U
    s = sources & U
    if seeds is not None:
        s = s | (seeds & U)
    if not s.any():
        return np.zeros_like(U)
    lab, n = ndimage.label(U, structure=_K8)
    keep = np.unique(lab[s])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def reach_distance(occ: np.ndarray, walk: np.ndarray, res: float, max_m: float = 5.0) -> np.ndarray:
    """Approximate walking distance (m) from possibly-occupied cells over walkable cells; inf beyond max_m."""
    D = np.full(occ.shape, np.inf)
    D[occ] = 0.0
    front = occ.copy()
    reached = occ.copy()
    k = 0
    while front.any() and (k + 1) * res <= max_m:
        k += 1
        grow = ndimage.binary_dilation(front, structure=_K8) & walk & ~reached
        D[grow] = k * res
        reached |= grow
        front = grow
    return D


def lost_track_seeds(grid: Grid, events: list[tuple[float, float, float]], t: float, v_walk: float,
                     memory_s: float) -> np.ndarray | None:
    """Discs where a track disappeared (x, y, t_lost): a person may be anywhere within v_walk * elapsed."""
    if not events:
        return None
    m = np.zeros((grid.ny, grid.nx), bool)
    for x, y, tl in events:
        el = t - tl
        if 0 <= el <= memory_s:
            r = min(0.5 + v_walk * el, 4.0)
            m |= np.hypot(grid.X - x, grid.Y - y) <= r
    return m
