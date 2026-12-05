"""Forklift kinematics, footprints, swept envelopes and the pinhole camera model (pure numpy).

Rear-wheel steering: the front (drive) axle has no lateral slip, so its centre follows the path and the body is
rigidly attached to it. In a turn the counterweight end swings OUT of the front track: tail swing falls out of the
geometry, it is not added by hand.
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------- paths

class Path:
    """Dense arclength-parameterised path of the front-axle centre (0.05 m samples)."""

    def __init__(self, wps, radius: float, ds: float = 0.05, extend_m: float = 30.0):
        P = np.asarray(wps, float)
        xs, ys = [], []
        cur = P[0]
        for i in range(1, len(P) - 1):
            a, b, c = P[i - 1], P[i], P[i + 1]
            u = (b - a) / np.linalg.norm(b - a)
            w = (c - b) / np.linalg.norm(c - b)
            turn = math.atan2(u[0] * w[1] - u[1] * w[0], float(u @ w))
            L = abs(radius * math.tan(turn / 2))
            L = min(L, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
            r_eff = L / max(abs(math.tan(turn / 2)), 1e-9)
            p0 = b - u * L
            self._line(xs, ys, cur, p0, ds)
            # arc from p0 tangent u to p1 tangent w
            sgn = 1.0 if turn > 0 else -1.0
            n = np.array([-u[1], u[0]]) * sgn
            ctr = p0 + n * r_eff
            a0 = math.atan2(p0[1] - ctr[1], p0[0] - ctr[0])
            m = max(int(abs(turn) * r_eff / ds), 2)
            for k in range(1, m + 1):
                ang = a0 + sgn * abs(turn) * k / m
                xs.append(ctr[0] + r_eff * math.cos(ang))
                ys.append(ctr[1] + r_eff * math.sin(ang))
            cur = np.array([xs[-1], ys[-1]])
        self._line(xs, ys, cur, P[-1], ds)
        self.n_main = len(xs)
        # straight extension beyond the end so stopping envelopes past the route end are defined
        end = np.array([xs[-1], ys[-1]])
        d = end - np.array([xs[-2], ys[-2]])
        d = d / np.linalg.norm(d)
        self._line(xs, ys, end, end + d * extend_m, ds)
        x, y = np.asarray(xs), np.asarray(ys)
        seg = np.hypot(np.diff(x), np.diff(y))
        keep = np.concatenate([[True], seg > 1e-6])
        x, y = x[keep], y[keep]
        self.x, self.y = x, y
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        self.psi = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        self.kappa = np.gradient(self.psi) / np.maximum(np.gradient(self.s), 1e-9)
        self.length = float(self.s[self.n_main - 1])

    @staticmethod
    def _line(xs, ys, p0, p1, ds):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        m = max(int(L / ds), 1)
        for k in range(1, m + 1):
            q = p0 + (p1 - p0) * k / m
            xs.append(q[0])
            ys.append(q[1])

    def at(self, s):
        s = np.clip(np.asarray(s, float), 0.0, self.s[-1])
        return (np.interp(s, self.s, self.x), np.interp(s, self.s, self.y),
                np.interp(s, self.s, self.psi), np.interp(s, self.s, self.kappa))


def speed_profile(path: Path, v_cruise: float, v_turn: float, a_acc: float, a_dec: float,
                  v_start: float = 0.0, stop_at_end: bool = True, s_stop: float | None = None) -> tuple:
    """Speed over arclength with acceleration / planned-deceleration limits. Returns (s, v)."""
    s = path.s[: path.n_main] if stop_at_end else path.s
    if s_stop is not None:
        s = s[s <= s_stop + 1e-9]
    k = np.abs(np.interp(s, path.s, path.kappa))
    vlim = np.where(k > 0.05, v_turn, v_cruise)
    # spread the turn limit a little ahead / behind (driver slows before the corner)
    vlim = np.minimum.reduce([vlim, np.roll(vlim, 20), np.roll(vlim, -20)]) if len(vlim) > 40 else vlim
    v = vlim.copy()
    v[0] = min(v_start, vlim[0]) if v_start > 0 else 0.0
    ds = np.diff(s)
    for i in range(len(s) - 1):
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * a_acc * ds[i]))
    if stop_at_end or s_stop is not None:
        v[-1] = 0.0
    for i in range(len(s) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_dec * ds[i]))
    return s, v


def time_param(s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """t(s) for a speed profile (handles start from rest)."""
    ds = np.diff(s)
    vm = 0.5 * (v[1:] + v[:-1])
    dt = ds / np.maximum(vm, 1e-3)
    return np.concatenate([[0.0], np.cumsum(dt)])


def sample_motion(path: Path, s_prof, v_prof, hz: float, t0: float, t_total: float, direction: int,
                  wait_before: float = 0.0, waits: list | None = None):
    """Sample the forklift at `hz` from time 0 to t_total. Motion starts at t0 + wait_before.
    `waits`: optional [(s_at, duration)] stops along the way. Returns dict of arrays."""
    tp = time_param(s_prof, v_prof)
    T = int(round(t_total * hz)) + 1
    t = np.arange(T) / hz
    tau = t - t0 - wait_before
    if waits:
        # insert stationary pauses: shift the time axis after each stop point
        for s_at, dur in sorted(waits):
            t_at = float(np.interp(s_at, s_prof, tp))
            tau = np.where(tau > t_at, np.maximum(tau - dur, t_at), tau)
    tau = np.clip(tau, 0.0, tp[-1])
    s = np.interp(tau, tp, s_prof)
    v = np.interp(tau, tp, v_prof)
    # exact zero speed while paused or before start / after end
    v = np.where((t < t0 + wait_before) | (tau >= tp[-1]), 0.0, v)
    if waits:
        ds = np.gradient(s) * hz
        v = np.where(np.abs(ds) < 1e-6, 0.0, v)
    x, y, psi, kap = path.at(s)
    heading = psi if direction > 0 else psi + math.pi
    yaw_rate = np.gradient(np.unwrap(heading)) * hz
    return dict(t=t, s=s, v=v, x=x, y=y, heading=np.unwrap(heading), psi=psi, kappa=kap, yaw_rate=yaw_rate,
                dir=np.full(T, direction, int))


# ----------------------------------------------------------------------------- footprint

def footprint_local(fl: dict, loaded: bool, margin: float = 0.0, lateral: float = 0.0) -> tuple:
    """(x_rear, x_front, half_width) in the vehicle frame (x along the forks)."""
    front = fl["body_front_m"] + fl["fork_len_m"]
    if loaded:
        front = max(front, fl["body_front_m"] + fl["load_len_m"] + fl["load_overhang_m"])
    hw = max(fl["width_m"], fl["load_width_m"] if loaded else 0.0) / 2
    return (-fl["body_rear_m"] - margin, front + margin, hw + lateral)


def rect_corners(x, y, heading, rect) -> np.ndarray:
    """(...,4,2) world corners of a vehicle-frame rectangle."""
    xr, xf, hw = rect
    loc = np.array([[xr, -hw], [xf, -hw], [xf, hw], [xr, hw]])
    c, s = np.cos(heading)[..., None], np.sin(heading)[..., None]
    X = np.asarray(x)[..., None] + c * loc[:, 0] - s * loc[:, 1]
    Y = np.asarray(y)[..., None] + s * loc[:, 0] + c * loc[:, 1]
    return np.stack([X, Y], -1)


def to_local(px, py, x, y, heading):
    dx, dy = np.asarray(px) - x, np.asarray(py) - y
    c, s = np.cos(heading), np.sin(heading)
    return c * dx + s * dy, -s * dx + c * dy


def signed_dist_rect(px, py, x, y, heading, rect) -> np.ndarray:
    """Signed distance from points to oriented rectangles (negative inside). Broadcasts."""
    lx, ly = to_local(px, py, x, y, heading)
    xr, xf, hw = rect
    cx, hx = (xr + xf) / 2, (xf - xr) / 2
    qx, qy = np.abs(lx - cx) - hx, np.abs(ly) - hw
    out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return out + inside


# ----------------------------------------------------------------------------- envelopes

def stop_distance(v, t_react, a_brake):
    v = np.abs(np.asarray(v, float))
    return v * t_react + v ** 2 / (2 * a_brake)


def arc_poses(x, y, heading, direction, kappa, length, step=0.25):
    """Poses along a constant-curvature arc of the front-axle centre, in the travel direction.
    kappa is signed curvature of the *travel* path (yaw_rate / signed speed)."""
    n = max(int(math.ceil(max(length, 0.0) / step)), 0) + 1
    d = np.linspace(0.0, max(length, 0.0), n)
    psi0 = heading if direction > 0 else heading + math.pi
    if abs(kappa) < 1e-4:
        xs = x + d * math.cos(psi0)
        ys = y + d * math.sin(psi0)
        psi = np.full(n, psi0)
    else:
        psi = psi0 + kappa * d
        xs = x + (np.sin(psi) - math.sin(psi0)) / kappa
        ys = y - (np.cos(psi) - math.cos(psi0)) / kappa
    hd = psi if direction > 0 else psi - math.pi
    return xs, ys, hd, d


def path_poses(path: Path, s0: float, length: float, direction: int, step=0.25):
    """Poses along the true path from s0 for `length` metres."""
    n = max(int(math.ceil(max(length, 0.0) / step)), 0) + 1
    d = np.linspace(0.0, max(length, 0.0), n)
    x, y, psi, _ = path.at(s0 + d)
    hd = psi if direction > 0 else psi + math.pi
    return x, y, hd, d


def point_in_sweep(px, py, xs, ys, hds, rect) -> tuple:
    """Min signed distance of each point (P,) to the union of rectangles at poses (K,). Returns (dmin, k_argmin)."""
    px, py = np.atleast_1d(px)[:, None], np.atleast_1d(py)[:, None]
    d = signed_dist_rect(px, py, xs[None], ys[None], hds[None], rect)
    k = np.argmin(d, 1)
    return d[np.arange(len(k)), k], k


# ----------------------------------------------------------------------------- cameras

def look_at(pos, target) -> np.ndarray:
    """World->camera rotation, rows = right, down, forward (OpenCV)."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = target - pos
    f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def intrinsics(focal_mm, sensor_w_mm, w, h) -> np.ndarray:
    fx = focal_mm / sensor_w_mm * w
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])


def camera_matrices(cam: dict, w: int, h: int, sensor_w_mm: float) -> dict:
    K = intrinsics(cam["focal_mm"], sensor_w_mm, w, h)
    R = look_at(cam["pos"], cam["target"])
    out = dict(cam)
    out.update(K=K.round(5).tolist(), R_world_to_cam=R.round(7).tolist(), width_px=w, height_px=h,
               sensor_width_mm=sensor_w_mm)
    return out


def cam_mats(cam: dict):
    return np.asarray(cam["K"]), np.asarray(cam["R_world_to_cam"]), np.asarray(cam["pos"], float)


def project(K, R, C, P):
    pc = (np.asarray(P, float) - C) @ R.T
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[..., 0] / z + K[0, 2]
        v = K[1, 1] * pc[..., 1] / z + K[1, 2]
    return u, v, z


def ground_from_pixel(K, R, C, u, v, z_plane: float = 0.0):
    u, v = np.asarray(u, float), np.asarray(v, float)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d_w = d_cam @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z_plane - C[2]) / d_w[..., 2]
    X = np.where(s > 0, C[0] + s * d_w[..., 0], np.nan)
    Y = np.where(s > 0, C[1] + s * d_w[..., 1], np.nan)
    return X, Y


# ----------------------------------------------------------------------------- rendered-camera lens (added by the render workstream)

def distort_px(K, k1: float, u, v):
    """Pinhole pixel -> pixel in the rendered (CCTV, slight barrel) image: x_d = x_u (1 + k1 r_u^2), focal-normalised,
    principal point = K[0,2], K[1,2]. k1 per clip is in data/renders/<preset>/<cam>/<id>/camera.json."""
    K = np.asarray(K, float)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    x, y = (np.asarray(u, float) - cx) / f, (np.asarray(v, float) - cy) / f
    r2 = x * x + y * y
    return x * (1 + k1 * r2) * f + cx, y * (1 + k1 * r2) * f + cy


def undistort_px(K, k1: float, u, v, iters: int = 10):
    """Inverse of distort_px (fixed-point): rendered-image pixel -> pinhole pixel (then use ground_from_pixel)."""
    K = np.asarray(K, float)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    xd, yd = (np.asarray(u, float) - cx) / f, (np.asarray(v, float) - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        x, y = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    return x * f + cx, y * f + cy
