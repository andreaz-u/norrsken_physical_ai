"""Ground-plane projection and a causal constant-velocity Kalman filter (metres)."""
from __future__ import annotations

import numpy as np

from sim import kinematics as K


def bottom_centre_to_ground(cam: dict, boxes_xyxy: np.ndarray, k1: float = 0.0):
    """Feet point (bbox bottom-centre) -> ground (x, y). Optional radial undistortion (k1)."""
    Km, R, C = K.cam_mats(cam)
    b = np.asarray(boxes_xyxy, float).reshape(-1, 4)
    u = (b[:, 0] + b[:, 2]) / 2
    v = b[:, 3]
    if k1:
        u, v = undistort_points(u, v, Km, k1)
    return K.ground_from_pixel(Km, R, C, u, v)


def undistort_points(u, v, Km, k1, iters=5):
    cx, cy, f = Km[0, 2], Km[1, 2], Km[0, 0]
    xd, yd = (u - cx) / f, (v - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        x = xd / (1 + k1 * r2)
        y = yd / (1 + k1 * r2)
    return x * f + cx, y * f + cy


def homography_to_ground(H: np.ndarray, u, v):
    pts = np.stack([u, v, np.ones_like(u)], -1) @ H.T
    return pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]


class CVKalman:
    """State [x, y, vx, vy]. Causal: each update only uses past + current measurement."""

    def __init__(self, dt: float, q_accel: float = 2.0, r_pos: float = 0.15):
        self.dt = dt
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * q_accel**2
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.R = np.eye(2) * r_pos**2
        self.x = None
        self.P = None

    def step(self, z):
        """Predict one dt and (if z is finite) update. Returns state copy or None before init."""
        if self.x is None:
            if z is None or not np.all(np.isfinite(z)):
                return None
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.R[0, 0], self.R[1, 1], 4.0, 4.0])
            return self.x.copy()
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if z is not None and np.all(np.isfinite(z)):
            y = np.asarray(z) - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            Kg = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + Kg @ y
            self.P = (np.eye(4) - Kg @ self.H) @ self.P
        return self.x.copy()


def filter_series(x, y, dt, q_accel=2.0, r_pos=0.15, max_coast_s=1.0):
    """Run the causal KF over a series with NaN gaps.

    Returns arrays (T,4) of [x,y,vx,vy] (NaN where no estimate) and age (s since first measurement).
    Estimates continue through gaps up to max_coast_s, then the track is dropped.
    """
    T = len(x)
    out = np.full((T, 4), np.nan)
    age = np.full(T, np.nan)
    kf = CVKalman(dt, q_accel, r_pos)
    last_meas = None
    first = None
    for i in range(T):
        z = (x[i], y[i]) if np.isfinite(x[i]) and np.isfinite(y[i]) else None
        if kf.x is not None and z is None and last_meas is not None and (i - last_meas) * dt > max_coast_s:
            kf = CVKalman(dt, q_accel, r_pos)
            last_meas = None
            first = None
            continue
        s = kf.step(z)
        if z is not None:
            last_meas = i
            if first is None:
                first = i
        if s is not None:
            out[i] = s
            age[i] = (i - first) * dt
    return out, age
