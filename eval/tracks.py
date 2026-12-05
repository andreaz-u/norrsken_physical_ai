"""Observed tracks for the scenario pool: ground truth gated by camera visibility, plus calibrated perception noise.

People: observed when the fused (or per-camera, if fusion is off) visibility >= visible_frac and not dropped;
AR(1) position noise, latency, ID switches, track breaks after gaps (each break is a "lost track" event used by
the verified-empty rule), phantom detections ("detector glitch"). Forklift: AR(1) position / heading noise,
latency, causal least-squares speed / yaw-rate estimate, load flag from video with flips + debounce.
Noise parameters come from configs/noise_calibrated.yaml (per light x clothing) when it exists.
"""
from __future__ import annotations

import math

import numpy as np

from sim import world

_LEGS = None


def lane_legs(end_clear: float = 3.2):
    """Straight lane legs of the site map (from the forklift routes), shortened near corners."""
    global _LEGS
    if _LEGS is None:
        legs = []
        for R in world.ROUTES.values():
            w = np.asarray(R["wps"], float)
            for k in range(len(w) - 1):
                a, b = w[k], w[k + 1]
                L = float(np.linalg.norm(b - a))
                if L < 2 * end_clear + 1.0:
                    continue
                u = (b - a) / L
                ca = end_clear if k > 0 else 0.0
                cb = end_clear if k < len(w) - 2 else 0.0
                legs.append((a + u * ca, b - u * cb, u))
        _LEGS = legs
    return _LEGS


def map_match(x: float, y: float, h_motion: float, max_d: float = 0.8, max_ang_deg: float = 25.0):
    """Lane direction (sign matching h_motion) if (x, y) lies on a straight lane leg and the motion is along it."""
    best = None
    q = np.array([x, y])
    for a, b, u in lane_legs():
        t = float((q - a) @ u)
        if t < 0 or t > float((b - a) @ u):
            continue
        d = abs(float(u[0] * (q - a)[1] - u[1] * (q - a)[0]))
        if d <= max_d:
            ang = math.atan2(u[1], u[0])
            for cand in (ang, ang + math.pi):
                dd = abs((h_motion - cand + math.pi) % (2 * math.pi) - math.pi)
                if dd <= math.radians(max_ang_deg) and (best is None or d < best[1]):
                    best = (cand, d)
    return None if best is None else best[0]


def noise_params(cfg: dict, light: str, clothing: str) -> dict:
    n = dict(cfg["noise"])
    cal = cfg.get("noise_calibrated")
    if cal:
        n.update(cal.get("default", {}))
        n.update(cal.get("by_cond", {}).get(f"{light}|{clothing}", {}))
    n.setdefault("ghost_per_min", 0.3)
    return n


def ar1(rng, n, sigma, rho=0.7):
    e = rng.normal(0, sigma * math.sqrt(1 - rho * rho), n)
    out = np.empty(n)
    acc = rng.normal(0, sigma)
    for i in range(n):
        acc = rho * acc + e[i]
        out[i] = acc
    return out


def _slope(t, v):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) < 2:
        return 0.0
    tm = t - t.mean()
    den = (tm * tm).sum()
    return float((tm * (v - v.mean())).sum() / den) if den > 0 else 0.0


class ForkliftNoise:
    """Pre-drawn noise realisation; estimate() works on any (open- or closed-loop) true trajectory history."""

    def __init__(self, n_frames: int, cfg: dict, rng, light: str, loaded_true: int, hz: float | None = None):
        nz = noise_params(cfg, light, "hivis")
        self.dx = ar1(rng, n_frames + 50, nz["fl_pos_sigma_m"], 0.8)
        self.dy = ar1(rng, n_frames + 50, nz["fl_pos_sigma_m"], 0.8)
        self.dh = ar1(rng, n_frames + 50, math.radians(nz["fl_heading_sigma_deg"]), 0.8)
        self.sig = nz["fl_pos_sigma_m"]
        self.hz = hz or cfg["sim"]["hz"]
        self.lat = int(round(nz.get("latency_frames", 1) * self.hz / 10.0))
        flips = rng.random(n_frames + 50) < nz["load_flip"]
        self.load_obs = np.where(flips, 1 - loaded_true, loaded_true)
        self.win = max(3, int(round(0.8 * self.hz)))    # 0.8 s least-squares window

    def estimate(self, hist_x, hist_y, hist_h, i: int) -> dict:
        """Tracker on the noisy floor point (constant-velocity Kalman filter, called once per frame in order).
        Heading = direction of motion when moving (fork-forward vs reversing decided against the measured box
        heading), else the measured box heading; yaw rate = least-squares slope of the heading over 1 s with a
        dead zone; load flag = majority of the video flag over 0.4 s."""
        j = max(i - self.lat, 0)
        z = np.array([hist_x[j] + self.dx[j], hist_y[j] + self.dy[j]])
        if not hasattr(self, "kf"):
            self.kf = _CV(z, self.hz, r=max(self.sig, 0.05))
            self.hh, self.last_dir = [], 1
        else:
            self.kf.step(z)
        x, y, vx, vy = self.kf.s
        sp = math.hypot(vx, vy)
        # stationarity: net movement of the measured point over 1.5 s below 0.35 m -> stopped (noise is not motion)
        if not hasattr(self, "zs"):
            self.zs = []
        self.zs.append(z)
        k15 = int(round(1.5 * self.hz))
        if len(self.zs) > k15 // 2:
            zz = np.asarray(self.zs[-k15:])
            half = len(zz) // 2
            net = float(np.hypot(*(zz[half:].mean(0) - zz[:half].mean(0))))
            if net < max(0.35, 1.5 * self.sig) * (len(zz) / k15) and sp < 0.8:
                sp, vx, vy = 0.0, 0.0, 0.0
        lo_h = max(j - int(round(0.4 * self.hz)), 0)
        mh = np.asarray(hist_h)[lo_h:j + 1] + self.dh[lo_h:j + 1]
        h_meas = math.atan2(np.sin(mh).mean(), np.cos(mh).mean())
        moving = sp > 0.3
        snapped = False
        if not hasattr(self, "hraw"):
            self.hraw = []
        n = int(round(1.0 * self.hz))
        if sp > 0.5:
            mdir = math.atan2(vy, vx)
            self.hraw.append(mdir)
            hr = np.unwrap(np.asarray(self.hraw[-n:]))
            yaw_raw = _slope(np.arange(len(hr)) / self.hz, hr) if len(hr) >= 4 else 0.0
            lane = map_match(x, y, mdir) if abs(yaw_raw) < 0.2 else None   # not turning: travel is along the lane
            if lane is not None:
                mdir, snapped = lane, True
            fwd = math.cos(mdir - h_meas) >= 0
            h = mdir if fwd else mdir + math.pi
            self.last_dir = 1 if fwd else -1
        else:
            self.hraw = []
            h = h_meas
        h = float(hist_h[j] + ((h - hist_h[j] + math.pi) % (2 * math.pi) - math.pi))   # branch continuity only
        self.hh.append(h)
        yr = 0.0
        if sp > 0.5 and not snapped and len(self.hh) >= max(4, n // 2):
            hs = np.unwrap(np.asarray(self.hh[-n:]))
            yr = _slope(np.arange(len(hs)) / self.hz, hs)
            if abs(yr) < 0.1:
                yr = 0.0
        lo2 = max(j - int(round(0.4 * self.hz)), 0)
        loaded = int(np.mean(self.load_obs[lo2:j + 1]) >= 0.5)
        return dict(x=float(x), y=float(y), heading=h, v=sp if moving else 0.0, dir=self.last_dir,
                    yaw_rate=yr if moving else 0.0, loaded=loaded)


class _CV:
    """2-D constant-velocity Kalman filter (state x, y, vx, vy)."""

    def __init__(self, z, hz, r=0.2, q_acc=1.2):
        self.dt = 1.0 / hz
        self.s = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([r * r, r * r, 4.0, 4.0])
        dt = self.dt
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.Q = G @ G.T * q_acc ** 2
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
        self.R = np.eye(2) * r * r

    def step(self, z):
        self.s = self.F @ self.s
        self.P = self.F @ self.P @ self.F.T + self.Q
        if z is None or not np.all(np.isfinite(z)):
            return
        y = z - self.H @ self.s
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


def person_tracks(sc: dict, cfg: dict, rng, cams: list[str] | None = None, fusion: bool = True,
                  vis_override: dict | None = None) -> tuple[list[dict], list]:
    """Returns (tracks, lost_events). Track: tid, gt (person id or -1 ghost), f (frame idx), x, y, conf."""
    hz = sc["hz"]
    T = len(sc["t"])
    cams = cams or sc["base_cams"]
    frac = cfg["person"]["visible_frac"]
    tracks, lost = [], []
    tid = 0
    groups = [cams] if fusion else [[c] for c in cams]
    for pp in sc["people"]:
        nz = noise_params(cfg, sc["conditions"]["light"], pp["clothing"])
        for grp in groups:
            visd = vis_override.get(pp["id"]) if vis_override else None
            vf = np.max([np.asarray(pp["vis"][c]) for c in grp], 0) if visd is None else visd
            obs = (vf >= frac) & (rng.random(T) >= nz["dropout"])
            lat = int(round(nz.get("latency_frames", 1) * hz / 10.0))
            ex = ar1(rng, T, nz["pos_sigma_m"])
            ey = ar1(rng, T, nz["pos_sigma_m"])
            X = np.asarray(pp["x"]) + ex
            Y = np.asarray(pp["y"]) + ey
            # latency: what is reported at frame i was measured at i - lat
            obs_l = np.zeros(T, bool)
            obs_l[lat:] = obs[: T - lat] if lat > 0 else obs
            Xl = np.concatenate([np.full(lat, np.nan), X[: T - lat]]) if lat > 0 else X
            Yl = np.concatenate([np.full(lat, np.nan), Y[: T - lat]]) if lat > 0 else Y
            fr = np.flatnonzero(obs_l)
            if len(fr) == 0:
                continue
            # split into tracks at gaps > 5 frames (track lost) and at random ID switches
            sw = rng.random(len(fr)) < nz["id_switch_per_s"] / hz
            gap = int(round(5 * hz / 10.0))
            starts = [0] + [k for k in range(1, len(fr)) if fr[k] - fr[k - 1] > gap or sw[k]]
            ends = starts[1:] + [len(fr)]
            for a, b in zip(starts, ends):
                f = fr[a:b]
                conf = np.clip(0.45 + 0.5 * vf[np.maximum(f - lat, 0)] + rng.normal(0, 0.08, len(f)), 0.05, 1.0)
                tracks.append(dict(tid=tid, gt=pp["id"], f=f, x=Xl[f], y=Yl[f], conf=conf))
                tid += 1
                if f[-1] < T - 1 and (b == len(fr) or fr[b] - f[-1] > gap):
                    lost.append((float(Xl[f[-1]]), float(Yl[f[-1]]), float(f[-1] / hz), len(f), float(conf.mean())))
    # phantom detections near the forklift
    nzd = noise_params(cfg, sc["conditions"]["light"], "hivis")
    n_g = rng.poisson(nzd["ghost_per_min"] * T / hz / 60.0)
    fl = sc["forklift"]
    for _ in range(n_g):
        i0 = int(rng.integers(0, T))
        L = int(rng.integers(2, 9))
        f = np.arange(i0, min(i0 + L, T))
        r, a = rng.uniform(1.5, 10.0), rng.uniform(0, 2 * math.pi)
        gx, gy = fl["x"][i0] + r * math.cos(a), fl["y"][i0] + r * math.sin(a)
        gc = rng.uniform(0.2, 0.55, len(f))
        tracks.append(dict(tid=tid, gt=-1, f=f, x=gx + rng.normal(0, 0.1, len(f)), y=gy + rng.normal(0, 0.1, len(f)),
                           conf=gc))
        if f[-1] < T - 1:
            lost.append((float(gx), float(gy), float(f[-1] / hz), len(f), float(gc.mean())))
        tid += 1
    return tracks, lost


def tracks_at(tracks: list[dict], i: int, hz: float, win: int | None = None) -> list[dict]:
    """Active tracks at frame i with causal velocity (least squares over the last 0.5 s of observations) and age."""
    win = win or max(3, int(round(0.5 * hz)))
    out = []
    for tr in tracks:
        f = tr["f"]
        k = np.searchsorted(f, i, side="right") - 1
        if k < 0 or f[k] != i:
            continue
        lo = max(k - win + 1, 0)
        tt = f[lo:k + 1] / hz
        vx, vy = _slope(tt, tr["x"][lo:k + 1]), _slope(tt, tr["y"][lo:k + 1])
        out.append(dict(tid=tr["tid"], gt=tr["gt"], x=float(tr["x"][k]), y=float(tr["y"][k]), vx=vx, vy=vy,
                        age=k + 1, conf=float(tr["conf"][k])))
    return out


def edge_distance(layout: dict, x, y) -> np.ndarray:
    e = world.occluder_edges(layout)
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    return np.min(np.hypot(x[:, None] - e[None, :, 0], y[:, None] - e[None, :, 1]), 1)


class ObservedForklift:
    """Forklift state from per-frame floor points measured in video (NaN = not detected): least-squares position /
    velocity over 0.8 s, heading = direction of motion (the travel direction picks fork-forward vs reversing from
    the site map's lane direction), yaw rate from the heading series, load flag from video (majority over 0.4 s)."""

    def __init__(self, obs: np.ndarray, load_obs: np.ndarray, hz: float, lane_heading: float, lane_dir: int,
                 bias=(0.0, 0.0)):
        self.o = np.asarray(obs, float) - np.asarray(bias, float)
        self.load = np.asarray(load_obs, int)
        self.hz = hz
        self.win = max(3, int(round(0.8 * hz)))
        self.h = lane_heading
        self.d = lane_dir
        self.hist = []

    def estimate(self, i: int) -> dict:
        lo = max(0, i - self.win + 1)
        idx = np.arange(lo, i + 1)
        ok = np.isfinite(self.o[idx, 0])
        if ok.sum() >= 2:
            tt = idx[ok] / self.hz
            mx, my = self.o[idx[ok], 0], self.o[idx[ok], 1]
            vx, vy = _slope(tt, mx), _slope(tt, my)
            x = float(mx.mean() + vx * (i / self.hz - tt.mean()))
            y = float(my.mean() + vy * (i / self.hz - tt.mean()))
        elif ok.sum() == 1:
            x, y = float(self.o[idx[ok], 0][0]), float(self.o[idx[ok], 1][0])
            vx = vy = 0.0
        else:
            last = self.hist[-1] if self.hist else dict(x=np.nan, y=np.nan)
            x, y, vx, vy = last["x"], last["y"], 0.0, 0.0
        sp = math.hypot(vx, vy)
        moving = sp > 0.3
        snapped = False
        if moving:
            mdir = math.atan2(vy, vx)
            lane = map_match(x, y, mdir) if np.isfinite(x) else None
            if lane is not None:
                mdir, snapped = lane, True
            # travel direction vs the lane's fork direction decides forward / reverse
            fwd = math.cos(mdir - self.h) * self.d >= -0.2 if not self.hist else \
                math.cos(mdir - self.hist[-1]["heading"]) >= 0
            self.h = mdir if fwd else mdir + math.pi
            dirv = 1 if fwd else -1
        else:
            dirv = self.hist[-1]["dir"] if self.hist else self.d
        yr = 0.0
        if len(self.hist) >= int(0.6 * self.hz) and not snapped:
            h0 = self.hist[-int(0.6 * self.hz)]["heading"]
            dh = (self.h - h0 + math.pi) % (2 * math.pi) - math.pi
            yr = dh / 0.6 if moving and abs(dh / 0.6) > 0.08 else 0.0
        lo2 = max(0, i - int(round(0.4 * self.hz)))
        st = dict(x=x, y=y, heading=float(self.h), v=sp if moving else 0.0, dir=dirv, yaw_rate=yr,
                  loaded=int(self.load[lo2:i + 1].mean() >= 0.5))
        self.hist.append(st)
        return st
