"""Scenario sampler: danger families S1-S7 and safe families N1-N6 with all variations.

    python -m sim.sampler --n 12000 [--workers 8]      # writes data/scenarios/scenario_XXXXX.json + index.csv
    python -m sim.sampler --quick

Parameter sampling (`sample_params`) is separate from construction (`build`) so the blind-spot hunter
searches exactly the sampler's ranges: `simulate(params, cfg) -> (tracks, labels)`.
Ground truth (poses, speeds, load, stopping envelopes, visibility, t_event) comes only from these files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from hsutil import ROOT, load_config, p
from sim import world
from sim import visibility as vis
from sim.kinematics import (Path, camera_matrices, footprint_local, path_poses, point_in_sweep, sample_motion,
                            signed_dist_rect, speed_profile, stop_distance)

DANGER = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
SAFE = ["N1", "N2", "N3", "N4", "N5", "N6"]
ROUTES_BY_FAMILY = {
    "S1": ["A_up_right", "A_up_left", "A_cross_east", "A_cross_west", "A_west_up_right"],
    "S2": ["D_stage_pass", "D_to_trailer"],
    "S3": ["A_up_right", "A_up_left", "A_cross_down", "A_west_up_right", "D_stage_turn", "D_cross_to_stage",
           "D_stage_to_cross"],
    "S4": ["D_stage_pass", "D_to_trailer", "D_stage_to_cross"],
    "S5": ["D_trailer_out"],
    "S6": ["D_to_trailer"],
    "S7": ["D_stage_pass", "D_to_trailer", "D_trailer_out", "D_stage_turn", "D_stage_to_cross", "D_cross_to_stage"],
    "N1": list(world.ROUTES),
    "N2": ["A_cross_east", "A_cross_west", "D_to_trailer", "D_stage_to_cross"],
    "N3": list(world.ROUTES),
    "N4": [r for r, v in world.ROUTES.items() if v["dir"] > 0],
    "N5": list(world.ROUTES),
    "N6": ["D_to_trailer", "D_trailer_out", "D_stage_pass", "D_stage_turn", "D_cross_to_stage", "D_stage_to_cross"],
}
LIGHTS = ["bright", "dim", "backlight"]


def U(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


# ============================================================================= parameters

def sample_params(rng: np.random.Generator, cfg: dict, family: str) -> dict:
    F = cfg["forklift"]
    route = str(rng.choice(ROUTES_BY_FAMILY[family]))
    reverse = world.ROUTES[route]["dir"] < 0
    loaded = bool(rng.random() < (0.8 if family in ("S5", "S6") else 0.5))
    v_hi = F["v_rev_mps"] if reverse else F["v_fwd_mps"]
    v = U(rng, v_hi)
    pace = None
    if family == "S2":
        pace = str(rng.choice(["slow", "fast"]))
        v = U(rng, (1.0, 1.6)) if pace == "slow" else U(rng, (max(2.6, v_hi[0]), max(v_hi[1], 2.7)))
    if family == "S4":
        v = U(rng, (2.0, 3.2))
    light = str(rng.choice(LIGHTS, p=[0.5, 0.25, 0.25]))
    prm = dict(
        family=family, route=route, light=light, loaded=loaded, pace=pace,
        clothing=str(rng.choice(["hivis", "dark"], p=[0.6, 0.4])),
        clothing2=str(rng.choice(["hivis", "dark"], p=[0.6, 0.4])),
        layout_seed=int(rng.integers(0, 2**31 - 1)),
        cam_A_h=U(rng, cfg["cameras"]["height_m"]), cam_D_h=U(rng, cfg["cameras"]["height_m"]),
        v_cruise=v, v_turn=min(U(rng, F["v_turn_mps"]), v), a_acc=U(rng, F["a_accel_mps2"]),
        a_brake_empty=U(rng, F["a_brake_empty_mps2"]), load_factor=U(rng, F["load_brake_factor"]),
        load_h=U(rng, F["load_height_m"]), latency=U(rng, F["latency_s"]), reaction=U(rng, F["driver_reaction_s"]),
        radius=U(rng, F["path_radius_m"]),
        p_speed=U(rng, cfg["person"]["speed_mps"]),
        delta=U(rng, (-1.4, 0.6)),          # actor arrival at the conflict point relative to the forklift
        s_frac=float(rng.random()), lat=U(rng, (-1.0, 1.0)), side=int(rng.choice([-1, 1])),
        depth=float(rng.random()), aux=float(rng.random()), aux2=float(rng.random()),
        stack_sx=U(rng, (1.2, 2.4)), stack_sy=U(rng, (1.0, 2.0)), stack_h=U(rng, (1.4, 2.2)), stack_gap=U(rng, (0.3, 1.4)),
        gap_t=U(rng, (2.5, 6.0)), behind_t=U(rng, (0.8, 3.0)), pass_d=U(rng, (0.3, 1.2)),
        bystander=bool(rng.random() < 0.25), by_seed=int(rng.integers(0, 2**31 - 1)),
        pre_s=U(rng, (6.0, 8.0)),
    )
    return prm


# numeric search space for the hunter (same ranges as above)
SEARCH_SPACE = {
    "cam_A_h": (3.0, 8.0), "cam_D_h": (3.0, 8.0), "v_cruise": (1.0, 3.5), "v_turn": (0.8, 1.6),
    "a_acc": (0.6, 1.2), "a_brake_empty": (1.5, 3.0), "load_factor": (0.6, 0.8), "load_h": (1.0, 1.6),
    "latency": (0.2, 0.5), "reaction": (0.75, 1.5), "radius": (1.8, 3.0), "p_speed": (0.9, 1.7),
    "delta": (-1.4, 0.6), "s_frac": (0.0, 1.0), "lat": (-1.0, 1.0), "depth": (0.0, 1.0), "aux": (0.0, 1.0),
    "aux2": (0.0, 1.0), "stack_sx": (1.2, 2.4), "stack_sy": (1.0, 2.0), "stack_h": (1.4, 2.2),
    "stack_gap": (0.3, 1.4), "gap_t": (2.5, 6.0), "behind_t": (0.8, 3.0), "pass_d": (0.3, 1.2),
}


# ============================================================================= helpers

def walk(t, t_start, pts, speed, pause=None):
    """Positions along a polyline at constant speed; stationary before t_start and after the end.
    pause = (distance_along, duration) optional stop."""
    P = np.asarray(pts, float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.clip((t - t_start) * speed, 0.0, None)
    if pause is not None:
        da, dur = pause
        d = np.where(d > da, np.maximum(d - dur * speed, da), d)
    d = np.minimum(d, cum[-1])
    x = np.interp(d, cum, P[:, 0])
    y = np.interp(d, cum, P[:, 1])
    return x, y


def first_true(m):
    i = np.flatnonzero(m)
    return int(i[0]) if len(i) else None


def lead_offset(cfgF, loaded, direction):
    """Distance from the front-axle centre to the leading edge in the travel direction."""
    xr, xf, _ = footprint_local(cfgF, loaded)
    return xf if direction > 0 else -xr


def s_index(path: Path, pt) -> float:
    i = int(np.argmin(np.hypot(path.x[: path.n_main] - pt[0], path.y[: path.n_main] - pt[1])))
    return float(path.s[i])


def path_normal(path: Path, s):
    x, y, psi, _ = path.at(s)
    return np.array([x, y]), np.array([math.cos(psi), math.sin(psi)]), np.array([-math.sin(psi), math.cos(psi)])


class Reject(Exception):
    pass


# ============================================================================= build

def build(prm: dict, cfg: dict, compute_vis: bool = True, vis_cams: list | None = None) -> dict:
    F, hz = cfg["forklift"], cfg["sim"]["hz"]
    fam, rname = prm["family"], prm["route"]
    R = world.ROUTES[rname]
    seg, direction = R["seg"], R["dir"]
    lrng = np.random.default_rng(prm["layout_seed"])
    path = Path(R["wps"], prm["radius"])
    loaded = prm["loaded"]
    lo = lead_offset(F, loaded, direction)
    rect = footprint_local(F, loaded)
    extra = []

    # ---- forklift motion over the whole route
    v_start = 0.0 if rname == "D_trailer_out" else prm["v_cruise"]
    s_p, v_p = speed_profile(path, prm["v_cruise"], prm["v_turn"], prm["a_acc"], a_dec=1.0, v_start=v_start)
    stopped = fam == "N1"
    T_route = float(np.sum(np.diff(s_p) / np.maximum(0.5 * (v_p[1:] + v_p[:-1]), 1e-3)))
    t_total = T_route + 4.0
    mot = sample_motion(path, s_p, v_p, hz, 0.0, t_total, direction)
    if stopped:   # N1: parked at a point along the route for the whole scenario
        s0 = float(path.length * (0.2 + 0.6 * prm["s_frac"]))
        mot = sample_motion(path, s_p, v_p, hz, 0.0, 14.0, direction)
        x, y, psi, kap = path.at(np.full(len(mot["t"]), s0))
        hd = psi if direction > 0 else psi + math.pi
        mot.update(s=np.full(len(mot["t"]), s0), v=np.zeros(len(mot["t"])), x=x, y=y, heading=hd, psi=psi,
                   kappa=kap, yaw_rate=np.zeros(len(mot["t"])))
    t = mot["t"]

    def t_lead_at(s_c):
        """time the leading edge reaches arclength s_c"""
        reach = mot["s"] + lo
        i = first_true(reach >= s_c)
        return None if i is None else float(t[i])

    def t_trail_at(s_c):
        xr, xf, _ = rect
        trail = mot["s"] - (-xr if direction > 0 else xf)
        i = first_true(trail >= s_c)
        return None if i is None else float(t[i])

    cams_raw_pos = {k: v["pos"][:2] for k, v in world.camera_poses(np.random.default_rng(prm["layout_seed"] + 7), cfg,
                    heights={"cam_A": prm["cam_A_h"], "cam_D": prm["cam_D_h"]}).items()}
    people = []   # dicts with x, y arrays, role, clothing
    key_t = None
    L = path.length

    # ---- families
    if fam == "S1":
        corner_s = s_index(path, (0.0, world.FL_LANE_Y)) if rname in ("A_up_right", "A_up_left") else None
        if rname == "A_west_up_right":
            corner_s = s_index(path, (world.WEST_AISLE_X, world.FL_LANE_Y))
        if corner_s is not None:
            s_c = corner_s - 2.5 + 6.0 * prm["s_frac"]
            aisles = ["west", "east"] if rname != "A_west_up_right" else ["main", "far_west"]
        else:
            mouth = float(np.choose(int(prm["aux"] * 3) % 3, [-5.8, 0.0, 5.8]))
            s_c = s_index(path, (mouth, world.FL_LANE_Y)) + (prm["s_frac"] - 0.5) * 3.0
            aisles = ["west", "main", "east"]
        ais = aisles[int(prm["aux2"] * len(aisles)) % len(aisles)]
        ax0, ax1 = world.AISLES[ais]
        acx = 0.5 * (ax0 + ax1)
        hw = max(0.5 * (ax1 - ax0) - 0.5, 0.1)
        start = (acx + prm["lat"] * hw, 11.0 + 9.0 * prm["depth"])
        mouth_pt = (acx + prm["lat"] * hw * 0.6, 22.6 + 0.6 * prm["aux"])
        pc, tan, nrm = path_normal(path, s_c)
        pc = pc + nrm * 0.3 * prm["lat"]
        d = pc - np.asarray(mouth_pt)
        d /= max(np.linalg.norm(d), 1e-6)
        end = pc + d * 3.0
        pts = [start, mouth_pt, tuple(pc), tuple(end)]
        tl = t_lead_at(s_c)
        if tl is None:
            raise Reject("no lead time")
        d_arr = np.hypot(*np.diff(np.asarray(pts[:3]), axis=0).T).sum()
        t0 = tl + prm["delta"] - d_arr / prm["p_speed"]
        x, y = walk(t, t0, pts, prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam in ("S2", "S4"):
        # worker stands / works in the path ahead (back turned)
        straight = np.abs(path.kappa[: path.n_main]) < 0.02
        s_ok = path.s[: path.n_main][straight]
        s_ok = s_ok[(s_ok > 9.0) & (s_ok < L - 2.5) & (path.at(s_ok)[0] < world.LEVELLER["xmin"])]
        if len(s_ok) == 0:
            raise Reject("no straight")
        s_w = float(s_ok[int(prm["s_frac"] * (len(s_ok) - 1))])
        pc, tan, nrm = path_normal(path, s_w)
        pw = pc + nrm * 0.5 * prm["lat"]
        x = np.full(len(t), pw[0]) + 0.05 * np.sin(t * 1.3)
        y = np.full(len(t), pw[1]) + 0.05 * np.cos(t * 0.9)
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam == "S3":
        # worker stands where the rear swings out on a turn
        k = np.abs(path.kappa[: path.n_main])
        i_arc = first_true(k > 0.05)
        if i_arc is None:
            raise Reject("no turn")
        s0 = float(path.s[i_arc])
        p0, tan, nrm = path_normal(path, s0)
        turn_sign = np.sign(path.kappa[i_arc + 5])
        n_out = -nrm * turn_sign
        if direction < 0:
            raise Reject("reverse")
        back = -1.0 + 3.5 * prm["s_frac"]
        lat = 0.75 + 0.9 * prm["depth"]
        pw = p0 - tan * back + n_out * lat
        x = np.full(len(t), pw[0])
        y = np.full(len(t), pw[1])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam == "S5":
        # reversing out of the trailer with a load; worker steps out from behind a pallet stack by the lane
        sx, sy = prm["stack_sx"], prm["stack_sy"]
        x0 = 23.5 + 4.0 * prm["s_frac"]
        side = -1 if prm["aux2"] < 0.85 else 1             # south of the lane: hidden from Cam-D
        lane_edge = world.DOCK_LANE_Y + side * (0.6 + prm["stack_gap"])
        if side > 0:
            box = [x0, x0 + sx, lane_edge, lane_edge + sy, 0.0, prm["stack_h"]]
            far, near = box[3] + 0.3 + 0.8 * prm["depth"], box[2] - 0.35
        else:
            box = [x0, x0 + sx, lane_edge - sy, lane_edge, 0.0, prm["stack_h"]]
            far, near = box[2] - 0.3 - 0.8 * prm["depth"], box[3] + 0.35
        extra.append(dict(kind="hide", box=box))
        xe = box[0] - 0.45 if prm["aux"] < 0.5 else box[1] + 0.45
        start = (xe + (0.3 if xe > box[1] else -0.3) * prm["aux2"], far)
        mid = (xe, near)
        s_c = s_index(path, (xe, world.DOCK_LANE_Y))
        pc, tan, nrm = path_normal(path, s_c)
        pc = pc + nrm * 0.3 * prm["lat"]
        end = (pc[0], pc[1] - side * 2.5)
        pts = [start, mid, tuple(pc), end]
        tl = t_lead_at(s_c)
        if tl is None:
            raise Reject("no lead time")
        d_arr = np.hypot(*np.diff(np.asarray(pts[:3]), axis=0).T).sum()
        t0 = tl + prm["delta"] - d_arr / prm["p_speed"]
        x, y = walk(t, t0, pts, prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam == "S6":
        tr = world.TRAILER
        px0 = 37.0 + 6.0 * prm["depth"]
        py0 = world.DOCK_LANE_Y + 0.7 * prm["lat"]
        if prm["aux"] < 0.5:   # stationary, working
            x = np.full(len(t), px0)
            y = np.full(len(t), py0)
        else:                   # walks toward the door
            s_c = s_index(path, (px0 - 2.5, world.DOCK_LANE_Y))
            tl = t_lead_at(s_c)
            if tl is None:
                raise Reject("no lead")
            t0 = tl + prm["delta"] - 2.5 / (0.6 * prm["p_speed"])
            x, y = walk(t, t0, [(px0, py0), (px0 - 6.0, py0)], 0.6 * prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam == "S7":
        # hidden worker in or beside the path, behind a stack (DOCK) or near a rack end (AISLE)
        s_h = float(np.clip(8.0 + (L - 12.0) * prm["s_frac"], 4.0, L - 2.0))
        pc, tan, nrm = path_normal(path, s_h)
        cam = np.asarray(cams_raw_pos["cam_D"])
        side = 1 if float(nrm @ (cam - pc)) > 0 else -1     # worker on the camera side, stack between them
        lat_p = side * (0.5 + 0.6 * prm["depth"])
        ph = pc + nrm * lat_p
        if seg == "DOCK":
            # stack directly beside the worker on the camera side (axis-aligned routes -> axis-aligned stack)
            near = ph + nrm * side * 0.4
            far = near + nrm * side * prm["stack_sy"]
            a1 = ph - tan * prm["stack_sx"] / 2
            a2 = ph + tan * prm["stack_sx"] / 2
            pts_box = np.array([near + (a1 - ph), near + (a2 - ph), far + (a1 - ph), far + (a2 - ph)])
            box = [float(pts_box[:, 0].min()), float(pts_box[:, 0].max()), float(pts_box[:, 1].min()),
                   float(pts_box[:, 1].max()), 0.0, prm["stack_h"]]
            gx, gy = np.meshgrid(np.linspace(box[0], box[1], 5), np.linspace(box[2], box[3], 5))
            dmin, _ = point_in_sweep(gx.ravel(), gy.ravel(), *path_poses(path, 0.0, path.length, direction)[:3],
                                     (rect[0], rect[1], rect[2] + 0.2))
            if dmin.min() < 0:
                raise Reject("stack on path")
            extra.append(dict(kind="hide", box=box))
        step = 0.3 + 0.8 * prm["aux"]
        ps = ph - nrm * side * step
        tl = t_lead_at(s_h)
        if tl is None:
            raise Reject("no lead")
        t_step = tl + prm["delta"] - step / 0.8
        x, y = walk(t, t_step, [tuple(ph), tuple(ps)], 0.8)
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))

    elif fam == "N1":
        xr, xf, hw = rect
        pose = (mot["x"][0], mot["y"][0], mot["heading"][0])
        side = prm["side"]
        dpass = hw + 0.25 + prm["pass_d"]
        along = xr - 3.0, xf + 3.0
        local = [(along[0], side * dpass), (along[1], side * dpass)] if prm["aux"] < 0.6 else \
            [(xf + 0.25 + prm["pass_d"], -side * 4.0), (xf + 0.25 + prm["pass_d"], side * 4.0)]
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        pts = [(pose[0] + c * a - s_ * b, pose[1] + s_ * a + c * b) for a, b in local]
        t0 = 1.0 + 2.0 * prm["aux2"]
        x, y = walk(t, t0, pts, prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))
        key_t = t0 + 0.5 * np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) / prm["p_speed"]

    elif fam == "N2":
        if rname in ("A_cross_east", "A_cross_west") or (rname == "D_to_trailer" and prm["aux"] < 0.5):
            wy = 28.1 + 0.4 * prm["lat"]
            xs = (-10.0, 12.0) if seg == "AISLE" else (10.5, 22.0)
            pts = [(xs[0], wy), (xs[1], wy)] if prm["side"] > 0 else [(xs[1], wy), (xs[0], wy)]
            sm = s_index(path, (0.5 * (xs[0] + xs[1]), world.FL_LANE_Y))
        else:
            wx = 27.6 + 0.5 * prm["lat"]
            pts = [(wx, 4.0), (wx, 13.3)] if prm["side"] > 0 else [(wx, 13.3), (wx, 4.0)]
            sm = s_index(path, (24.0, 8.5))
        tl = t_lead_at(sm)
        if tl is None:
            raise Reject("no lead")
        dist = np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        t0 = tl - 0.5 * dist / prm["p_speed"] + 2.0 * (prm["aux2"] - 0.5)
        x, y = walk(t, t0, pts, prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))
        key_t = tl

    elif fam in ("N3", "N4"):
        straight = np.abs(path.kappa[: path.n_main]) < 0.02
        s_ok = path.s[: path.n_main][straight]
        s_ok = s_ok[(s_ok > 6.0) & (s_ok < L - 1.0)]
        if len(s_ok) == 0:
            raise Reject("no straight")
        s_x = float(s_ok[int(prm["s_frac"] * (len(s_ok) - 1))])
        pc, tan, nrm = path_normal(path, s_x)
        side = prm["side"]
        half = 2.8
        a, b = pc + nrm * side * half, pc - nrm * side * half
        ang = 0.35 * (prm["aux"] - 0.5)
        b = b + tan * math.tan(ang) * 2 * half
        if fam == "N3":
            tl = t_lead_at(s_x)
            if tl is None:
                raise Reject("no lead")
            # clear the lane band (half-width 1.2 m around the path centre) gap_t s before the forklift arrives
            t_clear = tl - prm["gap_t"]
            t0 = t_clear - (half + 1.2) / prm["p_speed"]
        else:
            tt = t_trail_at(s_x)
            if tt is None:
                raise Reject("no trail")
            t0 = tt + prm["behind_t"] - (half - 1.2) / prm["p_speed"]
        x, y = walk(t, t0, [tuple(a), tuple(b)], prm["p_speed"])
        people.append(dict(x=x, y=y, role="actor", clothing=prm["clothing"]))
        key_t = t0 + half / prm["p_speed"]

    elif fam == "N6":
        people.append(dict(**_far_worker(prm["by_seed"] + 1, path, rect, direction, t, seg, prm, near=True),
                           role="actor", clothing=prm["clothing"]))
        key_t = None

    if prm.get("bystander") and fam != "N1":
        people.append(dict(**_far_worker(prm["by_seed"], path, rect, direction, t, seg, prm, near=False),
                           role="bystander", clothing=prm["clothing2"]))

    # ---- layout, cameras
    layout = world.sample_layout(lrng, cfg, extra_stacks=extra)
    lay_boxes = [b for b, _ in world.all_boxes(layout)]
    cams_raw = world.camera_poses(np.random.default_rng(prm["layout_seed"] + 7), cfg,
                                  heights={"cam_A": prm["cam_A_h"], "cam_D": prm["cam_D_h"]})
    C = cfg["cameras"]
    cams = {k: camera_matrices(v, C["width_px"], C["height_px"], C["sensor_width_mm"]) for k, v in cams_raw.items()}
    base = cfg["cameras"]["base_sets"][seg]

    # ---- walkability of the people (reject trajectories through racks / stacks / walls)
    grid = vis.Grid(seg)
    walk_m = vis.walkable_mask(grid, layout)
    for pp in people:
        inside = grid.sample(walk_m, pp["x"], pp["y"], fill=False)
        if not inside.all():
            raise Reject("person not walkable")

    # ---- truth: conflicts, envelopes
    tr_react = prm["latency"] + prm["reaction"]
    a_true = prm["a_brake_empty"] * (prm["load_factor"] if loaded else 1.0)
    wet_factor = U(np.random.default_rng(prm["layout_seed"] + 3), cfg["world"]["wet_brake_factor"])
    wp = layout["wet_patch"]
    in_wet = np.zeros(len(t), bool) if wp is None else \
        (mot["x"] > wp[0]) & (mot["x"] < wp[1]) & (mot["y"] > wp[2]) & (mot["y"] < wp[3])
    a_t = np.where(in_wet, a_true * wet_factor, a_true)
    d_stop = stop_distance(mot["v"], tr_react, a_t)
    moving = mot["v"] > cfg["sim"]["moving_min_mps"]
    for pp in people:
        d_fp = signed_dist_rect(pp["x"], pp["y"], mot["x"], mot["y"], mot["heading"], rect)
        pp["d_fp"] = d_fp
        pp["conflict"] = (d_fp <= cfg["sim"]["conflict_m"]) & moving
        env = np.empty(len(t))
        for i in range(len(t)):
            xs, ys, hds, _ = path_poses(path, mot["s"][i], d_stop[i], direction)
            env[i] = point_in_sweep(np.array([pp["x"][i]]), np.array([pp["y"][i]]), xs, ys, hds, rect)[0][0]
        pp["env_d"] = env

    actor = next((pp for pp in people if pp["role"] == "actor"), None)
    is_danger = fam in DANGER
    t_event = None
    if actor is not None:
        i_ev = first_true(actor["conflict"])
        t_event = None if i_ev is None else float(t[i_ev])
    any_conf = any(pp["conflict"].any() for pp in people)
    if is_danger and t_event is None:
        raise Reject("danger without conflict")
    if not is_danger and any_conf:
        raise Reject("safe with conflict")
    if is_danger:
        key_t = t_event
    if fam == "S3":   # the conflict must be the tail, not the forks
        i = first_true(actor["conflict"])
        xr = rect[0]
        front_rect = (-0.3, rect[1], rect[2])
        d_front = signed_dist_rect(actor["x"], actor["y"], mot["x"], mot["y"], mot["heading"], front_rect)
        if (d_front[: i + 15] <= cfg["sim"]["conflict_m"]).any():
            raise Reject("S3 forks hit, not tail")
    if key_t is None:
        key_t = float(np.clip(T_route * (0.3 + 0.4 * prm["aux"]), 6.0, max(T_route - 2.0, 6.0)))

    # ---- window
    pre = prm["pre_s"]
    t_a = max(0.0, key_t - pre)
    t_b = min(t[-1], key_t + cfg["sim"]["post_s"] + (0.0 if is_danger else 3.0))
    if fam == "N1":
        t_a, t_b = 0.0, min(t[-1], 12.0)
    w = (t >= t_a - 1e-9) & (t <= t_b + 1e-9)
    if w.sum() < 40:
        raise Reject("window too short")
    tw = t[w] - t[w][0]
    t_off = float(t[w][0])

    # ---- visibility per person per camera (static occluders + forklift body + load)
    PH, VF = cfg["person"]["probe_heights_m"], cfg["person"]["visible_frac"]
    body_rect = (-F["body_rear_m"], F["body_front_m"], F["width_m"] / 2)
    load_rect = (F["body_front_m"], rect[1], F["load_width_m"] / 2)
    out_people = []
    for k, pp in enumerate(people):
        X, Y = pp["x"][w], pp["y"][w]
        vis_c = {}
        if compute_vis:
            for cname, cam in cams.items():
                if vis_cams is not None and cname not in vis_cams:
                    continue
                fr = np.zeros(len(X))
                for i in range(len(X)):
                    fl_body = (mot["x"][w][i], mot["y"][w][i], mot["heading"][w][i], body_rect, F["height_m"])
                    f1 = vis.visible_frac(cam, X[i:i + 1], Y[i:i + 1], lay_boxes, PH, fl_body)
                    if loaded and f1[0] > 0:
                        fl_load = (mot["x"][w][i], mot["y"][w][i], mot["heading"][w][i], load_rect, prm["load_h"] + 0.15)
                        f1 = np.minimum(f1, vis.visible_frac(cam, X[i:i + 1], Y[i:i + 1], lay_boxes, PH, fl_load))
                    fr[i] = f1[0]
                vis_c[cname] = np.round(fr, 2)
        vx, vy = np.gradient(X) * hz, np.gradient(Y) * hz
        out_people.append(dict(id=k, role=pp["role"], clothing=pp["clothing"],
                               x=np.round(X, 3), y=np.round(Y, 3), vx=np.round(vx, 3), vy=np.round(vy, 3),
                               vis=vis_c, d_fp=np.round(pp["d_fp"][w], 3), env_d=np.round(pp["env_d"][w], 3),
                               conflict=pp["conflict"][w].astype(int)))

    # ---- labels
    t_ev_w = None if t_event is None else t_event - t_off
    t_emerge = None
    hidden_s = None
    if actor is not None and compute_vis:
        a = out_people[[pp["role"] for pp in people].index("actor")]
        fused = np.max([a["vis"][c] for c in base], axis=0) >= VF
        i_em = None
        # emergence: first visible frame after an unseen stretch, or first visible frame
        i_em = first_true(fused)
        t_emerge = None if i_em is None else float(tw[i_em])
        if t_ev_w is not None:
            seen_before = fused[tw <= t_ev_w + 1e-9]
            hidden_s = float((~seen_before).sum() / hz)
        if fam == "S5" and (i_em is None or i_em == 0):
            # the actor must start hidden (step-out families); never-visible actors are kept (unwarnable)
            if i_em == 0:
                raise Reject("actor visible from the start")
        if fam == "S7" and t_ev_w is not None and i_em is not None and t_ev_w - tw[i_em] > 2.0:
            raise Reject("S7 actor seen too early")
    v_ev = None if t_event is None else float(np.interp(t_event, t, mot["v"]))
    a_ev = None if t_event is None else float(np.interp(t_event, t, a_t))
    req = None if t_event is None else tr_react + v_ev / a_ev
    if fam in ("S2", "S4") and t_ev_w is not None and t_ev_w < req + 1.5:
        # a visible worker ahead: the scenario must start while stopping is still physically possible
        raise Reject("visible worker too close at window start")

    # ---- render-safe ending: emergency stop so the closest gap is 0.4-0.9 m (never contact)
    render_stop = None
    if is_danger:
        render_stop = _render_ending(prm, cfg, path, mot, rect, people, direction, t, w, t_event)

    fl = dict(x=np.round(mot["x"][w], 3), y=np.round(mot["y"][w], 3), heading=np.round(mot["heading"][w], 4),
              v=np.round(mot["v"][w], 3), yaw_rate=np.round(mot["yaw_rate"][w], 4), s=np.round(mot["s"][w], 3),
              dir=direction, loaded=int(loaded), d_stop=np.round(d_stop[w], 3), a_brake=np.round(a_t[w], 3),
              rect=[round(v, 3) for v in rect])
    sc = dict(
        family=fam, cls="danger" if is_danger else "safe", segment=seg, route=rname, params=prm,
        hz=hz, t=np.round(tw, 2), t_offset=t_off,
        conditions=dict(light=prm["light"], clothing=prm["clothing"], wet=bool(layout["wet"]),
                        cam_h=round(prm["cam_A_h"] if seg == "AISLE" else prm["cam_D_h"], 2), loaded=loaded,
                        speed=round(prm["v_cruise"], 2), pace=prm["pace"], path_type=_path_type(path)),
        truth=dict(t_react=round(tr_react, 3), a_brake=round(a_true, 3), wet_factor=round(wet_factor, 3)),
        layout=layout, cameras=cams, base_cams=base, forklift=fl, people=out_people,
        labels=dict(t_event=t_ev_w, t_emerge=t_emerge, hidden_s=hidden_s, v_event=v_ev, required_lead=req,
                    conflict=bool(t_event is not None)),
        render_stop=render_stop,
    )
    _hunt_axes(sc, path)
    return sc


def _path_type(path: Path) -> str:
    return "turn" if (np.abs(path.kappa[: path.n_main]) > 0.05).any() else "straight"


def _far_worker(seed, path, rect, direction, t, seg, prm, near: bool):
    """A worker pottering about >= 3 m (N6) / >= 4 m (bystander) from anything the forklift sweeps."""
    rng = np.random.default_rng(seed)
    xs, ys, hds, _ = path_poses(path, 0.0, path.length, direction, step=0.5)
    lo, hi = world.SEGMENT_X[seg]
    fence = world.FENCES[seg][0]
    for _ in range(200):
        if near and seg == "DOCK":
            c = (rng.uniform(fence["xmin"] + 0.5, min(fence["xmax"], 31.0)), rng.uniform(fence["ymin"] + 0.5, fence["ymax"] - 0.5))
        else:
            c = (rng.uniform(lo + 0.5, hi - 0.5), rng.uniform(1.0, 28.0))
        pts = [c] + [(c[0] + rng.uniform(-1.5, 1.5), c[1] + rng.uniform(-1.5, 1.5)) for _ in range(2)]
        P = np.asarray(pts)
        d, _ = point_in_sweep(P[:, 0], P[:, 1], xs, ys, hds, rect)
        if d.min() >= (3.0 if near else 4.0):
            break
    else:
        raise Reject("no far spot")
    x, y = walk(t, float(rng.uniform(0, 4)), pts + [pts[0]], 0.5, pause=(1.0, float(rng.uniform(1, 4))))
    return dict(x=x, y=y)


def _render_ending(prm, cfg, path, mot, rect, people, direction, t, w, t_event):
    """Latest emergency-brake start (a = 4.5 m/s^2) that keeps every person >= gap from the footprint."""
    rng = np.random.default_rng(prm["layout_seed"] + 11)
    gap = U(rng, cfg["person"]["near_miss_gap_m"])
    a_em = 4.5
    idx = np.flatnonzero(w)
    idx = idx[t[idx] <= t_event + 1e-9]
    best = None
    for i in idx[::-1]:
        v0 = mot["v"][i]
        tau = np.clip(t[i:] - t[i], 0, None)
        t_stop = v0 / a_em
        tt = np.minimum(tau, t_stop)
        s = mot["s"][i] + v0 * tt - 0.5 * a_em * tt ** 2
        x, y, psi, _ = path.at(s)
        hd = psi if direction > 0 else psi + math.pi
        ok = True
        for pp in people:
            d = signed_dist_rect(pp["x"][i:], pp["y"][i:], x, y, hd, rect)
            if d.min() < gap:
                ok = False
                break
        if ok:
            best = int(i - np.flatnonzero(w)[0])
            break
    return None if best is None else dict(i_brake=best, a=a_em, gap=round(gap, 2))


def _hunt_axes(sc, path):
    """Archive axes for MAP-Elites: emergence angle (deg between person heading and forklift travel at the conflict)
    and distance from the nearest occluder edge to the path."""
    lab = sc["labels"]
    act = next((pp for pp in sc["people"] if pp["role"] == "actor"), None)
    if act is None or lab["t_event"] is None:
        sc["hunt_axes"] = None
        return
    i = int(round(lab["t_event"] * sc["hz"]))
    i = min(i, len(act["x"]) - 1)
    j = max(i - 5, 0)
    vx, vy = act["x"][i] - act["x"][j], act["y"][i] - act["y"][j]
    fl = sc["forklift"]
    tv = np.array([math.cos(fl["heading"][i]), math.sin(fl["heading"][i])]) * fl["dir"]
    if math.hypot(vx, vy) < 0.05:
        ang = 90.0
    else:
        ang = math.degrees(math.acos(np.clip((vx * tv[0] + vy * tv[1]) / math.hypot(vx, vy), -1, 1)))
    edges = world.occluder_edges(sc["layout"])
    ie = int(round(lab["t_emerge"] * sc["hz"])) if lab["t_emerge"] is not None else i
    ie = min(ie, len(act["x"]) - 1)
    q = np.array([act["x"][ie], act["y"][ie]])
    e = edges[np.argmin(np.hypot(*(edges - q).T))]
    dpath = float(np.min(np.hypot(path.x[: path.n_main] - e[0], path.y[: path.n_main] - e[1])))
    sc["hunt_axes"] = dict(emerge_angle_deg=round(ang, 1), occluder_to_path_m=round(dpath, 2))


# ============================================================================= public API

def simulate(prm: dict, cfg: dict, compute_vis: bool = True, vis_cams: list | None = None):
    sc = build(prm, cfg, compute_vis, vis_cams)
    return sc, sc["labels"]


def family_for(idx: int, cfg: dict) -> str:
    fams = list(cfg["sim"]["families"])
    w = np.array([cfg["sim"]["families"][f] for f in fams], float)
    w /= w.sum()
    rng = np.random.default_rng([cfg["seed"], idx, 1])
    return str(rng.choice(fams, p=w))


def sample_one(idx: int, cfg: dict, family: str | None = None, max_tries: int = 80) -> dict:
    fam = family or family_for(idx, cfg)
    last = None
    for k in range(max_tries):
        rng = np.random.default_rng([cfg["seed"], idx, k])
        prm = sample_params(rng, cfg, fam)
        try:
            sc = build(prm, cfg)
            sc["id"] = idx
            sc["tries"] = k + 1
            sc["split"] = split_of(idx, cfg)
            return sc
        except Reject as e:
            last = str(e)
            continue
    raise RuntimeError(f"scenario {idx} ({fam}): no valid sample after {max_tries} tries (last: {last})")


def split_of(idx: int, cfg: dict) -> str:
    h = int(hashlib.sha1(f"{cfg['seed']}-{idx}".encode()).hexdigest()[:8], 16) / 2**32
    sp = cfg["eval"]["splits"]
    return "train" if h < sp["train"] else ("val" if h < sp["train"] + sp["val"] else "test")


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def scen_path(idx: int):
    return ROOT / "data" / "scenarios" / f"scenario_{idx:05d}.json"


def load_scenario(idx: int) -> dict:
    return json.loads(scen_path(idx).read_text())


def _work(args):
    idx, cfg = args
    f = scen_path(idx)
    if f.exists():
        sc = json.loads(f.read_text())
    else:
        try:
            sc = sample_one(idx, cfg)
        except RuntimeError as e:
            print("skip", e)
            return None
        f.write_text(json.dumps(to_jsonable(sc), separators=(",", ":")))
    return summary_row(sc)


def summary_row(sc: dict) -> dict:
    L, C = sc["labels"], sc["conditions"]
    return dict(id=sc["id"], family=sc["family"], cls=sc["cls"], segment=sc["segment"], route=sc["route"],
                split=sc["split"], light=C["light"], clothing=C["clothing"], wet=int(C["wet"]), cam_h=C["cam_h"],
                loaded=int(C["loaded"]), speed=C["speed"], path_type=C["path_type"],
                t_event=L["t_event"], t_emerge=L["t_emerge"], hidden_s=L["hidden_s"], required_lead=L["required_lead"],
                n_frames=len(sc["t"]), tries=sc.get("tries", 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    n = cfg["sim"]["n_quick"] if a.quick else (a.n or cfg["sim"]["n_scenarios"])
    p("data/scenarios/x").parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = list(range(a.start, a.start + n))
    with Pool(a.workers) as pool:
        rows = [r for r in pool.imap_unordered(_work, [(i, cfg) for i in ids], chunksize=4) if r is not None]
    rows.sort(key=lambda r: r["id"])
    idx_f = p("data/scenarios/index.csv")
    old = {}
    if idx_f.exists():
        with open(idx_f) as fh:
            old = {int(r["id"]): r for r in csv.DictReader(fh)}
    for r in rows:
        old[r["id"]] = r
    with open(idx_f, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for k in sorted(old):
            wr.writerow(old[k])
    print(f"{len(rows)} scenarios in {time.time() - t0:.1f} s ({a.workers} workers) -> {idx_f}")


if __name__ == "__main__":
    main()
