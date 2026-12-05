"""Warehouse floor plan shared by the Python simulator and the Blender builder.

World frame: x east, y north, z up, metres, floor z = 0 everywhere (the leveller brings the trailer floor to
building-floor height). One building, one continuous forklift route:

    rack aisle (x = 0, northbound) -> aisle intersection with blind corners at the rack ends (y = 22)
    -> cross-aisle (y ~ 24.6, eastbound) -> staging area with pallet stacks (x 10..29)
    -> dock door + leveller (x 29.5..32, y 14.5..17.5) -> trailer interior (x 32..45.6)

Segments evaluated separately: AISLE (x < 9.8) and DOCK (x >= 9.8).

Static occluders are axis-aligned boxes [xmin, xmax, ymin, ymax, zmin, zmax] with a tag.
Everything here is deterministic except `sample_layout`, which draws per-scenario stacks and camera heights.
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------- fixed geometry
BUILDING = dict(xmin=-11.0, xmax=32.0, ymin=0.0, ymax=29.0)   # y < 0: the warehouse continues (open, a source)
GRID_BOUNDS = dict(xmin=-11.0, xmax=46.0, ymin=0.0, ymax=29.0)
WALL_T = 0.3
CROSS_AISLE_Y = (22.0, 27.2)
WALKWAY = dict(xmin=-11.0, xmax=29.0, ymin=27.4, ymax=28.8)   # marked pedestrian walkway along the north wall
DOCK_WALKWAY = dict(xmin=26.0, xmax=29.2, ymin=3.0, ymax=13.6)  # marked walkway beside the dock (south of the door)
FL_LANE_Y = 24.6                                               # cross-aisle forklift lane centre
MAIN_AISLE_X = 0.0
WEST_AISLE_X = -5.8
DOOR = dict(ymin=14.5, ymax=17.5, x=32.0, height=3.2)
LEVELLER = dict(xmin=29.5, xmax=32.0, ymin=14.5, ymax=17.5)
TRAILER = dict(xmin=32.0, xmax=45.6, ymin=14.76, ymax=17.24, height=2.7, wall=0.06)
DOCK_LANE_Y = 16.0
PERSON_DOOR = dict(x=14.0, y=29.0)                              # personnel door in the north wall (a source)

# rack rows: double-deep back-to-back rows, ends at y = 22 (the blind corners)
RACK_Y = (2.0, 22.0)
RACK_ROWS = {
    "rack_WW": (-9.8, -7.6),
    "rack_W": (-4.0, -1.8),
    "rack_E": (1.8, 4.0),
    "rack_EE": (7.6, 9.8),
}
AISLES = {"far_west": (-11.0, -9.8), "west": (-7.6, -4.0), "main": (-1.8, 1.8), "east": (4.0, 7.6)}

SEGMENT_X = {"AISLE": (-11.0, 9.8), "DOCK": (9.8, 46.0)}

# fixed-fence areas for strategy A (painted lines on the floor)
FENCES = {
    "AISLE": [dict(xmin=-4.0, xmax=4.0, ymin=18.0, ymax=27.2)],          # intersection fence
    "DOCK": [dict(xmin=12.0, xmax=45.6, ymin=10.0, ymax=22.0)],          # staging + dock + trailer fence
}


def segment_of_x(x: float) -> str:
    return "AISLE" if x < SEGMENT_X["AISLE"][1] else "DOCK"


def static_boxes_fixed(rack_h: float) -> list[tuple[list[float], str]]:
    """Racks, building walls (with the dock-door opening), leveller lip and the trailer shell."""
    b = []
    for name, (x0, x1) in RACK_ROWS.items():
        b.append(([x0, x1, RACK_Y[0], RACK_Y[1], 0.0, rack_h], name))
    B, t = BUILDING, WALL_T
    H = 9.0  # wall height
    b.append(([B["xmin"] - t, B["xmin"], B["ymin"], B["ymax"], 0, H], "wall_W"))
    b.append(([B["xmin"] - t, B["xmax"] + t, B["ymax"], B["ymax"] + t, 0, H], "wall_N"))
    # east wall with the door opening (lintel above the door)
    b.append(([B["xmax"], B["xmax"] + t, B["ymin"], DOOR["ymin"], 0, H], "wall_E_s"))
    b.append(([B["xmax"], B["xmax"] + t, DOOR["ymax"], B["ymax"], 0, H], "wall_E_n"))
    b.append(([B["xmax"], B["xmax"] + t, DOOR["ymin"], DOOR["ymax"], DOOR["height"], H], "wall_E_lintel"))
    T = TRAILER
    w = T["wall"]
    b.append(([T["xmin"], T["xmax"], T["ymin"] - w, T["ymin"], 0, T["height"]], "trailer_wall_s"))
    b.append(([T["xmin"], T["xmax"], T["ymax"], T["ymax"] + w, 0, T["height"]], "trailer_wall_n"))
    b.append(([T["xmax"], T["xmax"] + w, T["ymin"] - w, T["ymax"] + w, 0, T["height"]], "trailer_front"))
    b.append(([T["xmin"], T["xmax"] + w, T["ymin"] - w, T["ymax"] + w, T["height"], T["height"] + 0.08], "trailer_roof"))
    return b


def blocked_footprints(boxes: list[tuple[list[float], str]]) -> list[list[float]]:
    """Floor rectangles people and forklifts cannot walk through (anything starting at floor level)."""
    return [bx[:4] for bx, tag in boxes if bx[4] <= 0.05 and not tag.startswith("trailer_roof")]


# ----------------------------------------------------------------------------- forklift routes
# Waypoints of the front-axle centre. A corner at an intermediate waypoint is filleted with the route radius.
# direction +1: forks point along travel; -1: reversing (forks point against travel).
ROUTES = {
    # AISLE segment
    "A_up_right":   dict(seg="AISLE", wps=[(0, 3), (0, FL_LANE_Y), (12, FL_LANE_Y)], dir=1),
    "A_up_left":    dict(seg="AISLE", wps=[(0, 3), (0, FL_LANE_Y), (-9.4, FL_LANE_Y)], dir=1),
    "A_cross_east": dict(seg="AISLE", wps=[(-9.4, FL_LANE_Y), (12, FL_LANE_Y)], dir=1),
    "A_cross_west": dict(seg="AISLE", wps=[(12, FL_LANE_Y), (-9.4, FL_LANE_Y)], dir=1),
    "A_cross_down": dict(seg="AISLE", wps=[(-9.4, FL_LANE_Y), (0, FL_LANE_Y), (0, 4)], dir=1),
    "A_west_up_right": dict(seg="AISLE", wps=[(WEST_AISLE_X, 3), (WEST_AISLE_X, FL_LANE_Y), (12, FL_LANE_Y)], dir=1),
    "A_main_reverse": dict(seg="AISLE", wps=[(0, 20.5), (0, 6)], dir=-1),
    # DOCK segment
    "D_to_trailer": dict(seg="DOCK", wps=[(11, FL_LANE_Y), (21, FL_LANE_Y), (21, DOCK_LANE_Y), (42.5, DOCK_LANE_Y)], dir=1),
    "D_trailer_out": dict(seg="DOCK", wps=[(42.5, DOCK_LANE_Y), (21, DOCK_LANE_Y)], dir=-1),
    "D_stage_pass": dict(seg="DOCK", wps=[(11, DOCK_LANE_Y), (29.0, DOCK_LANE_Y)], dir=1),
    "D_stage_turn": dict(seg="DOCK", wps=[(11, 8.0), (21, 8.0), (21, 21.0)], dir=1),
    "D_cross_to_stage": dict(seg="DOCK", wps=[(11, FL_LANE_Y), (17, FL_LANE_Y), (17, 4.0)], dir=1),
    "D_stage_to_cross": dict(seg="DOCK", wps=[(24, 5.0), (24, FL_LANE_Y), (11, FL_LANE_Y)], dir=1),
}

# corridors kept free of staging stacks (forklift routes in the DOCK segment)
DOCK_KEEP_FREE = [
    dict(xmin=9.8, xmax=32.0, ymin=22.6, ymax=27.2),     # cross-aisle
    dict(xmin=19.0, xmax=23.2, ymin=13.6, ymax=27.2),    # D_to_trailer leg down
    dict(xmin=9.8, xmax=32.0, ymin=13.8, ymax=18.2),     # dock lane
    dict(xmin=9.8, xmax=23.2, ymin=6.0, ymax=10.0),      # stage-turn leg
    dict(xmin=15.0, xmax=19.0, ymin=3.0, ymax=27.2),     # cross-to-stage leg
    dict(xmin=22.0, xmax=26.0, ymin=3.0, ymax=27.2),     # stage-to-cross leg
    dict(**DOCK_WALKWAY),
]


# ----------------------------------------------------------------------------- cameras
def _cam(name, pos, target, focal_mm):
    return dict(name=name, pos=[float(v) for v in pos], target=[float(v) for v in target], focal_mm=float(focal_mm))


def camera_poses(rng: np.random.Generator, cfg: dict, heights: dict | None = None) -> dict:
    """Cam-A (aisle intersection), Cam-D (dock), candidates Cam-2 (rack-end corner), Cam-DF (dock door frame),
    Cam-T (trailer interior). Heights are sampled within the spec range unless given."""
    lo, hi = cfg["cameras"]["height_m"]
    fl = cfg["cameras"]["focal_mm"]
    h = heights or {}
    hA = h.get("cam_A", float(rng.uniform(lo, hi)))
    hD = h.get("cam_D", float(rng.uniform(lo, hi)))
    f = float(rng.uniform(*fl))
    cams = {
        "cam_A": _cam("cam_A", (2.6, 28.6, hA), (-0.3, 15.0, 0.0), f),
        "cam_X": _cam("cam_X", (-10.6, 27.2, hA), (4.0, 24.0, 0.0), f),
        "cam_D": _cam("cam_D", (30.6, 28.5, hD), (17.5, 12.0, 0.0), f),
        "cam_2": _cam("cam_2", (-2.9, 22.4, 7.8), (-5.8, 12.0, 0.0), 2.6),
        "cam_DF": _cam("cam_DF", (31.6, 18.6, 3.1), (20.0, 12.0, 0.0), 2.6),
        "cam_T": _cam("cam_T", (45.3, 16.0, 2.45), (33.0, 16.0, 0.6), 2.8),
    }
    return cams


# ----------------------------------------------------------------------------- per-scenario layout
def _overlaps(r, rects, pad=0.0):
    for q in rects:
        if r[0] < q["xmax"] + pad and r[1] > q["xmin"] - pad and r[2] < q["ymax"] + pad and r[3] > q["ymin"] - pad:
            return True
    return False


def sample_layout(rng: np.random.Generator, cfg: dict, extra_stacks: list | None = None) -> dict:
    """Static scene for one scenario: rack height, staging stacks, camera heights."""
    W = cfg["world"]
    rack_h = float(rng.uniform(*W["rack_height_m"]))
    stacks = list(extra_stacks or [])
    n = int(rng.integers(W["n_staging_stacks"][0], W["n_staging_stacks"][1] + 1))
    tries = 0
    while len([s for s in stacks if s.get("kind") == "staging"]) < n and tries < 200:
        tries += 1
        sx, sy = rng.uniform(*W["stack_size_m"]), rng.uniform(*W["stack_size_m"])
        x0, y0 = rng.uniform(10.5, 29.0 - sx), rng.uniform(1.0, 21.5 - sy)
        r = [x0, x0 + sx, y0, y0 + sy]
        if _overlaps(r, DOCK_KEEP_FREE, 0.3) or _overlaps(r, [dict(xmin=s["box"][0], xmax=s["box"][1],
                                                                ymin=s["box"][2], ymax=s["box"][3]) for s in stacks], 0.8):
            continue
        stacks.append(dict(kind="staging", box=[*r, 0.0, float(rng.uniform(*W["stack_height_m"]))]))
    # a few pallets inside the trailer (front end), they occlude the deep trailer
    tr = TRAILER
    if rng.random() < 0.7:
        d = float(rng.uniform(1.2, 3.6))
        stacks.append(dict(kind="trailer_load", box=[tr["xmax"] - d, tr["xmax"] - 0.05, tr["ymin"] + 0.05,
                                                     tr["ymax"] - 0.05, 0.0, float(rng.uniform(1.2, 2.2))]))
    wet = bool(rng.random() < W["wet_floor_prob"])
    return dict(rack_h=rack_h, stacks=stacks, wet=wet,
                wet_patch=[27.0, 32.0, 13.5, 18.5] if wet else None)


def all_boxes(layout: dict) -> list[tuple[list[float], str]]:
    b = static_boxes_fixed(layout["rack_h"])
    for i, s in enumerate(layout["stacks"]):
        b.append((list(s["box"]), f"stack_{s['kind']}_{i}"))
    return b


def occluder_edges(layout: dict) -> np.ndarray:
    """(M,2) floor points at the vertical edges of opaque occluders (rack ends, stack corners, door jambs)."""
    pts = []
    for bx, tag in all_boxes(layout):
        if tag.startswith("wall_W") or tag.startswith("wall_N") or tag.startswith("trailer_roof"):
            continue
        x0, x1, y0, y1 = bx[:4]
        pts += [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
    return np.asarray(pts, float)


def in_rect(x, y, r: dict) -> np.ndarray:
    return (x >= r["xmin"]) & (x <= r["xmax"]) & (y >= r["ymin"]) & (y <= r["ymax"])


def fence_rects(seg: str) -> list[dict]:
    return FENCES[seg]


def walkway_rects() -> list[dict]:
    return [WALKWAY, DOCK_WALKWAY]


def deg(a):
    return math.degrees(a)
