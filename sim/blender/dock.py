"""Dock door, leveller, seals, trailer interior and trailer load (runs inside Blender).

Everything that the simulator treats as an occluder (trailer walls/roof/front, east wall + lintel) is built at
exactly sim.world's boxes. Extra detail stays inside those boxes or flush with surfaces.
"""
from __future__ import annotations

import math

from sim import world
from sim.blender import materials as M
from sim.blender.geom import Batch, box, collection, plane, spot, text
from sim.blender.racks import PALLET_H, goods, pallet

# closed dock doors on the east wall (y centre); 9.5 m (seen by cam_D) and 25.5 m (end of the cross-aisle, seen
# by cam_X / cam_A) open in the backlight preset. Openings only show the yard outside (nobody is there).
SIDE_DOORS = [5.0, 9.5, 21.5, 25.5]
OPEN_DOORS = [9.5, 25.5]
DOOR_W, DOOR_H = 3.0, 3.2


def dock_materials():
    return {
        "hazard": M.stripes("hazard", (0.92, 0.7, 0.03), (0.03, 0.03, 0.03), period=0.14, wear=0.3),
        "steel": M.pbr_box("leveller_steel", "metal_plate", 1.0, tint=(0.55, 0.55, 0.55), dirt=0.35),
        "rubber": M.pbr_box("seal_rubber", "rubber", 0.8, tint=(0.1, 0.1, 0.1), bump=0.3),
        "ply": M.pbr_box("trailer_ply", "plywood", 1.2, tint=(0.72, 0.6, 0.45), dirt=0.3),
        "trfloor": M.paint("trailer_floor", (0.12, 0.08, 0.05), 0.55, 0.0, dirt=0.4, ribs=("Y", 0.12)),
        "trroof": M.paint("trailer_roof", (0.78, 0.78, 0.76), 0.6, 0.0, dirt=0.2, grad_dirt=False),
        "trpost": M.paint("trailer_post", (0.45, 0.46, 0.47), 0.4, 0.6, dirt=0.3),
        "door": M.pbr_box("dock_door", "painted_metal", 3.0, tint=(0.72, 0.74, 0.76), dirt=0.25),
        "frame": M.paint("door_frame", (0.08, 0.09, 0.1), 0.5, 0.4, dirt=0.15, grad_dirt=False),
        "sign": M.flat("port_sign", (0.05, 0.12, 0.35), 0.4),
        "sign_txt": M.flat("port_txt", (0.92, 0.92, 0.9), 0.4),
        "lamp": M.paint("dock_lamp", (0.1, 0.1, 0.1), 0.4, 0.5, dirt=0.1, grad_dirt=False),
        "lamp_lens": M.emission("dock_lamp_lens", (1.0, 0.9, 0.75), 30.0),
        "wood": M.pbr_box("pallet_wood_t", "plywood", 0.8, tint=(0.78, 0.66, 0.5), dirt=0.25),
        "asphalt": M.pbr_box("yard", "asphalt", 3.0, dirt=0.2),
    }


def build_door_frame(b: Batch, yc, mats_idx, x_in=31.86):
    y0, y1 = yc - DOOR_W / 2, yc + DOOR_W / 2
    hz = mats_idx["hazard"]
    # hazard-striped jamb guards (flush with the wall face, inside the wall box)
    b.box(x_in, 32.0, y0 - 0.14, y0, 0.0, DOOR_H + 0.1, hz)
    b.box(x_in, 32.0, y1, y1 + 0.14, 0.0, DOOR_H + 0.1, hz)


def build_dock(layout, rng, open_side_door=False):
    mats = dock_materials()
    order = list(mats)
    mi = {k: i for i, k in enumerate(order)}
    b = Batch()
    D, LV, T = world.DOOR, world.LEVELLER, world.TRAILER
    yc = 0.5 * (D["ymin"] + D["ymax"])
    # --- main door: jambs, rolled-up sectional door drum above the opening
    build_door_frame(b, yc, mi)
    b.box(31.62, 32.0, D["ymin"] - 0.1, D["ymax"] + 0.1, D["height"] + 0.02, D["height"] + 0.42, mi["door"])
    b.box(31.6, 32.0, D["ymin"] - 0.12, D["ymax"] + 0.12, D["height"] + 0.42, D["height"] + 0.48, mi["frame"])
    # --- leveller plate (flush), hazard edges, lip onto the trailer floor
    b.box(LV["xmin"], LV["xmax"], LV["ymin"] + 0.12, LV["ymax"] - 0.12, 0.0, 0.012, mi["steel"])
    b.box(LV["xmin"], LV["xmax"], LV["ymin"], LV["ymin"] + 0.12, 0.0, 0.014, mi["hazard"])
    b.box(LV["xmin"], LV["xmax"], LV["ymax"] - 0.12, LV["ymax"], 0.0, 0.014, mi["hazard"])
    b.box(LV["xmax"], LV["xmax"] + 0.4, T["ymin"] + 0.05, T["ymax"] - 0.05, 0.0, 0.016, mi["steel"])
    # --- seals outside the wall around the trailer
    xo = world.BUILDING["xmax"] + world.WALL_T
    b.box(xo, xo + 0.3, D["ymin"] - 0.2, T["ymin"] - T["wall"], 0.0, D["height"] + 0.3, mi["rubber"])
    b.box(xo, xo + 0.3, T["ymax"] + T["wall"], D["ymax"] + 0.2, 0.0, D["height"] + 0.3, mi["rubber"])
    b.box(xo, xo + 0.3, D["ymin"] - 0.2, D["ymax"] + 0.2, T["height"] + 0.08, D["height"] + 0.3, mi["rubber"])
    # --- trailer shell exactly at the simulator's boxes
    w = T["wall"]
    b.box(T["xmin"], T["xmax"], T["ymin"] - w, T["ymin"], 0.0, T["height"], mi["ply"])
    b.box(T["xmin"], T["xmax"], T["ymax"], T["ymax"] + w, 0.0, T["height"], mi["ply"])
    b.box(T["xmax"], T["xmax"] + w, T["ymin"] - w, T["ymax"] + w, 0.0, T["height"], mi["ply"])
    b.box(T["xmin"], T["xmax"] + w, T["ymin"] - w, T["ymax"] + w, T["height"], T["height"] + 0.08, mi["trroof"])
    b.box(T["xmin"], T["xmax"], T["ymin"], T["ymax"], -0.05, 0.0, mi["trfloor"])
    # logistic posts / rails inside the walls (flush, 2 cm)
    x = T["xmin"] + 0.3
    while x < T["xmax"] - 0.2:
        for ys, ye in ((T["ymin"], T["ymin"] + 0.02), (T["ymax"] - 0.02, T["ymax"])):
            b.box(x, x + 0.06, ys, ye, 0.0, T["height"], mi["trpost"])
        x += 1.2
    for ys, ye in ((T["ymin"], T["ymin"] + 0.02), (T["ymax"] - 0.02, T["ymax"])):
        b.box(T["xmin"], T["xmax"], ys, ye, 1.05, 1.15, mi["trpost"])
    # rear door frame of the trailer (inside the trailer box)
    b.box(T["xmin"], T["xmin"] + 0.12, T["ymin"], T["ymin"] + 0.08, 0.0, T["height"], mi["trpost"])
    b.box(T["xmin"], T["xmin"] + 0.12, T["ymax"] - 0.08, T["ymax"], 0.0, T["height"], mi["trpost"])
    b.box(T["xmin"], T["xmin"] + 0.12, T["ymin"], T["ymax"], T["height"] - 0.12, T["height"], mi["trpost"])
    # --- yard outside (lower, behind the dock wall), visible through an open side door only
    yard = plane("yard", xo, 90.0, -40.0, 70.0, -1.25, mats["asphalt"])
    # sky / opposite-building backdrop outside (emission strength set by the lighting preset)
    sky = M.emission("sky_backdrop", (0.6, 0.68, 0.8), 0.0)
    bk = Batch()
    bk.quad([(75.0, -60.0, -1.25), (75.0, 90.0, -1.25), (75.0, 90.0, 60.0), (75.0, -60.0, 60.0)])
    bk.quad([(-40.0, -60.0, -1.25), (75.0, -60.0, -1.25), (75.0, -60.0, 60.0), (-40.0, -60.0, 60.0)])
    bko = bk.build("sky_backdrop", [sky], "static")
    bko.visible_shadow = False
    # --- side dock doors (closed panels; one optionally open)
    for k, ys in enumerate(SIDE_DOORS):
        build_door_frame(b, ys, mi)
        is_open = open_side_door and any(abs(ys - o) < 1e-6 for o in OPEN_DOORS)
        if is_open:
            b.box(31.62, 32.0, ys - DOOR_W / 2 - 0.1, ys + DOOR_W / 2 + 0.1, DOOR_H + 0.02, DOOR_H + 0.42, mi["door"])
            # leveller (raised lip, no trailer) + bumpers outside
            b.box(29.5, 32.0, ys - 1.4, ys + 1.4, 0.0, 0.012, mi["steel"])
            b.box(xo, xo + 0.2, ys - 1.3, ys - 1.0, -1.0, -0.4, mi["rubber"])
            b.box(xo, xo + 0.2, ys + 1.0, ys + 1.3, -1.0, -0.4, mi["rubber"])
            b.box(32.0, xo, ys - DOOR_W / 2, ys + DOOR_W / 2, -1.25, 0.0, mi["frame"])
        else:
            b.box(31.97, 32.0, ys - DOOR_W / 2, ys + DOOR_W / 2, 0.0, DOOR_H, mi["door"])
        b.box(31.95, 32.0, ys - DOOR_W / 2 + 0.2, ys + DOOR_W / 2 - 0.2, 0.0, 0.012, mi["hazard"]) if not is_open else None
    # port number signs above every door
    ports = [(yc, 12)] + [(ys, n) for ys, n in zip(SIDE_DOORS, (10, 11, 13, 14))]
    for ys, n in ports:
        b.box(31.96, 32.0, ys - 0.45, ys + 0.45, DOOR_H + 0.7, DOOR_H + 1.15, mi["sign"])
        text(f"port_{n}", f"PORT {n}", (31.95, ys, DOOR_H + 0.925), 0.24, mats["sign_txt"],
             rot=(math.pi / 2, 0, -math.pi / 2))
    # dock light on a swing arm next to the main door (aims into the trailer)
    b.box(31.85, 32.0, D["ymax"] + 0.25, D["ymax"] + 0.4, 2.2, 2.4, mi["lamp"])
    b.box(31.3, 31.9, D["ymax"] + 0.29, D["ymax"] + 0.36, 2.28, 2.33, mi["lamp"])
    b.box(31.1, 31.35, D["ymax"] + 0.2, D["ymax"] + 0.45, 2.18, 2.42, mi["lamp"])
    ob = b.build("dock", [mats[k] for k in order], "static")
    dock_lamp = dict(loc=(31.2, D["ymax"] + 0.32, 2.3), target=(40.0, 16.0, 0.3))
    return {"obj": ob, "yard": yard, "dock_lamp": dock_lamp, "mats": mats, "open_doors_y": list(OPEN_DOORS) if open_side_door else []}


def build_pallet_units(stack_box, rng, wood_mat, goods_mats, prefix, unit=(1.2, 0.8), detail=True):
    """Fill an occluder box exactly with pallet units (one Blender object per unit, for per-instance masks).
    Top of each unit within 8 cm of the box top (the simulator treats the box as opaque)."""
    from sim.blender.racks import MAT_ORDER
    xmin, xmax, ymin, ymax, z0, H = stack_box
    dx_total, dy_total = xmax - xmin, ymax - ymin
    # orient units to best tile the footprint
    ux, uy = unit
    if abs(dx_total / uy - round(dx_total / uy)) + abs(dy_total / ux - round(dy_total / ux)) < \
            abs(dx_total / ux - round(dx_total / ux)) + abs(dy_total / uy - round(dy_total / uy)):
        ux, uy = uy, ux
    nx = max(1, int(round(dx_total / ux)))
    ny = max(1, int(round(dy_total / uy)))
    dx, dy = dx_total / nx, dy_total / ny
    objs = []
    mats = [wood_mat] + [goods_mats[k] for k in MAT_ORDER[1:]]
    for i in range(nx):
        for j in range(ny):
            b = Batch()
            x0, y0 = xmin + i * dx, ymin + j * dy
            top = H - 0.08 * rng.random()
            kind = str(rng.choice(["carton", "carton2", "wrap", "crate", "sack"], p=[0.3, 0.2, 0.3, 0.12, 0.08]))
            if top > 1.3 and rng.random() < 0.55:          # two units stacked
                mid = 0.5 * top
                _unit(b, x0, x0 + dx, y0, y0 + dy, 0.0, mid, rng, kind)
                _unit(b, x0, x0 + dx, y0, y0 + dy, mid, top, rng, kind)
            else:
                _unit(b, x0, x0 + dx, y0, y0 + dy, 0.0, top, rng, kind)
            objs.append(b.build(f"{prefix}_{i}_{j}", mats, "stacks"))
    return objs


def _unit(b, x0, x1, y0, y1, z0, z1, rng, kind):
    from sim.blender.racks import MI
    pallet(b, x0 + 0.01, x1 - 0.01, y0 + 0.01, y1 - 0.01, z0, 0, detail=True)
    # remap material indices: pallet = 0 (wood); goods use MI[kind] (MAT_ORDER starts with 'upright' at 0,
    # so goods indices are shifted by one against our [wood] + MAT_ORDER[1:] list -> same index)
    goods(b, x0 + 0.005, x1 - 0.005, y0 + 0.005, y1 - 0.005, z0 + PALLET_H, z1, rng, kind)
