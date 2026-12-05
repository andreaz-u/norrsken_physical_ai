"""Pallet racking and pallet units (runs inside Blender).

Each double-deep rack row of sim.world.RACK_ROWS becomes ONE mesh (uprights, beams, bracing, pallets, goods)
built strictly inside the simulator's opaque box [x0, x1] x [2, 22] x [0, rack_h]: blue upright frames,
orange beams, a dark anti-collapse mesh in the flue (keeps the row visually opaque, as the simulator assumes),
pallets with cartons / stretch-wrapped / crate loads at ~85 % fill, yellow-black end protectors.
"""
from __future__ import annotations

import math

import numpy as np

from sim import world
from sim.blender import materials as M
from sim.blender.geom import Batch

PALLET_H = 0.144


def rack_materials():
    return {
        "upright": M.paint("rack_upright", (0.03, 0.12, 0.42), 0.45, 0.35, dirt=0.15, dirt_scale=2.0),
        "beam": M.paint("rack_beam", (0.85, 0.30, 0.02), 0.4, 0.3, dirt=0.12, dirt_scale=2.0, grad_dirt=False),
        "wood": M.pbr_box("pallet_wood", "plywood", 0.8, tint=(0.78, 0.66, 0.5), dirt=0.25),
        "carton": M.cardboard("carton"),
        "carton2": M.cardboard("carton_light", rgb=(0.55, 0.42, 0.27), carton_m=(0.6, 0.4, 0.35)),
        "wrap": M.wrap_film("wrap", (0.72, 0.74, 0.74)),
        "crate": M.paint("crate_blue", (0.03, 0.12, 0.35), 0.4, 0.0, dirt=0.15, ribs=("Z", 0.08)),
        "sack": M.paint("sacks", (0.75, 0.73, 0.66), 0.85, 0.0, dirt=0.3, ribs=("Z", 0.18)),
        "mesh": M.mesh_panel(),
        "protector": M.stripes("rack_protector", (0.9, 0.68, 0.02), (0.03, 0.03, 0.03), period=0.15, wear=0.35),
        "label": M.flat("rack_label", (0.85, 0.85, 0.82), 0.5),
    }


MAT_ORDER = ["upright", "beam", "wood", "carton", "carton2", "wrap", "crate", "sack", "mesh", "protector", "label"]
MI = {k: i for i, k in enumerate(MAT_ORDER)}


def bar(b: Batch, p0, p1, w, mi):
    """Square bar of width w between two 3-D points (any orientation)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    d /= L
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    h = w / 2
    corners = []
    for p in (p0, p1):
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(p + su * h * u + sv * h * v)
    o = len(b.v)
    b.v.extend([c.tolist() for c in corners])
    for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        b.f.append(tuple(o + i for i in q))
        b.m.append(mi)
        b.smooth.append(False)


def pallet(b: Batch, x0, x1, y0, y1, z0, mi, detail=False):
    """Pallet base PALLET_H tall: top deck, blocks/stringers, bottom boards."""
    long_x = (x1 - x0) >= (y1 - y0)
    b.box(x0, x1, y0, y1, z0 + PALLET_H - 0.022, z0 + PALLET_H, mi)
    b.box(x0, x1, y0, y1, z0, z0 + 0.022, mi) if not detail else None
    n_blk = 3
    if long_x:
        for k in range(n_blk):
            yc = y0 + (y1 - y0) * (0.08 + 0.42 * k)
            if detail:
                for xc in (x0 + 0.07, (x0 + x1) / 2, x1 - 0.07):
                    b.box(xc - 0.07, xc + 0.07, yc - 0.05, yc + 0.05, z0 + 0.022, z0 + PALLET_H - 0.022, mi)
                b.box(x0, x1, yc - 0.05, yc + 0.05, z0, z0 + 0.022, mi)
            else:
                b.box(x0, x1, yc - 0.05, yc + 0.05, z0 + 0.022, z0 + PALLET_H - 0.022, mi)
    else:
        for k in range(n_blk):
            xc = x0 + (x1 - x0) * (0.08 + 0.42 * k)
            if detail:
                for yc in (y0 + 0.07, (y0 + y1) / 2, y1 - 0.07):
                    b.box(xc - 0.05, xc + 0.05, yc - 0.07, yc + 0.07, z0 + 0.022, z0 + PALLET_H - 0.022, mi)
                b.box(xc - 0.05, xc + 0.05, y0, y1, z0, z0 + 0.022, mi)
            else:
                b.box(xc - 0.05, xc + 0.05, y0, y1, z0 + 0.022, z0 + PALLET_H - 0.022, mi)


def goods(b: Batch, x0, x1, y0, y1, z0, z1, rng, kind=None):
    """Load on a pallet from z0 to z1 (slightly inset, sometimes stepped)."""
    kind = kind or str(rng.choice(["carton", "carton2", "wrap", "crate", "sack", "carton"],
                                  p=[0.3, 0.2, 0.25, 0.1, 0.05, 0.1]))
    ins = 0.015 + 0.03 * rng.random()
    xa, xb, ya, yb = x0 + ins, x1 - ins, y0 + ins, y1 - ins
    if kind in ("carton", "carton2") and rng.random() < 0.35 and z1 - z0 > 0.6:
        zm = z0 + (z1 - z0) * rng.uniform(0.55, 0.8)
        b.box(xa, xb, ya, yb, z0, zm, MI[kind])
        # top layer partially picked
        if rng.random() < 0.5:
            b.box(xa, xa + (xb - xa) * rng.uniform(0.4, 1.0), ya, yb, zm, z1, MI[kind])
        else:
            b.box(xa, xb, ya, ya + (yb - ya) * rng.uniform(0.4, 1.0), zm, z1, MI[kind])
    elif kind == "crate":
        nz = max(1, int((z1 - z0) / 0.3))
        dz = (z1 - z0) / nz
        for k in range(nz):
            b.box(xa, xb, ya, yb, z0 + k * dz, z0 + (k + 1) * dz - 0.01, MI["crate"])
    else:
        b.box(xa, xb, ya, yb, z0, z1, MI[kind])
    return kind


def levels(rack_h: float):
    n_store = max(3, int(round(rack_h / 1.55)))
    g = rack_h / n_store
    return [k * g for k in range(n_store)], g


def build_row(name, x0, x1, ya, yb, rack_h, mats, rng, coll="racks"):
    b = Batch()
    face_d = 1.0
    faces = [(x0, x0 + face_d, -1), (x1 - face_d, x1, +1)]
    y_in0, y_in1 = ya + 0.25, yb - 0.25         # protectors occupy the first/last 0.25 m
    n_bays = max(1, int(round((y_in1 - y_in0) / 2.85)))
    L = (y_in1 - y_in0) / n_bays
    zs, g = levels(rack_h)
    uw, ud = 0.09, 0.07
    for (fa, fb, side) in faces:
        for k in range(n_bays + 1):
            y = y_in0 + k * L
            for xu in (fa + 0.02, fb - 0.02 - uw):
                b.box(xu, xu + uw, y - ud / 2, y + ud / 2, 0.0, rack_h, MI["upright"])
                b.box(xu - 0.04, xu + uw + 0.04, y - ud / 2 - 0.03, y + ud / 2 + 0.03, 0.0, 0.01, MI["upright"])
            # frame bracing (horizontal + diagonal, visible at the rack ends)
            zz = np.arange(0.15, rack_h, 1.05)
            for i, z in enumerate(zz):
                bar(b, (fa + 0.06, y, z), (fb - 0.06, y, z), 0.035, MI["upright"])
                if i + 1 < len(zz):
                    za, zb2 = (z, zz[i + 1]) if i % 2 == 0 else (zz[i + 1], z)
                    bar(b, (fa + 0.06, y, za), (fb - 0.06, y, zb2), 0.03, MI["upright"])
        for k in range(n_bays):
            yb0, yb1 = y_in0 + k * L + ud / 2, y_in0 + (k + 1) * L - ud / 2
            for li, z in enumerate(zs):
                zbase = z
                if li > 0:
                    for xb in (fa + 0.02, fb - 0.07):
                        b.box(xb, xb + 0.05, yb0, yb1, z - 0.12, z, MI["beam"])
                    # rack location label on the front beam (aisle side)
                    xl = fa + 0.01 if side < 0 else fb - 0.01
                    b.box(min(xl, xl - side * 0.004), max(xl, xl - side * 0.004), yb0 + 0.1, yb0 + 0.3, z - 0.1,
                          z - 0.03, MI["label"])
                # 3 pallets per bay, long side along x (into the rack)
                pw = 0.8
                gap = ((yb1 - yb0) - 3 * pw) / 4
                h_max = g - 0.17
                for p in range(3):
                    if rng.random() > (0.88 if li > 0 else 0.8):
                        continue
                    py0 = yb0 + gap + p * (pw + gap)
                    px0, px1 = fa - 0.05, fb + 0.05
                    if side < 0:
                        px0 = max(px0, x0)
                    else:
                        px1 = min(px1, x1)
                    pallet(b, px0, px1, py0, py0 + pw, zbase + 0.002, MI["wood"])
                    top = zbase + PALLET_H + h_max * rng.uniform(0.55, 1.0)
                    goods(b, px0, px1, py0, py0 + pw, zbase + PALLET_H, min(top, rack_h - 0.02), rng)
    # anti-collapse mesh in the flue: the row is opaque even where bays are empty
    xm = 0.5 * (x0 + x1)
    b.box(xm - 0.01, xm + 0.01, y_in0, y_in1, 0.0, rack_h, MI["mesh"])
    # yellow-black end protectors (inside the rack footprint)
    for yy0, yy1 in ((ya, ya + 0.2), (yb - 0.2, yb)):
        b.box(x0, x1, yy0, yy1, 0.0, 0.4, MI["protector"])
    ob = b.build(name, [mats[k] for k in MAT_ORDER], coll)
    return ob


def build_racks(layout, rng, south_hall=True):
    mats = rack_materials()
    h = float(layout["rack_h"])
    objs = []
    for name, (x0, x1) in world.RACK_ROWS.items():
        objs.append(build_row(name, x0, x1, world.RACK_Y[0], world.RACK_Y[1], h, mats, rng))
        if south_hall:  # the warehouse continues south of y=0 (never between a camera and a person)
            objs.append(build_row(name + "_south", x0, x1, -21.0, -7.0, h, mats, rng))
    return objs, mats
