"""Procedural counterbalance forklift + per-frame animation (runs inside Blender).

Origin = FRONT-AXLE CENTRE, +X along the forks (scenario `heading`), so the body swings out at the rear in
turns exactly as in the simulator (rear-wheel steering). Dimensions from configs/default.yaml `forklift`
(passed in the job): body_front 0.55, body_rear 1.85, width 1.2, forks 1.15, guard 2.2, wheelbase 1.5.
Mask: body/mast/guard/driver = forklift, carriage+forks = forks, pallet+goods on the forks = load.
"""
from __future__ import annotations

import math

import numpy as np

from sim.blender import materials as M
from sim.blender.geom import Batch, collection, empty, mask_rgba, set_mask, spot
from sim.blender.racks import MI as RACK_MI, MAT_ORDER as RACK_ORDER, PALLET_H, goods, pallet

BODY_COLOURS = [(0.55, 0.03, 0.02), (0.85, 0.32, 0.02), (0.9, 0.62, 0.02), (0.75, 0.12, 0.03),
                (0.2, 0.32, 0.2), (0.85, 0.85, 0.82)]
FORK_Z = 0.08          # fork blade underside at travel height


def build_forklift(F: dict, loaded: bool, load_h: float, rng, rack_mats: dict):
    root = empty("Forklift", coll="forklift")
    col = BODY_COLOURS[int(rng.integers(0, len(BODY_COLOURS)))]
    mats = {
        "paint": M.paint("fl_paint", col, 0.35, 0.1, dirt=0.3, dirt_scale=1.5),
        "cw": M.paint("fl_counterweight", tuple(c * 0.8 for c in col) if rng.random() < 0.5 else (0.08, 0.08, 0.09),
                      0.4, 0.2, dirt=0.35),
        "dark": M.paint("fl_dark", (0.05, 0.05, 0.055), 0.45, 0.5, dirt=0.15, grad_dirt=False),
        "steel": M.paint("fl_steel", (0.18, 0.18, 0.19), 0.35, 0.8, dirt=0.25, grad_dirt=False),
        "tyre": M.flat("fl_tyre", (0.02, 0.02, 0.02), 0.85),
        "seat": M.flat("fl_seat", (0.03, 0.03, 0.03), 0.6),
        "hivis": M.hivis("drv_vest", (0.85, 0.95, 0.02)),
        "jacket": M.cloth("drv_jacket", (0.05, 0.06, 0.08)),
        "skin": M.skin("drv_skin", (0.72, 0.53, 0.42)),
        "helmet": M.paint("drv_helmet", (0.92, 0.92, 0.9), 0.35, 0.0, dirt=0.1, grad_dirt=False),
        "glass": M.glass("fl_glass"),
        "head": M.lamp_lens("fl_headlamp", (1.0, 0.97, 0.9), 25.0, (0.6, 0.6, 0.6)),
        "tail": M.lamp_lens("fl_tail", (1.0, 0.04, 0.02), 4.0, (0.3, 0.02, 0.02)),
        "beacon": M.lamp_lens("fl_beacon", (1.0, 0.45, 0.02), 10.0, (0.6, 0.3, 0.02)),
    }
    order = list(mats)
    mi = {k: i for i, k in enumerate(order)}
    fr, rr, W = F["body_front_m"], F["body_rear_m"], F["width_m"]
    hw = W / 2
    wb = F["wheelbase_m"]
    gh = F["height_m"]
    body = Batch()
    # chassis + side panels
    body.box(-rr + 0.55, fr - 0.2, -hw + 0.02, hw - 0.02, 0.18, 0.62, mi["paint"])
    body.box(-rr + 0.55, -0.25, -hw, hw, 0.62, 1.05, mi["paint"])          # engine hood / battery cover
    body.box(-0.25, fr - 0.2, -hw, -hw + 0.12, 0.18, 0.75, mi["paint"])     # step sides
    body.box(-0.25, fr - 0.2, hw - 0.12, hw, 0.18, 0.75, mi["paint"])
    body.box(-0.25, fr - 0.22, -hw + 0.12, hw - 0.12, 0.18, 0.45, mi["dark"])  # floor plate
    # counterweight (rounded rear)
    body.box(-rr, -rr + 0.6, -hw, hw, 0.12, 1.1, mi["cw"])
    body.cyl(0.18, 0, 2 * hw, (-rr + 0.18, -hw, 0.95), axis="Y", mi=mi["cw"], seg=12)
    # dashboard / steering column
    body.box(fr - 0.35, fr - 0.2, -hw + 0.15, hw - 0.15, 0.45, 1.1, mi["dark"])
    body.cyl(0.03, 0, 0.35, (fr - 0.32, 0.0, 1.0), axis="Z", mi=mi["dark"], seg=8)
    body.cyl(0.17, 0, 0.03, (fr - 0.38, 0.0, 1.3), axis="Z", mi=mi["dark"], seg=14)
    # seat
    body.box(-0.85, -0.4, -0.27, 0.27, 1.05, 1.15, mi["seat"])
    body.box(-0.9, -0.8, -0.27, 0.27, 1.1, 1.65, mi["seat"])
    # overhead guard: posts + roof with slats
    for x0 in (fr - 0.32, -1.0):
        for s in (-1, 1):
            xa = x0 if x0 > 0 else x0
            body.box(xa - 0.04, xa + 0.04, s * (hw - 0.05) - 0.04, s * (hw - 0.05) + 0.04, 0.75 if x0 > 0 else 1.05,
                     gh - 0.04, mi["dark"])
    body.box(-1.08, fr - 0.25, -hw + 0.01, -hw + 0.09, gh - 0.08, gh, mi["dark"])
    body.box(-1.08, fr - 0.25, hw - 0.09, hw - 0.01, gh - 0.08, gh, mi["dark"])
    x = -1.05
    while x < fr - 0.25:
        body.box(x, x + 0.05, -hw + 0.05, hw - 0.05, gh - 0.06, gh - 0.02, mi["dark"])
        x += 0.16
    # mast (lowered): two outer channels + cross members, tilt cylinders
    xm0, xm1 = fr - 0.17, fr - 0.05
    for s in (-1, 1):
        body.box(xm0, xm1, s * 0.36 - 0.05, s * 0.36 + 0.05, 0.08, gh - 0.1, mi["steel"])
        body.box(xm0 - 0.02, xm1, s * 0.27 - 0.04, s * 0.27 + 0.04, 0.12, gh - 0.15, mi["steel"])
        body.cyl(0.035, 0, 0.5, (fr - 0.7, s * 0.45, 0.75), axis="X", mi=mi["steel"], seg=8)
    for z in (0.3, gh - 0.25):
        body.box(xm0, xm1, -0.4, 0.4, z, z + 0.08, mi["steel"])
    body.cyl(0.05, 0, gh - 0.4, (fr - 0.11, 0.0, 0.15), axis="Z", mi=mi["steel"], seg=10)   # lift cylinder
    # lamps: headlamps on the front posts, tail lights, beacon on the guard (rear)
    for s in (-1, 1):
        body.box(fr - 0.3, fr - 0.24, s * (hw - 0.05) - 0.07, s * (hw - 0.05) + 0.07, gh - 0.35, gh - 0.22, mi["head"])
        body.box(-rr - 0.02, -rr + 0.02, s * (hw - 0.15) - 0.06, s * (hw - 0.15) + 0.06, 0.95, 1.05, mi["tail"])
    body.cyl(0.07, 0, 0.12, (-0.95, -hw + 0.15, gh), axis="Z", mi=mi["beacon"], seg=12)
    # driver (seated, simple figure: dark jacket + hi-vis vest, helmet)
    body.box(-0.78, -0.5, -0.2, 0.2, 1.15, 1.35, mi["jacket"])                 # thighs
    body.box(-0.5, -0.3, -0.18, 0.18, 0.55, 1.3, mi["jacket"])                  # shins
    body.box(-0.82, -0.55, -0.22, 0.22, 1.3, 1.78, mi["hivis"])                 # torso
    for s in (-1, 1):
        body.box(-0.72, -0.2, s * 0.25 - 0.05, s * 0.25 + 0.05, 1.42, 1.55, mi["jacket"])   # arms to the wheel
    body.cyl(0.05, 0, 0.08, (-0.69, 0.0, 1.78), axis="Z", mi=mi["skin"], seg=8)
    body.cyl(0.105, 0, 0.22, (-0.69, 0.0, 1.86), axis="Z", mi=mi["skin"], seg=12, r2=0.09)
    body.cyl(0.125, 0, 0.1, (-0.69, 0.0, 2.0), axis="Z", mi=mi["helmet"], seg=12, r2=0.07)
    body_ob = body.build("fl_body", [mats[k] for k in order], "forklift", parent=root)
    # wheels (separate objects so they can spin / steer)
    wheels = []
    for s in (-1, 1):
        wb_ = Batch()
        wb_.cyl(0.32, 0, 0.22, (0, -0.11, 0), axis="Y", mi=0, seg=18)
        wb_.cyl(0.18, 0, 0.226, (0, -0.113, 0), axis="Y", mi=1, seg=12)
        w = wb_.build(f"fl_wheel_f{s}", [mats["tyre"], mats["steel"]], "forklift", parent=root)
        w.location = (0.0, s * (hw - 0.17), 0.32)
        wheels.append(("front", w))
    steer = []
    for s in (-1, 1):
        wb_ = Batch()
        wb_.cyl(0.24, 0, 0.17, (0, -0.085, 0), axis="Y", mi=0, seg=16)
        wb_.cyl(0.13, 0, 0.176, (0, -0.088, 0), axis="Y", mi=1, seg=10)
        piv = empty(f"fl_steer_{s}", coll="forklift", parent=root)
        piv.location = (-wb, s * (hw - 0.22), 0.24)
        w = wb_.build(f"fl_wheel_r{s}", [mats["tyre"], mats["steel"]], "forklift", parent=piv)
        wheels.append(("rear", w))
        steer.append(piv)
    # carriage + forks
    fk = Batch()
    fk.box(fr - 0.05, fr, -0.5, 0.5, FORK_Z + 0.02, FORK_Z + 0.55, 0)          # carriage plate
    for z in np.arange(FORK_Z + 0.6, FORK_Z + 1.25, 0.12):                       # load backrest grid
        fk.box(fr - 0.04, fr - 0.01, -0.5, 0.5, z, z + 0.03, 0)
    for y in (-0.5, -0.25, 0.0, 0.25, 0.5):
        fk.box(fr - 0.04, fr - 0.01, y - 0.015, y + 0.015, FORK_Z + 0.55, FORK_Z + 1.25, 0)
    for s in (-1, 1):
        yc = s * 0.3
        fk.box(fr, fr + 0.05, yc - 0.06, yc + 0.06, FORK_Z, FORK_Z + 0.5, 0)   # shank
        fk.box(fr, fr + F["fork_len_m"], yc - 0.06, yc + 0.06, FORK_Z, FORK_Z + 0.045, 0)
    forks_ob = fk.build("fl_forks", [mats["steel"]], "forklift", parent=root)
    load_ob = None
    if loaded:
        lb = Batch()
        lw = F["load_width_m"] / 2
        x_front = fr + F["load_len_m"] + F["load_overhang_m"]
        x_back = x_front - F["load_len_m"]
        z0 = FORK_Z + 0.045
        pallet(lb, x_back, x_front, -lw, lw, z0, RACK_MI["wood"], detail=True)
        top = load_h + 0.15                                 # simulator: load top = load_h + 0.15
        goods(lb, x_back, x_front, -lw, lw, z0 + PALLET_H, top, rng)
        load_ob = lb.build("fl_load", [rack_mats[k] for k in RACK_ORDER], "forklift", parent=root)
    # lights: beacon (rotating spot), blue spots (front / rear), headlamps
    beacon = spot("fl_beacon_light", (-0.95, -hw + 0.15, gh + 0.2), (-0.95, 3.0, 0.0), 400.0, (1.0, 0.45, 0.03),
                  size_deg=70, blend=0.6, radius=0.03, shadow=False, coll="forklift", parent=root)
    beacon.location = (-0.95, -hw + 0.15, gh + 0.12)
    blue_f = spot("fl_bluespot_f", (0, 0, 0), (1, 0, 0), 0.0, (0.05, 0.25, 1.0), size_deg=7, blend=0.3, radius=0.02,
                  shadow=False, coll="forklift", parent=root)
    blue_r = spot("fl_bluespot_r", (0, 0, 0), (1, 0, 0), 0.0, (0.05, 0.25, 1.0), size_deg=7, blend=0.3, radius=0.02,
                  shadow=False, coll="forklift", parent=root)
    _aim_local(blue_f, (fr - 0.3, 0.0, gh), (fr + 3.5, 0.0, 0.0))
    _aim_local(blue_r, (-1.0, 0.0, gh - 0.05), (-rr - 3.0, 0.0, 0.0))
    heads = []
    for s in (-1, 1):
        h = spot(f"fl_headlight_{s}", (0, 0, 0), (1, 0, 0), 120.0, (1.0, 0.96, 0.9), size_deg=60, blend=0.5,
                 radius=0.05, shadow=False, coll="forklift", parent=root)
        _aim_local(h, (fr - 0.2, s * (hw - 0.05), gh - 0.28), (fr + 5.0, s * 0.8, 0.0))
        heads.append(h)
    set_mask([root, body_ob] + [w for _, w in wheels] + steer, "forklift")
    set_mask([forks_ob], "forks")
    if load_ob is not None:
        set_mask([load_ob], "load")
    return {"root": root, "body": body_ob, "forks": forks_ob, "load": load_ob, "wheels": wheels, "steer": steer,
            "beacon": beacon, "blue_f": blue_f, "blue_r": blue_r, "beacon_mat": mats["beacon"],
            "colour": col, "wheelbase": wb}


def _aim_local(ob, loc, target):
    from mathutils import Vector
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def animate_forklift(FL, poses: dict, fps: float, frame0: int = 1):
    """poses: dict of arrays x, y, heading, v (signed along travel), dir, kappa (travel-path curvature)."""
    from sim.blender.materials import _inp, set_linear
    root = FL["root"]
    x, y, hd = poses["x"], poses["y"], np.unwrap(poses["heading"])
    v, d, kap = poses["v"], poses["dir"], poses["kappa"]
    n = len(x)
    spin_f = spin_r = 0.0
    bsdf = [nd for nd in FL["beacon_mat"].node_tree.nodes if nd.type == "BSDF_PRINCIPLED"][0]
    es = _inp(bsdf, "Emission Strength")
    for k in range(n):
        f = frame0 + k
        root.location = (float(x[k]), float(y[k]), 0.0)
        root.rotation_euler = (0.0, 0.0, float(hd[k]))
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)
        if k:
            ds = math.hypot(x[k] - x[k - 1], y[k] - y[k - 1])
            fwd = math.cos(hd[k]) * (x[k] - x[k - 1]) + math.sin(hd[k]) * (y[k] - y[k - 1])
            sgn = 1.0 if fwd >= 0 else -1.0
            spin_f += sgn * ds / 0.32
            spin_r += sgn * ds / 0.24
        for kind, w in FL["wheels"]:
            w.rotation_euler = (0.0, spin_f if kind == "front" else spin_r, 0.0)
            w.keyframe_insert("rotation_euler", frame=f)
        # rear-wheel steering: bicycle model about the front axle, delta = -atan(wheelbase * curvature_fork_frame)
        delta = -math.atan(FL["wheelbase"] * float(kap[k]) * float(d[k]))
        delta = max(-1.2, min(1.2, delta))
        for piv in FL["steer"]:
            piv.rotation_euler = (0.0, 0.0, delta)
            piv.keyframe_insert("rotation_euler", frame=f)
        t = k / fps
        ph = (t * 1.6) % 1.0
        FL["beacon"].rotation_euler = (math.radians(70), 0.0, 2 * math.pi * ph)
        FL["beacon"].keyframe_insert("rotation_euler", frame=f)
        es.default_value = 4.0 + 16.0 * max(0.0, math.cos(2 * math.pi * ph)) ** 2
        es.keyframe_insert("default_value", frame=f)
        moving = abs(float(v[k])) > 0.1
        fwd_travel = float(d[k]) > 0
        FL["blue_f"].data.energy = 250.0 if (moving and fwd_travel) else 0.0
        FL["blue_r"].data.energy = 250.0 if (moving and not fwd_travel) else 0.0
        FL["blue_f"].data.keyframe_insert("energy", frame=f)
        FL["blue_r"].data.keyframe_insert("energy", frame=f)
    for ob in [root] + [w for _, w in FL["wheels"]] + FL["steer"] + [FL["beacon"]]:
        set_linear(ob)
    set_linear(FL["beacon_mat"].node_tree)
