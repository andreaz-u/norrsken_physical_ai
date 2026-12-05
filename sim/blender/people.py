"""MPFB 2 workers: body variants, hi-vis / dark workwear, procedural walk / idle / step-back (runs inside Blender).

Adapted from the truck-dock project. 8 body variants (seeded), so a dataset shows 8 distinct people with varied
clothing. Positions come ONLY from the scenario JSON (people[k].x/y); this module only poses the body.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from sim.blender import materials as M
from sim.blender.geom import collection, set_mask

N_VARIANTS = 8



SKIN = [(0.80, 0.62, 0.52), (0.72, 0.53, 0.42), (0.58, 0.40, 0.29), (0.42, 0.28, 0.19), (0.27, 0.17, 0.11),
        (0.86, 0.70, 0.60)]
HAIR = [(0.05, 0.04, 0.03), (0.25, 0.16, 0.08), (0.55, 0.42, 0.25), (0.35, 0.33, 0.3)]


def _bone_group_kind(name: str) -> str:
    n = name.lower()
    if n.startswith(("foot", "toe")):
        return "shoes"
    if n.startswith(("wrist", "finger", "metacarpal", "thumb")):
        return "hands"
    if n.startswith(("upperleg", "lowerleg", "pelvis")):
        return "legs"
    if n.startswith(("upperarm", "lowerarm", "shoulder", "clavicle", "spine", "breast", "root")):
        return "torso"
    if n.startswith(("neck",)):
        return "neck"
    return "head"


def clothing_spec(cond_clothing: str, rng) -> dict:
    dark = [(0.03, 0.03, 0.035), (0.04, 0.05, 0.08), (0.07, 0.07, 0.07), (0.06, 0.05, 0.045)]
    mid = [(0.12, 0.2, 0.42), (0.45, 0.07, 0.05), (0.25, 0.27, 0.28), (0.1, 0.25, 0.15), (0.5, 0.35, 0.15)]
    if cond_clothing == "hivis":
        return {"jacket": dark[int(rng.integers(0, 4))] if rng.random() < 0.6 else (0.9, 0.55, 0.03),
                "trousers": dark[int(rng.integers(0, 4))],
                "vest": (0.85, 0.95, 0.02) if rng.random() < 0.6 else (1.0, 0.35, 0.02),
                "hat": "hardhat" if rng.random() < 0.75 else "beanie",
                "hat_rgb": [(0.95, 0.95, 0.92), (0.95, 0.8, 0.05), (0.9, 0.3, 0.03)][int(rng.integers(0, 3))],
                "gloves": rng.random() < 0.6}
    if cond_clothing == "dark":
        return {"jacket": dark[int(rng.integers(0, 4))], "trousers": dark[int(rng.integers(0, 4))], "vest": None,
                "hat": "beanie" if rng.random() < 0.7 else None, "hat_rgb": dark[int(rng.integers(0, 4))],
                "gloves": rng.random() < 0.5}
    return {"jacket": mid[int(rng.integers(0, len(mid)))], "trousers": dark[int(rng.integers(0, 4))],
            "vest": (0.85, 0.95, 0.02) if rng.random() < 0.3 else None,
            "hat": ["beanie", "hardhat", None][int(rng.integers(0, 3))],
            "hat_rgb": mid[int(rng.integers(0, len(mid)))], "gloves": rng.random() < 0.5,
            "jacket_bands": rng.random() < 0.5}


def build_worker(variant_seed: int, clothing: str, rng, pid: int = 0):
    from bl_ext.user_default.mpfb.services.humanservice import HumanService

    vr = np.random.default_rng(variant_seed)  # 8 body variants, reused across scenarios
    races = vr.dirichlet([1.0, 1.0, 1.0])
    macro = {"gender": float(vr.uniform(0.0, 1.0)), "age": float(vr.uniform(0.35, 0.7)),
             "muscle": float(vr.uniform(0.35, 0.75)), "weight": float(vr.uniform(0.35, 0.75)),
             "proportions": 0.5, "height": float(vr.uniform(0.35, 0.75)), "cupsize": 0.5, "firmness": 0.5,
             "race": {"african": float(races[0]), "asian": float(races[1]), "caucasian": float(races[2])}}
    bm_obj = HumanService.create_human(macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(bm_obj, "default")
    bm_obj.name = f"worker{pid}_body"
    rig.name = f"worker{pid}_rig"
    for ob in (bm_obj, rig):
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        collection(f"person").objects.link(ob)
    spec = clothing_spec(clothing, rng)
    skin = M.skin("skin", SKIN[int(vr.integers(0, len(SKIN)))])
    mats = {
        "head": skin, "neck": skin,
        "hands": M.cloth("gloves", (0.15, 0.12, 0.08)) if spec["gloves"] else skin,
        "torso": M.cloth("jacket", spec["jacket"], reflective_bands=spec.get("jacket_bands", False)),
        "legs": M.cloth("trousers", spec["trousers"]),
        "shoes": M.flat("boots", (0.03, 0.025, 0.02), 0.5),
        "hair": M.cloth("hair", HAIR[int(vr.integers(0, len(HAIR)))], 0.6),
    }
    me = bm_obj.data
    me.materials.clear()
    order = ["head", "neck", "hands", "torso", "legs", "shoes", "hair"]
    for k in order:
        me.materials.append(mats[k])
    # dominant deform group per vertex (rest pose)
    gname = {g.index: g.name for g in bm_obj.vertex_groups}
    bones = set(b.name for b in rig.data.bones)
    dom = np.full(len(me.vertices), "", dtype=object)
    for v in me.vertices:
        best, bw = "", 0.0
        for g in v.groups:
            n = gname[g.group]
            if n in bones and g.weight > bw:
                best, bw = n, g.weight
        dom[v.index] = best
    scalp = bm_obj.vertex_groups.get("scalp")
    scalp_set = set()
    if scalp:
        for v in me.vertices:
            for g in v.groups:
                if g.group == scalp.index and g.weight > 0.5:
                    scalp_set.add(v.index)
    neck_z = max(rig.data.bones["neck01"].head_local.z, 1.0)
    rest_z = me.attributes.new("rest_z", "FLOAT", "POINT")
    for v in me.vertices:
        rest_z.data[v.index].value = v.co.z
    torso_faces = []
    for p in me.polygons:
        kinds = [_bone_group_kind(dom[i]) if dom[i] else "torso" for i in p.vertices]
        k = max(set(kinds), key=kinds.count)
        zc = sum(me.vertices[i].co.z for i in p.vertices) / len(p.vertices)
        if k == "neck":
            k = "torso" if zc < neck_z + 0.04 else "head"
        if k == "head" and all(i in scalp_set for i in p.vertices):
            k = "hair"
        p.material_index = order.index(k)
        if k == "torso" and zc > 0.95 and not any(_bone_group_kind(dom[i]) in ("hands",) or
                                                  dom[i].startswith(("upperarm", "lowerarm")) for i in p.vertices):
            torso_faces.append(p.index)
    objs = [bm_obj]
    if spec["vest"] is not None:
        objs.append(_vest(bm_obj, torso_faces, M.hivis("vest", spec["vest"])))
    if spec["hat"]:
        objs.append(_hat(rig, spec["hat"], spec["hat_rgb"]))
    set_mask(objs + [rig], "person", pid)
    return {"rig": rig, "body": bm_obj, "objs": objs, "spec": spec, "macro": macro}


def _vest(body, face_ids, mat):
    v = body.copy()
    v.data = body.data.copy()
    v.name = "worker_vest"
    collection(f"person").objects.link(v)
    me = v.data
    keep = set(face_ids)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    dele = [f for f in bm.faces if f.index not in keep]
    bmesh.ops.delete(bm, geom=dele, context="FACES")
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    me.materials.append(mat)
    for p in me.polygons:
        p.material_index = 0
    disp = v.modifiers.new("inflate", "DISPLACE")
    disp.strength = 0.022
    disp.mid_level = 0.0
    v.modifiers.move(v.modifiers.find("inflate"), 0)
    return v


def _hat(rig, kind, rgb):
    head = rig.data.bones["head"]
    top = rig.matrix_world @ head.tail_local
    me = bpy.data.meshes.new(kind)
    bm = bmesh.new()
    r = 0.118 if kind == "hardhat" else 0.112
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=r)
    for vtx in list(bm.verts):
        if vtx.co.z < -0.005:
            vtx.co.z = -0.005
    for vtx in bm.verts:
        vtx.co.z *= 0.85 if kind == "hardhat" else 0.95
        vtx.co.y *= 1.12
    if kind == "hardhat":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.15, radius2=0.15, depth=0.012)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("worker_hat", me)
    collection(f"person").objects.link(ob)
    me.materials.append(M.paint("hat", rgb, 0.35 if kind == "hardhat" else 0.9, 0.0, dirt=0.15, grad_dirt=False)
                        if kind == "hardhat" else M.cloth("beanie", rgb))
    world = Matrix.Translation(top + Vector((0, 0.005, -0.085 if kind == "hardhat" else -0.075)))
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = "head"
    bpy.context.view_layer.update()
    ob.matrix_world = world
    return ob


def _set_rot(pb, x=0.0, y=0.0, z=0.0):
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (x, y, z)


def calibrate_arms(rig):
    """Find the upperarm Z rotation (per side) that brings the A-pose arms down to the sides."""
    best = {}
    pbs = rig.pose.bones
    for side in ("L", "R"):
        b = pbs[f"upperarm01.{side}"]
        bestv, bests = 1e9, 0.0
        for zdeg in range(-80, 81, 4):
            _set_rot(b, 0, 0, math.radians(zdeg))
            bpy.context.view_layer.update()
            tip = rig.matrix_world @ pbs[f"lowerarm02.{side}"].tail
            sh = rig.matrix_world @ b.head
            v = abs(tip.x - sh.x) + 0.3 * max(0.0, tip.z - (sh.z - 0.5))
            if v < bestv:
                bestv, bests = v, math.radians(zdeg)
        best[side] = bests * 0.8  # slightly away from the body
        _set_rot(b)
    bpy.context.view_layer.update()
    return best



def animate_worker(Wk, px, py, fps, idle_heading=None, frame0: int = 1, phase0: float = 0.0):
    """Pose the rig per frame from ground positions px, py (metres, one per rendered frame).

    Walk cycle amplitude/cadence driven by speed; heading turns toward the motion (rate-limited); slow
    backward motion (step-back) keeps the heading and walks backwards; when standing: idle 'working' pose
    with a slow sway, facing `idle_heading`."""
    rig = Wk["rig"]
    pbs = rig.pose.bones
    arms_z = Wk.get("arms_z") or calibrate_arms(rig)
    Wk["arms_z"] = arms_z
    leg_len = max(rig.data.bones["upperleg01.L"].head_local.z, 0.7)
    n = len(px)
    heading = None
    for k in range(n - 1):
        d = np.array([px[k + 1] - px[k], py[k + 1] - py[k]])
        if np.linalg.norm(d) * fps > 0.2:
            heading = math.atan2(d[1], d[0])
            break
    if heading is None or idle_heading is not None and np.hypot(px[-1] - px[0], py[-1] - py[0]) < 0.3:
        heading = idle_heading if idle_heading is not None else (heading if heading is not None else 0.0)
    dt = 1.0 / fps
    max_turn = math.radians(240) * dt
    s_prog = 0.0
    prev = None
    spd_s = 0.0
    for k in range(n):
        f = frame0 + k
        p = np.array([px[k], py[k]])
        speed = 0.0
        if prev is not None:
            d = p - prev
            speed = float(np.linalg.norm(d)) / dt
            if speed > 0.15:
                tgt = math.atan2(d[1], d[0])
                diff = (tgt - heading + math.pi) % (2 * math.pi) - math.pi
                backward = abs(diff) > math.radians(110) and speed < 1.0
                if not backward:
                    heading += max(-max_turn, min(max_turn, diff))
            fwd = np.array([math.cos(heading), math.sin(heading)])
            s_prog += float(d @ fwd)
        prev = p
        spd_s = 0.6 * spd_s + 0.4 * speed
        amp = math.radians(16 + 10 * min(max((spd_s - 0.8) / 1.0, 0.0), 1.0))
        cycle = 4 * leg_len * math.sin(amp)
        g = min(1.0, spd_s / 0.5)
        phi = 2 * math.pi * s_prog / max(cycle, 0.3) + phase0
        bob = 0.025 * g * abs(math.cos(phi))
        t = k * dt
        sway = (1 - g) * 0.04 * math.sin(2 * math.pi * 0.25 * t + phase0)
        rig.location = (p[0], p[1], bob - 0.012 * g)
        rig.rotation_euler = (0, 0, heading + math.pi / 2 + sway)
        rig.keyframe_insert("location", frame=f)
        rig.keyframe_insert("rotation_euler", frame=f)
        work = (1 - g)              # idle: forearms forward (handling goods / scanner)
        for side, ph in (("L", 0.0), ("R", math.pi)):
            h = g * amp * math.sin(phi + ph)
            knee = g * (math.radians(6) + math.radians(52) * max(0.0, math.cos(phi + ph)) ** 2)
            _set_rot(pbs[f"upperleg01.{side}"], -h)
            _set_rot(pbs[f"lowerleg01.{side}"], knee + work * math.radians(4))
            _set_rot(pbs[f"foot.{side}"], -0.3 * knee + 0.5 * h)
            idle_arm = work * (math.radians(-25) + math.radians(6) * math.sin(2 * math.pi * 0.4 * t + ph))
            _set_rot(pbs[f"upperarm01.{side}"], 0.8 * g * amp * math.sin(phi + ph) + idle_arm, 0, arms_z[side])
            _set_rot(pbs[f"lowerarm01.{side}"], -math.radians(12) - 0.4 * g * amp * max(0.0, math.sin(phi + ph))
                     - work * math.radians(55))
            for bn in (f"upperleg01.{side}", f"lowerleg01.{side}", f"foot.{side}", f"upperarm01.{side}",
                       f"lowerarm01.{side}"):
                pbs[bn].keyframe_insert("rotation_euler", frame=f)
    M.set_linear(rig)
    return {"leg_len": leg_len}
