"""Lighting presets (runs inside Blender): bright (LED high-bay, night shift fully lit), dim (night shift, most
fixtures off, warmer), backlight (dock-door daylight: open side door + window bands + low sun outside).
`apply(preset)` can be called repeatedly in one session (detector stills switch presets between renders).
"""
from __future__ import annotations

import math

import bpy
import numpy as np

from sim import world
from sim.blender import materials as M
from sim.blender.geom import Batch, area, collection, kelvin, spot

FIX_Z = 8.1


def fixture_grid():
    """High-bay fixture positions: above aisles in the rack area, a grid over staging/dock, south hall."""
    pts = []
    for x in (-10.4, -5.8, 0.0, 5.8):
        for y in np.arange(4.0, 22.1, 6.0):
            pts.append((x, float(y), "aisle"))
        for y in np.arange(-19.0, -6.9, 6.0):
            pts.append((x, float(y), "south"))
    for x in (-8.0, -2.0, 4.0):
        pts.append((x, 25.0, "cross"))
    for x in np.arange(13.0, 31.0, 6.0):
        for y in np.arange(3.0, 28.1, 6.0):
            pts.append((float(x), float(y), "dock"))
        for y in (-5.0, -15.0):
            pts.append((float(x), float(y), "south"))
    for y in (-2.0,):
        for x in (-8.0, 0.0, 8.0):
            pts.append((x, y, "south"))
    return pts


def build_fixtures():
    """Fixture geometry (emissive lenses switchable per fixture via two materials)."""
    on = M.emission("fixture_on", (1.0, 1.0, 1.0), 20.0)
    off = M.flat("fixture_off", (0.25, 0.26, 0.27), 0.4, 0.3)
    housing = M.paint("fixture_housing", (0.55, 0.56, 0.58), 0.4, 0.6, dirt=0.1, grad_dirt=False)
    objs = []
    for k, (x, y, grp) in enumerate(fixture_grid()):
        b = Batch()
        b.box(x - 0.6, x + 0.6, y - 0.18, y + 0.18, FIX_Z, FIX_Z + 0.08, 0)
        b.box(x - 0.55, x + 0.55, y - 0.14, y + 0.14, FIX_Z - 0.01, FIX_Z, 1)
        b.box(x - 0.01, x + 0.01, y - 0.01, y + 0.01, FIX_Z + 0.08, 8.25, 0)
        ob = b.build(f"fixture_{k}", [housing, on], "fixtures")
        objs.append((ob, x, y, grp))
    return {"objs": objs, "on": on, "off": off}


def _clear_lights():
    c = bpy.data.collections.get("lights")
    if c:
        for ob in list(c.objects):
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.lights.remove(data)


def _world(color, strength):
    sc = bpy.context.scene
    wd = sc.world or bpy.data.worlds.new("world")
    sc.world = wd
    wd.use_nodes = True
    nt = wd.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs["Surface"])


def apply(preset: str, fixtures: dict, static: dict, rng, haze: float = 0.0) -> dict:
    """Set up lights for a preset. Returns a summary dict (for meta.json)."""
    _clear_lights()
    collection("lights")
    pts = fixtures["objs"]
    if preset == "bright":
        kel, frac, e_fix, exposure = rng.uniform(4300, 5200), 1.0, rng.uniform(900, 1200), 0.0
    elif preset == "dim":
        kel, frac, e_fix, exposure = rng.uniform(3200, 3900), rng.uniform(0.25, 0.4), rng.uniform(500, 750), 0.0
    else:  # backlight
        kel, frac, e_fix, exposure = rng.uniform(4300, 5000), rng.uniform(0.5, 0.75), rng.uniform(650, 900), 0.0
    col = kelvin(kel)
    on_m, off_m = fixtures["on"], fixtures["off"]
    on_m.node_tree.nodes["Emission"].inputs["Color"].default_value = (*col, 1.0)
    n_on = 0
    for k, (ob, x, y, grp) in enumerate(pts):
        if preset == "dim":
            # night shift: lights over the working area stay on, others mostly off
            p_on = frac * (1.6 if grp in ("dock", "cross") else (1.0 if grp == "aisle" else 0.3))
            lit = rng.random() < p_on
        else:
            lit = rng.random() < frac or grp == "cross"
        ob.data.materials[1] = on_m if lit else off_m
        if not lit:
            continue
        n_on += 1
        ld = area(f"fix_{k}", (x, y, FIX_Z - 0.05), (1.1, 0.3), e_fix * rng.uniform(0.85, 1.1), col, shadow=True)
        ld.data.spread = math.radians(150)
    # dock lamp into the trailer (on in most cases)
    dl = static["dock"]["dock_lamp"]
    if rng.random() < 0.85:
        spot("dock_lamp", dl["loc"], dl["target"], rng.uniform(250, 450), kelvin(3000), size_deg=50, blend=0.5,
             radius=0.08, shadow=True)
    # trailer interior gets a faint light from the trailer roof
    tr = world.TRAILER
    area("trailer_fill", ((tr["xmin"] + tr["xmax"]) / 2, 16.0, tr["height"] - 0.05), (tr["xmax"] - tr["xmin"] - 1, 2.0),
         (60.0 if preset != "backlight" else 250.0), kelvin(5500), shadow=False)
    win_m = static["shell"]["mats"]["window"]
    win_em = win_m.node_tree.nodes["Emission"]
    yard_lit = 0.0
    if preset == "backlight":
        day = kelvin(rng.uniform(5200, 6200))
        win_em.inputs["Strength"].default_value = rng.uniform(20.0, 35.0)
        win_em.inputs["Color"].default_value = (*day, 1.0)
        # low sun from the east-south-east: enters only through openings (walls/roof cast shadows)
        sd = bpy.data.lights.new("sun", "SUN")
        sd.energy = rng.uniform(120.0, 200.0)   # direct sun ~100x the indoor level
        sd.color = kelvin(rng.uniform(4300, 5200))
        sd.angle = math.radians(1.0)
        so = bpy.data.objects.new("sun", sd)
        el, az = math.radians(rng.uniform(8, 16)), math.radians(rng.uniform(-15, 15))   # az 0 = from +x (east)
        d = (-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))
        from mathutils import Vector
        so.rotation_euler = Vector(d).to_track_quat("-Z", "Y").to_euler()
        collection("lights").objects.link(so)
        # daylight entering through the open side doors: shadowless area emitters filling each opening,
        # facing into the hall (no shadow -> no stochastic soft-shadow noise; they light only the interior side)
        for k, od in enumerate(static["dock"].get("open_doors_y", [])):
            ob = area(f"side_door_sky_{k}", (31.9, od, 1.6), (3.2, 3.0), rng.uniform(5000, 8000), day, shadow=False,
                      rot=(0, math.radians(90), 0))      # local -Z -> world -X (into the hall)
            ob.data.spread = math.radians(130)
        sky = bpy.data.materials.get("sky_backdrop")
        if sky:
            sky.node_tree.nodes["Emission"].inputs["Strength"].default_value = rng.uniform(30.0, 50.0)
        _world((0.035, 0.036, 0.04), 1.0)
    else:
        win_em.inputs["Strength"].default_value = 0.0
        sky = bpy.data.materials.get("sky_backdrop")
        if sky:
            sky.node_tree.nodes["Emission"].inputs["Strength"].default_value = 0.02
        # uniform low ambient = stand-in for the bounce light off the floor / racks (no baked GI)
        _world((0.08, 0.08, 0.085) if preset == "bright" else (0.018, 0.018, 0.02), 1.0)
    # faint ceiling / upper-wall bounce (no baked GI): small emission on the roof sheet
    roof = static["shell"]["mats"]["roof"]
    bs = [n for n in roof.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
    bs.inputs["Emission Color"].default_value = (*col, 1.0)
    bs.inputs["Emission Strength"].default_value = {"bright": 0.06, "dim": 0.015, "backlight": 0.04}[preset]
    _haze(haze)
    ev = {"bright": -0.45, "dim": -0.3, "backlight": -0.5}[preset]
    _color_management(ev + exposure)
    return {"preset": preset, "kelvin": round(kel, 0), "fixtures_on": n_on, "fixtures_total": len(pts),
            "fixture_w": round(e_fix, 1), "exposure": ev, "haze": haze, "yard_daylight": yard_lit}


def _haze(density: float):
    ob = bpy.data.objects.get("haze")
    if density <= 0:
        if ob:
            ob.hide_render = True
        return
    if ob is None:
        from sim.blender.geom import box
        vm = bpy.data.materials.new("haze")
        vm.use_nodes = True
        nt = vm.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        vol.name = "vol"
        vol.inputs["Color"].default_value = (0.85, 0.86, 0.88, 1)
        vol.inputs["Anisotropy"].default_value = 0.4
        nt.links.new(vol.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
        ob = box("haze", -11.0, 32.0, -24.0, 29.0, 0.0, 8.9, vm, coll="lights_fx")
    ob.hide_render = False
    ob.active_material.node_tree.nodes["vol"].inputs["Density"].default_value = density


def _color_management(exposure: float):
    sc = bpy.context.scene
    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Base Contrast"
    except TypeError:
        pass
    vs.exposure = exposure
    vs.gamma = 1.0
    sc.display_settings.display_device = "sRGB"
