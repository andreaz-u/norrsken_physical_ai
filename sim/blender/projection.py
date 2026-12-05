"""Zone projection for the hero concept shot: a spot lamp with an image texture projects the per-frame danger-zone
polygon onto the floor (as a ceiling-mounted projector would).

Zone JSON (`--zone-json`), any of:
    {"t": [t0, t1, ...], "polygons": [[poly, poly, ...], ...]}     # per frame: list of floor polygons
    {"frames": [{"t": t, "polygons": [poly, ...]}, ...]}
    [[poly, ...], ...]                                               # per 10 Hz scenario sample
  poly = [[x, y], [x, y], ...] in world metres (floor). Times use the scenario's `t` axis; frames are matched to
  render times by the nearest earlier zone frame. A frame entry that is itself one polygon is accepted too.

Cycles: true projector (spot light, light-node image texture in projector coordinates).
EEVEE (no light textures): the same per-frame images on an emissive floor decal (identical footprint).

Outside Blender:  python sim/blender/projection.py demo <scenario.json> <out.json>
    writes a demo zone (footprint + stopping envelope ahead along the travel direction) for tests.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJ_H = 8.0      # projector height (m), below the light fixtures
RES = 768


def load_zone(path, sc) -> tuple[np.ndarray, list]:
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "frames" in d and d["frames"] and isinstance(d["frames"][0], dict):
        ts = [float(f["t"]) for f in d["frames"]]
        polys = [f["polygons"] for f in d["frames"]]
    elif isinstance(d, dict) and "frames" in d:          # {"frames": [[poly, ...], ...]} on the scenario's t axis
        polys = d["frames"]
        ts = [float(x) for x in d.get("t", sc["t"][: len(polys)])]
    elif isinstance(d, dict):
        polys = d["polygons"]
        ts = [float(x) for x in d.get("t", sc["t"][: len(polys)])]
    else:
        polys = d
        ts = [float(x) for x in sc["t"][: len(polys)]]
    norm = []
    for fr in polys:
        if fr and isinstance(fr[0][0], (int, float)):   # a single polygon
            fr = [fr]
        norm.append([np.asarray(p, float) for p in (fr or []) if len(p) >= 3])
    return np.asarray(ts), norm


def raster(polys, cx, cy, T, res=RES) -> np.ndarray:
    """Even-odd fill of floor polygons in projector image coordinates u=(x-cx)/h, v=(y-cy)/h in [-T, T]."""
    g = (np.arange(res) + 0.5) / res * 2 * T - T
    U, V = np.meshgrid(g, g)
    out = np.zeros((res, res), np.float32)
    for P in polys:
        pu, pv = (P[:, 0] - cx) / PROJ_H, (P[:, 1] - cy) / PROJ_H
        inside = np.zeros(U.shape, bool)
        n = len(pu)
        for i in range(n):
            j = (i + 1) % n
            a_u, a_v, b_u, b_v = pu[i], pv[i], pu[j], pv[j]
            cond = (a_v > V) != (b_v > V)
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = a_u + (V - a_v) * (b_u - a_u) / (b_v - a_v)
            inside ^= cond & (U < xint)
        out = np.maximum(out, inside.astype(np.float32))
    # soft edge + brighter outline (reads well on camera)
    return out


def _edge(a):
    e = np.zeros_like(a)
    e[1:-1, 1:-1] = (np.abs(a[2:, 1:-1] - a[:-2, 1:-1]) + np.abs(a[1:-1, 2:] - a[1:-1, :-2])) > 0
    for _ in range(2):
        e[1:-1, 1:-1] = np.maximum.reduce([e[1:-1, 1:-1], e[2:, 1:-1], e[:-2, 1:-1], e[1:-1, 2:], e[1:-1, :-2]])
    return e


def prepare_zone_images(zone_json, sc, times, out_dir) -> dict:
    """Outside Blender (numpy + OpenCV): rasterise the per-frame zone into projector-space PNGs."""
    import cv2
    zt, zp = load_zone(zone_json, sc)
    allp = np.concatenate([p for fr in zp for p in fr]) if any(len(fr) for fr in zp) else np.zeros((1, 2))
    cx, cy = float(allp[:, 0].mean()), float(allp[:, 1].mean())
    rmax = float(np.max(np.hypot(allp[:, 0] - cx, allp[:, 1] - cy))) + 1.0
    T = rmax / PROJ_H
    zdir = Path(out_dir)
    zdir.mkdir(parents=True, exist_ok=True)
    files = []
    for k, t in enumerate(times):
        i = int(np.clip(np.searchsorted(zt, t + 1e-6) - 1, 0, len(zt) - 1))
        a = np.zeros((RES, RES), np.uint8)
        for P in zp[i]:   # cv2 fill (polygons can have thousands of vertices); row index = v (bottom-up)
            col = ((P[:, 0] - cx) / PROJ_H + T) / (2 * T) * RES - 0.5
            row = ((P[:, 1] - cy) / PROJ_H + T) / (2 * T) * RES - 0.5
            pts = np.round(np.stack([col, row], 1) * 16).astype(np.int32)
            cv2.fillPoly(a, [pts], 1, lineType=cv2.LINE_8, shift=4)
        a = a.astype(np.float32)
        e = _edge(a)
        rgba = np.zeros((RES, RES, 4), np.float32)
        rgba[..., 0] = np.clip(0.55 * a + 1.0 * e, 0, 1)
        rgba[..., 1] = np.clip(0.18 * a + 0.35 * e, 0, 1)
        rgba[..., 2] = 0.02 * a
        rgba[..., 3] = np.clip(0.5 * a + e, 0, 1)
        img = (rgba[::-1] * 255 + 0.5).astype(np.uint8)          # row 0 = top in PNG (v = +y at the top)
        fp = zdir / f"zone_{k + 1:04d}.png"
        cv2.imwrite(str(fp), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
        files.append(str(fp))
    return {"cx": cx, "cy": cy, "T": T, "files": files, "zone_json": str(zone_json)}


def add_zone_projection(zone_json, sc, times, engine, out_raw: Path, prep: dict | None = None) -> dict:
    import bpy

    from sim.blender.geom import collection

    if prep is None:
        prep = prepare_zone_images(zone_json, sc, times, Path(out_raw) / "zone")
    cx, cy, T, files = prep["cx"], prep["cy"], prep["T"], [Path(f) for f in prep["files"]]
    seq = bpy.data.images.load(str(files[0]))
    seq.source = "SEQUENCE"

    def tex_node(nt):
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = seq
        tx.extension = "CLIP"
        tx.image_user.frame_duration = len(files)
        tx.image_user.frame_start = 1
        tx.image_user.frame_offset = 0
        tx.image_user.use_auto_refresh = True
        return tx

    if engine == "CYCLES":
        ld = bpy.data.lights.new("zone_projector", "SPOT")
        ld.energy = 40000.0     # ~30 W/m2 on the floor at 8 m: clearly above the hall lighting
        ld.spot_size = min(2 * math.atan(T * 1.05), math.radians(175))
        ld.spot_blend = 0.0
        ld.shadow_soft_size = 0.0
        ld.use_nodes = True
        nt = ld.node_tree
        em = nt.nodes["Emission"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Normal"], sep.inputs[0])
        neg = nt.nodes.new("ShaderNodeMath")
        neg.operation = "MULTIPLY"
        neg.inputs[1].default_value = -1.0
        nt.links.new(sep.outputs["Z"], neg.inputs[0])
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        for ax, idx in (("X", 0), ("Y", 1)):
            dv = nt.nodes.new("ShaderNodeMath")
            dv.operation = "DIVIDE"
            nt.links.new(sep.outputs[ax], dv.inputs[0])
            nt.links.new(neg.outputs[0], dv.inputs[1])
            sc_ = nt.nodes.new("ShaderNodeMath")
            sc_.operation = "MULTIPLY_ADD"
            nt.links.new(dv.outputs[0], sc_.inputs[0])
            sc_.inputs[1].default_value = 1 / (2 * T)
            sc_.inputs[2].default_value = 0.5
            nt.links.new(sc_.outputs[0], comb.inputs[idx])
        tx = tex_node(nt)
        nt.links.new(comb.outputs[0], tx.inputs["Vector"])
        nt.links.new(tx.outputs["Color"], em.inputs["Color"])
        ob = bpy.data.objects.new("zone_projector", ld)
        ob.location = (cx, cy, PROJ_H)
        ob.rotation_euler = (0, 0, 0)      # local -Z = down, X/Y = world X/Y
        collection("fx").objects.link(ob)
        mode = "spot_light_texture"
    else:
        from sim.blender.geom import Batch
        m = bpy.data.materials.new("zone_decal")
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        s = 1 / (2 * T * PROJ_H)
        mp.inputs["Scale"].default_value = (s, s, 1)
        mp.inputs["Location"].default_value = (0.5 - cx * s, 0.5 - cy * s, 0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        tx = tex_node(nt)
        nt.links.new(mp.outputs[0], tx.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 3.0
        nt.links.new(tx.outputs["Color"], em.inputs["Color"])
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tx.outputs["Alpha"], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        m.surface_render_method = "BLENDED"
        b = Batch()
        h = T * PROJ_H
        b.quad([(cx - h, cy - h, 0.02), (cx + h, cy - h, 0.02), (cx + h, cy + h, 0.02), (cx - h, cy + h, 0.02)])
        ob = b.build("zone_decal", [m], "fx")
        ob.visible_shadow = False
        mode = "floor_decal (EEVEE has no light textures)"
    return {"mode": mode, "projector_xy": [cx, cy], "projector_h": PROJ_H, "half_extent_m": T * PROJ_H,
            "frames": len(files), "zone_json": str(zone_json)}


def demo_zone(sc: dict) -> dict:
    """Footprint + stopping distance ahead in the travel direction (straight), per 10 Hz sample. Test only."""
    fl = sc["forklift"]
    xr, xf, hw = fl["rect"]
    polys = []
    for i in range(len(sc["t"])):
        x, y, h = fl["x"][i], fl["y"][i], fl["heading"][i]
        ds = float(fl.get("d_stop", [1.0] * len(sc["t"]))[i])
        a, b = (xr, xf + ds) if fl["dir"] > 0 else (xr - ds, xf)
        hw2 = hw + 0.4
        loc = [(a, -hw2), (b, -hw2), (b, hw2), (a, hw2)]
        c, s = math.cos(h), math.sin(h)
        polys.append([[[x + c * u - s * v, y + s * u + c * v] for u, v in loc]])
    return {"t": sc["t"], "polygons": polys, "note": "demo zone (footprint + d_stop ahead), not the Headstart zone"}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "demo":
    sc = json.loads(Path(sys.argv[2]).read_text())
    Path(sys.argv[3]).write_text(json.dumps(demo_zone(sc)))
    print("wrote", sys.argv[3])
