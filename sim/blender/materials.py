"""Materials for the warehouse scene (runs inside Blender). Adapted from the truck-dock project.

PBR sets come from assets/textures/<role>/ (Poly Haven, CC0). Boxes use object-space box projection
(+ bump from albedo) so no UVs are needed; the ground has world-scaled UVs and a real normal map.
"""
from __future__ import annotations

from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "assets" / "textures"
_CACHE: dict = {}


def _img(path: Path, non_color: bool):
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    im = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        im.colorspace_settings.name = "Non-Color"
    _CACHE[key] = im
    return im


def tex_files(role: str) -> dict:
    d = TEX / role
    out = {}
    for f in d.glob("*_2k.*"):
        for k in ("diff", "nor_gl", "rough", "ao"):
            if f.stem.endswith(f"_{k}_2k"):
                out[k] = f
    return out


def _new(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m, nt, bsdf


def _inp(bsdf, *names):
    for n in names:
        if n in bsdf.inputs:
            return bsdf.inputs[n]
    raise KeyError(names)


def set_color(bsdf, rgb, rough=0.6, metal=0.0):
    _inp(bsdf, "Base Color").default_value = (*rgb, 1.0)
    _inp(bsdf, "Roughness").default_value = rough
    _inp(bsdf, "Metallic").default_value = metal


def _noise(nt, scale, detail=6.0, coord="Object", w=None):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = detail
    if w is not None:
        nz.noise_dimensions = "4D"
        nz.inputs["W"].default_value = w
    nt.links.new(tc.outputs[coord], nz.inputs["Vector"])
    return nz


def _ramp(nt, src, a, b, ca=(0, 0, 0, 1), cb=(1, 1, 1, 1)):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position = a
    r.color_ramp.elements[0].color = ca
    r.color_ramp.elements[1].position = b
    r.color_ramp.elements[1].color = cb
    nt.links.new(src, r.inputs[0])
    return r


def _mix_rgb(nt, fac, a, b, blend="MIX"):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.blend_type = blend
    if isinstance(fac, (int, float)):
        m.inputs["Factor"].default_value = fac
    else:
        nt.links.new(fac, m.inputs["Factor"])
    for sock, v in ((m.inputs[6], a), (m.inputs[7], b)):
        if isinstance(v, tuple):
            sock.default_value = v if len(v) == 4 else (*v, 1.0)
        else:
            nt.links.new(v, sock)
    return m.outputs[2]


def _math(nt, op, a, b=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def pbr_box(name: str, role: str, tile_m: float = 2.0, tint=None, rough_add=0.0, bump=0.25, dirt=0.0):
    """Box-projected PBR material (object-space metres)."""
    m, nt, bsdf = _new(name)
    files = tex_files(role)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile_m,) * 3
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    def tex(key, nc):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _img(files[key], nc)
        t.projection = "BOX"
        t.projection_blend = 0.2
        nt.links.new(mp.outputs[0], t.inputs["Vector"])
        return t

    diff = tex("diff", False)
    col = diff.outputs["Color"]
    if tint is not None:
        col = _mix_rgb(nt, 0.55, col, tuple(tint), blend="MULTIPLY")
    if dirt > 0:
        nz = _noise(nt, 0.6, 8.0)
        r = _ramp(nt, nz.outputs["Fac"], 0.45, 0.75)
        f = _math(nt, "MULTIPLY", r.outputs["Color"], dirt)
        col = _mix_rgb(nt, f, col, (0.08, 0.07, 0.06), blend="MIX")
    nt.links.new(col, _inp(bsdf, "Base Color"))
    if "rough" in files:
        r = tex("rough", True)
        rr = _math(nt, "ADD", r.outputs["Color"], rough_add)
        nt.links.new(rr, _inp(bsdf, "Roughness"))
    if bump > 0:
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump
        b.inputs["Distance"].default_value = 0.02
        nt.links.new(diff.outputs["Color"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], _inp(bsdf, "Normal"))
    return m


def paint(name, rgb, rough=0.55, metal=0.0, dirt=0.35, dirt_scale=1.2, grad_dirt=True, ribs=None):
    """Painted surface with grime (noise) and darker bottom (object Z gradient).
    ribs=(axis, period_m): thin grooves (panel seams / curtain straps) as bump."""
    m, nt, bsdf = _new(name)
    if ribs:
        tc0 = nt.nodes.new("ShaderNodeTexCoord")
        sp0 = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc0.outputs["Object"], sp0.inputs[0])
        fr = _math(nt, "FRACT", _math(nt, "DIVIDE", sp0.outputs[ribs[0]], ribs[1]))
        groove = _math(nt, "LESS_THAN", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", fr, 0.5)), 0.035)
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.5
        bp.inputs["Distance"].default_value = 0.01
        nt.links.new(_math(nt, "SUBTRACT", 1.0, groove), bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], _inp(bsdf, "Normal"))
    nz = _noise(nt, dirt_scale, 10.0)
    r = _ramp(nt, nz.outputs["Fac"], 0.42, 0.72)
    f = _math(nt, "MULTIPLY", r.outputs["Color"], dirt)
    if grad_dirt:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        g = _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", sep.outputs["Z"], 0.5))
        g = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", g, dirt * 0.6), 0.0)
        f = _math(nt, "MINIMUM", _math(nt, "ADD", f, g), 0.85)
    col = _mix_rgb(nt, f, tuple(rgb), (0.10, 0.09, 0.08))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    rgh = _math(nt, "ADD", rough, _math(nt, "MULTIPLY", f, 0.3))
    nt.links.new(rgh, _inp(bsdf, "Roughness"))
    _inp(bsdf, "Metallic").default_value = metal
    return m


def flat(name, rgb, rough=0.7, metal=0.0, alpha=1.0):
    m, nt, bsdf = _new(name)
    set_color(bsdf, rgb, rough, metal)
    if alpha < 1.0:
        _inp(bsdf, "Alpha").default_value = alpha
        m.surface_render_method = "BLENDED"
    return m


def emission(name, rgb, strength=5.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*rgb, 1.0)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], nt.nodes["Material Output"].inputs[0])
    return m


def lamp_lens(name, rgb, strength=5.0, base=(0.2, 0.2, 0.2)):
    """Glossy lens whose emission strength can be keyframed (node 'Emission Strength')."""
    m, nt, bsdf = _new(name)
    set_color(bsdf, base, 0.15)
    _inp(bsdf, "Emission Color").default_value = (*rgb, 1.0)
    _inp(bsdf, "Emission Strength").default_value = strength
    return m


def glass(name="glass", tint=(0.08, 0.1, 0.12)):
    m, nt, bsdf = _new(name)
    set_color(bsdf, tint, 0.05, 0.0)
    _inp(bsdf, "Coat Weight").default_value = 1.0
    return m


def stripes(name, c1, c2, period=0.25, axis="X", angle_mix=True, rough=0.6, wear=0.25):
    """Hazard / chevron stripes in object space (diagonal when angle_mix)."""
    m, nt, bsdf = _new(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    a = sep.outputs[axis]
    s = _math(nt, "ADD", a, sep.outputs["Z"]) if angle_mix else a
    s = _math(nt, "DIVIDE", s, period)
    s = _math(nt, "FRACT", s)
    s = _math(nt, "GREATER_THAN", s, 0.5)
    col = _mix_rgb(nt, s, tuple(c1), tuple(c2))
    if wear > 0:
        nz = _noise(nt, 6.0, 8.0)
        r = _ramp(nt, nz.outputs["Fac"], 0.55, 0.7)
        col = _mix_rgb(nt, _math(nt, "MULTIPLY", r.outputs["Color"], wear), col, (0.25, 0.24, 0.22))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Roughness").default_value = rough
    return m


def worn_paint_line(name, rgb, wear=0.45, seed=0.0):
    """Ground paint: mostly opaque, worn by tyre-scuffed mottling and small chips (no large holes)."""
    m, nt, bsdf = _new(name)
    nz = _noise(nt, 9.0, 12.0, w=seed)
    mott = _ramp(nt, nz.outputs["Fac"], 0.3, 0.8).outputs["Color"]
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", mott, 0.35 * wear + 0.1), tuple(rgb), (0.28, 0.27, 0.25))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Roughness").default_value = 0.6
    chips = _noise(nt, 22.0, 6.0, w=seed + 5)
    a = _ramp(nt, chips.outputs["Fac"], 0.22 + 0.1 * wear, 0.26 + 0.1 * wear)
    nt.links.new(a.outputs["Color"], _inp(bsdf, "Alpha"))
    m.surface_render_method = "DITHERED"
    return m


def wrap_film(name="stretch_wrap", tint=(0.78, 0.8, 0.8)):
    m, nt, bsdf = _new(name)
    nz = _noise(nt, 8.0, 4.0)
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", nz.outputs["Fac"], 0.25), tuple(tint), (0.45, 0.45, 0.42))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Roughness").default_value = 0.22
    _inp(bsdf, "Coat Weight").default_value = 0.6
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.35
    nt.links.new(nz.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], _inp(bsdf, "Normal"))
    return m


def cloth(name, rgb, rough=0.85, reflective_bands=False, band_rgb=(0.75, 0.75, 0.72)):
    """Fabric. With reflective_bands, two retro-reflective bands by the 'rest_z' attribute."""
    m, nt, bsdf = _new(name)
    nz = _noise(nt, 25.0, 4.0)
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", nz.outputs["Fac"], 0.25), tuple(rgb), tuple(c * 0.6 for c in rgb))
    if reflective_bands:
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "rest_z"
        z = at.outputs["Fac"]
        b1 = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", z, 1.02), _math(nt, "LESS_THAN", z, 1.075))
        b2 = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", z, 1.20), _math(nt, "LESS_THAN", z, 1.255))
        band = _math(nt, "ADD", b1, b2)
        col = _mix_rgb(nt, band, col, tuple(band_rgb))
        rr = _math(nt, "SUBTRACT", rough, _math(nt, "MULTIPLY", band, 0.55))
        nt.links.new(rr, _inp(bsdf, "Roughness"))
        _inp(bsdf, "Metallic").default_value = 0.0
    else:
        _inp(bsdf, "Roughness").default_value = rough
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Sheen Weight").default_value = 0.4
    return m


def hivis(name, rgb):
    """Fluorescent vest: saturated base + slight self-emission (fluorescence) + reflective bands."""
    m = cloth(name, rgb, rough=0.7, reflective_bands=True)
    bsdf = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
    _inp(bsdf, "Emission Color").default_value = (*rgb, 1.0)
    _inp(bsdf, "Emission Strength").default_value = 0.06
    return m


def skin(name, rgb):
    m, nt, bsdf = _new(name)
    set_color(bsdf, rgb, 0.5)
    return m


def cardboard(name="cardboard", rgb=(0.42, 0.29, 0.16), carton_m=(0.4, 0.3, 0.3), tape=True):
    """Stacked cartons: brown with per-carton tone change, dark seams on a carton grid, light tape band."""
    m, nt, bsdf = _new(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    seams = None
    cells = []
    for ax, per in zip(("X", "Y", "Z"), carton_m):
        q = _math(nt, "DIVIDE", sep.outputs[ax], per)
        fr = _math(nt, "FRACT", q)
        cells.append(_math(nt, "FLOOR", q))
        s = _math(nt, "LESS_THAN", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", fr, 0.5)), 0.48)
        seams = s if seams is None else _math(nt, "MULTIPLY", seams, s)
    # per-carton random tone from a white-noise of the cell index
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    for i, c in enumerate(cells):
        nt.links.new(c, comb.inputs[i])
    wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn.noise_dimensions = "3D"
    nt.links.new(comb.outputs[0], wn.inputs["Vector"])
    tone = _ramp(nt, wn.outputs["Value"], 0.0, 1.0, (0.72, 0.72, 0.72, 1), (1.12, 1.08, 1.02, 1))
    col = _mix_rgb(nt, 1.0, tuple(rgb), tone.outputs["Color"], blend="MULTIPLY")
    nz = _noise(nt, 14.0, 6.0)
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", nz.outputs["Fac"], 0.25), col, (0.2, 0.14, 0.08))
    if tape:
        fz = _math(nt, "FRACT", _math(nt, "DIVIDE", sep.outputs["X"], carton_m[0]))
        band = _math(nt, "LESS_THAN", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", fz, 0.5)), 0.05)
        col = _mix_rgb(nt, _math(nt, "MULTIPLY", band, 0.5), col, (0.6, 0.5, 0.35))
    col = _mix_rgb(nt, _math(nt, "SUBTRACT", 1.0, seams), col, (0.05, 0.035, 0.02))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Roughness").default_value = 0.85
    return m


def floor(name: str, decal_img, extent, seed: float, wet_strength: float = 1.0, tile_m: float = 3.0,
          tone=(1.0, 1.0, 1.0)):
    """Warehouse concrete floor (Poly Haven concrete, UV in world metres) + a per-scenario decal atlas image
    (R tyre/rubber marks, G wet mask, B yellow paint, A white paint) mapped over `extent` (x0, x1, y0, y1).
    Saw-cut joints every 6 m, large-scale tone variation, worn paint with chips."""
    m, nt, bsdf = _new(name)
    files = tex_files("concrete")
    uv = nt.nodes.new("ShaderNodeUVMap")

    def tex(key, nc):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _img(files[key], nc)
        nt.links.new(uv.outputs[0], t.inputs["Vector"])
        return t

    diff, rough, nor = tex("diff", False), tex("rough", True), tex("nor_gl", True)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    # decal atlas lookup: uv = (xy - origin) / size
    x0, x1, y0, y1 = extent
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0)
    mp.inputs["Scale"].default_value = (1 / (x1 - x0), 1 / (y1 - y0), 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    dec = nt.nodes.new("ShaderNodeTexImage")
    dec.image = decal_img
    dec.interpolation = "Linear"
    dec.extension = "EXTEND"
    nt.links.new(mp.outputs[0], dec.inputs["Vector"])
    dsep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(dec.outputs["Color"], dsep.inputs[0])
    rub, wet, py, pw = dsep.outputs[0], dsep.outputs[1], dsep.outputs[2], dec.outputs["Alpha"]
    # base concrete: lighten (power-floated warehouse slab) + big-scale tone
    base = _mix_rgb(nt, 0.25, diff.outputs["Color"], (0.45, 0.45, 0.43))
    base = _mix_rgb(nt, 1.0, base, tuple(tone), blend="MULTIPLY")
    nz_big = _noise(nt, 0.06, 3.0, w=seed)
    big = _ramp(nt, nz_big.outputs["Fac"], 0.3, 0.7, (0.8, 0.8, 0.8, 1), (1.12, 1.12, 1.1, 1))
    col = _mix_rgb(nt, 1.0, base, big.outputs["Color"], blend="MULTIPLY")
    # scuffs: fine dark streaks
    nz_s = _noise(nt, 2.5, 10.0, w=seed + 2)
    sc = _ramp(nt, nz_s.outputs["Fac"], 0.62, 0.75).outputs["Color"]
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", sc, 0.25), col, (0.12, 0.115, 0.11))
    # saw-cut joints (6 m grid)
    j = None
    for ax in ("X", "Y"):
        fr = _math(nt, "FRACT", _math(nt, "DIVIDE", sep.outputs[ax], 6.0))
        g = _math(nt, "LESS_THAN", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", fr, 0.5)), 0.0012)
        j = g if j is None else _math(nt, "MAXIMUM", j, g)
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", j, 0.7), col, (0.05, 0.05, 0.05))
    # rubber marks (broken up by noise)
    nz_r = _noise(nt, 1.3, 8.0, w=seed + 4)
    rr = _math(nt, "MULTIPLY", rub, _ramp(nt, nz_r.outputs["Fac"], 0.35, 0.75).outputs["Color"])
    col = _mix_rgb(nt, _math(nt, "MINIMUM", _math(nt, "MULTIPLY", rr, 0.85), 0.8), col, (0.025, 0.024, 0.023))
    # paint with wear (chips + mottling)
    nz_p = _noise(nt, 11.0, 12.0, w=seed + 6)
    wear = _ramp(nt, nz_p.outputs["Fac"], 0.28, 0.42).outputs["Color"]
    pyw = _math(nt, "MULTIPLY", py, wear)
    pww = _math(nt, "MULTIPLY", pw, wear)
    col = _mix_rgb(nt, pyw, col, (0.78, 0.55, 0.03))
    col = _mix_rgb(nt, pww, col, (0.72, 0.72, 0.68))
    # wet: darker + glossy, flat normal in puddles
    wetf = _math(nt, "MULTIPLY", wet, wet_strength)
    col = _mix_rgb(nt, _math(nt, "MULTIPLY", wetf, 0.45), col, (0.0, 0.0, 0.0))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    r0 = _math(nt, "ADD", _math(nt, "MULTIPLY", rough.outputs["Color"], 0.55), 0.18)
    r0 = _math(nt, "SUBTRACT", r0, _math(nt, "MULTIPLY", _math(nt, "ADD", pyw, pww), 0.1))
    r1 = _math(nt, "MULTIPLY", r0, _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", wetf, 0.9)))
    nt.links.new(_math(nt, "MAXIMUM", r1, 0.03), _inp(bsdf, "Roughness"))
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(_math(nt, "SUBTRACT", 0.6, _math(nt, "MULTIPLY", wetf, 0.55)), nm.inputs["Strength"])
    nt.links.new(nm.outputs["Normal"], _inp(bsdf, "Normal"))
    return m


def mesh_panel(name="rack_mesh", rgb=(0.2, 0.21, 0.22), period=0.05):
    """Wire-mesh look (opaque base, darker holes) - visually open but blocks like the simulator assumes."""
    m, nt, bsdf = _new(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    a = _math(nt, "FRACT", _math(nt, "DIVIDE", _math(nt, "ADD", sep.outputs["X"], sep.outputs["Y"]), period))
    b = _math(nt, "FRACT", _math(nt, "DIVIDE", sep.outputs["Z"], period))
    wire = _math(nt, "MAXIMUM", _math(nt, "LESS_THAN", a, 0.15), _math(nt, "LESS_THAN", b, 0.15))
    col = _mix_rgb(nt, wire, (0.03, 0.03, 0.03), tuple(rgb))
    nt.links.new(col, _inp(bsdf, "Base Color"))
    _inp(bsdf, "Roughness").default_value = 0.6
    _inp(bsdf, "Metallic").default_value = 0.4
    return m


def set_linear(obj_or_data):
    ad = getattr(obj_or_data, "animation_data", None)
    if ad and ad.action:
        for fc in _fcurves(ad.action):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _fcurves(action):
    """Blender 5 layered actions: iterate all fcurves."""
    if hasattr(action, "fcurves") and action.fcurves:
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for cb in strip.channelbags:
                out.extend(cb.fcurves)
    return out
