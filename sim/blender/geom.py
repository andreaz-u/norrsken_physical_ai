"""Geometry helpers for the Blender builders (runs inside Blender).

`Batch` merges many boxes / cylinders into ONE mesh object with per-face material indices: racks, pallets
and walls become a handful of objects, which keeps EEVEE draw calls and build time low.

Mask encoding (Workbench flat object colour, Raw view transform, no dithering, no AA):
    R = class code, G = instance.  Decoded by tools/render_queue.decode_mask into a uint16 id image:
    0 background, 1 forklift body (incl. mast, guard, driver), 2 forks + carriage, 3 pallet/load on the forks,
    100 + k person with scenario person id k, 1000 + j staging/hide pallet unit j.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector

MASK_R = {"forklift": 40, "forks": 80, "load": 120, "person": 160, "pallet": 200}


def mask_rgba(kind: str, inst: int = 0):
    """Object colour that comes out of the Raw-view Workbench pass as exact bytes (R=class, G=instance)."""
    return (MASK_R[kind] / 255.0, (inst % 256) / 255.0, 0.0, 1.0)


def set_mask(objs, kind: str, inst: int = 0):
    for ob in objs:
        ob.color = mask_rgba(kind, inst)
        ob["mask"] = f"{kind}:{inst}"


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


# ----------------------------------------------------------------------------- batched mesh

_BOX_F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


class Batch:
    """Accumulates quads/boxes; `build()` returns one object (origin at world 0 unless parent frame given)."""

    def __init__(self):
        self.v: list = []
        self.f: list = []
        self.m: list = []
        self.smooth: list = []

    def box(self, xmin, xmax, ymin, ymax, zmin, zmax, mi=0, rot_z=0.0, about=(0.0, 0.0)):
        if xmax <= xmin or ymax <= ymin or zmax <= zmin:
            return
        P = np.array([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin],
                      [xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax]], float)
        if rot_z:
            c, s = math.cos(rot_z), math.sin(rot_z)
            dx, dy = P[:, 0] - about[0], P[:, 1] - about[1]
            P[:, 0], P[:, 1] = about[0] + c * dx - s * dy, about[1] + s * dx + c * dy
        o = len(self.v)
        self.v.extend(P.tolist())
        for q in _BOX_F:
            self.f.append(tuple(o + i for i in q))
            self.m.append(mi)
            self.smooth.append(False)

    def quad(self, pts, mi=0):
        o = len(self.v)
        self.v.extend([list(p) for p in pts])
        self.f.append(tuple(o + i for i in range(len(pts))))
        self.m.append(mi)
        self.smooth.append(False)

    def cyl(self, r, x0, x1_or_h, center, axis="Z", mi=0, seg=12, r2=None):
        """Cylinder along an axis. center=(cx,cy,cz) of the base; length x1_or_h."""
        r2 = r if r2 is None else r2
        L = x1_or_h
        o = len(self.v)
        ang = np.linspace(0, 2 * math.pi, seg, endpoint=False)
        ring0, ring1 = [], []
        for a in ang:
            u, w = math.cos(a), math.sin(a)
            if axis == "Z":
                ring0.append((center[0] + r * u, center[1] + r * w, center[2]))
                ring1.append((center[0] + r2 * u, center[1] + r2 * w, center[2] + L))
            elif axis == "X":
                ring0.append((center[0], center[1] + r * u, center[2] + r * w))
                ring1.append((center[0] + L, center[1] + r2 * u, center[2] + r2 * w))
            else:
                ring0.append((center[0] + r * u, center[1], center[2] + r * w))
                ring1.append((center[0] + r2 * u, center[1] + L, center[2] + r2 * w))
        self.v.extend(ring0 + ring1)
        for i in range(seg):
            j = (i + 1) % seg
            self.f.append((o + i, o + j, o + seg + j, o + seg + i))
            self.m.append(mi)
            self.smooth.append(True)
        self.f.append(tuple(o + i for i in range(seg))[::-1])
        self.m.append(mi)
        self.smooth.append(False)
        self.f.append(tuple(o + seg + i for i in range(seg)))
        self.m.append(mi)
        self.smooth.append(False)

    def build(self, name, mats, coll="static", parent=None, uv_world=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.update()
        if len(me.polygons):
            me.polygons.foreach_set("material_index", self.m)
            me.polygons.foreach_set("use_smooth", self.smooth)
        for m in mats:
            me.materials.append(m)
        if uv_world:
            _uv_world(me, uv_world)
        ob = bpy.data.objects.new(name, me)
        collection(coll).objects.link(ob)
        if parent is not None:
            ob.parent = parent
        return ob

    def __len__(self):
        return len(self.f)


def _uv_world(me, tile):
    uvl = me.uv_layers.new(name="UVMap")
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vi = np.zeros(len(me.loops), int)
    me.loops.foreach_get("vertex_index", vi)
    uv = co[vi][:, :2] / tile
    uvl.data.foreach_set("uv", uv.ravel())


# ----------------------------------------------------------------------------- single objects

def box(name, xmin, xmax, ymin, ymax, zmin, zmax, mat=None, coll="static", parent=None, bevel=0.0):
    b = Batch()
    cx, cy, cz = (xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2
    b.box(xmin - cx, xmax - cx, ymin - cy, ymax - cy, zmin - cz, zmax - cz)
    ob = b.build(name, [mat] if mat else [], coll, parent)
    ob.location = (cx, cy, cz)
    if bevel > 0:
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
    return ob


def plane(name, xmin, xmax, ymin, ymax, z, mat=None, uv_tile=None, coll="static"):
    b = Batch()
    b.quad([(xmin, ymin, z), (xmax, ymin, z), (xmax, ymax, z), (xmin, ymax, z)])
    return b.build(name, [mat] if mat else [], coll, uv_world=uv_tile)


def text(name, body, loc, size, mat, rot=(math.pi / 2, 0, 0), coll="static", align="CENTER", extrude=0.004):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.extrude = extrude
    ob = bpy.data.objects.new(name, cu)
    ob.location = loc
    ob.rotation_euler = rot
    cu.materials.append(mat)
    collection(coll).objects.link(ob)
    return ob


def empty(name, coll="static", parent=None):
    ob = bpy.data.objects.new(name, None)
    collection(coll).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def sphere(name, r, loc, mat=None, coll="static", parent=None, seg=12, scale=(1, 1, 1)):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=max(seg // 2, 4), radius=r)
    for v in bm.verts:
        v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    if mat:
        me.materials.append(mat)
    collection(coll).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def spot(name, loc, target, energy, color, size_deg=80, blend=0.4, radius=0.15, shadow=True, coll="lights",
         parent=None):
    ld = bpy.data.lights.new(name, "SPOT")
    ld.use_shadow = shadow
    ld.energy = energy
    ld.color = color
    ld.spot_size = math.radians(size_deg)
    ld.spot_blend = blend
    ld.shadow_soft_size = radius
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    collection(coll).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def area(name, loc, size_xy, energy, color, shadow=True, coll="lights", rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size_xy
    ld.energy = energy
    ld.color = color
    ld.use_shadow = shadow
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = rot
    collection(coll).objects.link(ob)
    return ob


def kelvin(k):
    """Approximate blackbody RGB (linear) for 1500-9000 K."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5 * math.log(t - 10) - 305.0)
    return tuple(max(0.0, min(1.0, c / 255.0)) ** 2.2 for c in (r, g, b))
