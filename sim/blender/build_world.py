"""Static warehouse from sim.world + a scenario layout (runs inside Blender).

Single source of geometry: sim/world.py (imported here; repo root is on sys.path). Occluders are built at the
simulator's boxes: rack rows (racks.py), walls with the dock-door opening and lintel, trailer shell (dock.py),
staging / hide / trailer-load stacks (pallet units filling layout.stacks boxes exactly). Additions that do
not exist in the simulator are only (a) flush with walls/floor, (b) above 8 m (roof, lights), or (c) in the
south hall (y < -6) / outside, where they can never sit between a camera and a person.
"""
from __future__ import annotations

import math

import bpy
import numpy as np

from sim import world
from sim.kinematics import Path
from sim.blender import dock as D
from sim.blender import materials as M
from sim.blender import racks as R
from sim.blender.geom import Batch, box, collection, plane, set_mask, text

FLOOR_EXT = (-11.3, 32.3, -24.0, 29.3)      # x0, x1, y0, y1 of the interior slab
ROOF_Z = 9.0
ATLAS_RES = 0.025                            # m per decal-atlas pixel


# ============================================================================= floor decal atlas (numpy)

def _blur(a, sigma_px):
    if sigma_px <= 0.3:
        return a
    r = int(3 * sigma_px) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_px) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, a)


class Atlas:
    def __init__(self, ext=FLOOR_EXT, res=ATLAS_RES):
        self.x0, self.x1, self.y0, self.y1 = ext
        self.res = res
        self.W = int(round((self.x1 - self.x0) / res))
        self.H = int(round((self.y1 - self.y0) / res))
        self.ch = np.zeros((4, self.H, self.W), np.float32)

    def ij(self, x, y):
        return ((np.asarray(y) - self.y0) / self.res).astype(int), ((np.asarray(x) - self.x0) / self.res).astype(int)

    def rect(self, c, xmin, xmax, ymin, ymax, val=1.0):
        i0, j0 = self.ij(xmin, ymin)
        i1, j1 = self.ij(xmax, ymax)
        i0, i1 = max(0, i0), min(self.H, i1)
        j0, j1 = max(0, j0), min(self.W, j1)
        if i1 > i0 and j1 > j0:
            self.ch[c, i0:i1, j0:j1] = np.maximum(self.ch[c, i0:i1, j0:j1], val)

    def outline(self, c, xmin, xmax, ymin, ymax, w=0.1, inside=True):
        o = 0.0 if inside else w
        self.rect(c, xmin - o, xmax + o, ymin - o, ymin - o + w)
        self.rect(c, xmin - o, xmax + o, ymax + o - w, ymax + o)
        self.rect(c, xmin - o, xmin - o + w, ymin - o, ymax + o)
        self.rect(c, xmax + o - w, xmax + o, ymin - o, ymax + o)

    def splat(self, c, x, y, w):
        i, j = self.ij(x, y)
        ok = (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)
        np.add.at(self.ch[c], (i[ok], j[ok]), w[ok] if np.ndim(w) else w)

    def image(self, name):
        img = bpy.data.images.new(name, self.W, self.H, alpha=True, float_buffer=False)
        img.colorspace_settings.name = "Non-Color"
        px = np.clip(np.moveaxis(self.ch, 0, -1), 0, 1).astype(np.float32)
        img.pixels.foreach_set(px.ravel())
        img.pack()
        return img


def floor_atlas(layout, rng) -> Atlas:
    A = Atlas()
    # --- R: rubber marks along every forklift route (front and rear wheel tracks) + random skids
    for rname, R_ in world.ROUTES.items():
        use = rng.uniform(0.3, 1.0)
        for rad in (1.8, 2.4, 3.0):
            P = Path(R_["wps"], rad, ds=0.02, extend_m=0.0)
            n = P.n_main
            x, y, psi = P.x[:n], P.y[:n], P.psi[:n]
            hd = psi if R_["dir"] > 0 else psi + math.pi
            nx, ny = -np.sin(hd), np.cos(hd)
            for (ax, off) in ((0.0, 0.43), (0.0, -0.43), (-1.5, 0.38), (-1.5, -0.38)):
                X = x + ax * np.cos(hd) + off * nx
                Y = y + ax * np.sin(hd) + off * ny
                A.splat(0, X, Y, use * 0.35 * rng.uniform(0.5, 1.0))
    for _ in range(int(rng.integers(6, 14))):          # skid arcs
        cx, cy = rng.uniform(-10, 31), rng.uniform(0, 28)
        r = rng.uniform(1.0, 4.0)
        a0 = rng.uniform(0, 2 * math.pi)
        a = a0 + np.linspace(0, rng.uniform(0.4, 1.4), 300)
        A.splat(0, cx + r * np.cos(a), cy + r * np.sin(a), rng.uniform(0.3, 0.8))
    A.ch[0] = np.clip(_blur(A.ch[0], 1.6) * 3.0, 0, 1)
    # --- G: wet patch near the door (noisy edge) + a couple of small spills
    wp = layout.get("wet_patch") if layout.get("wet") else None
    if wp:
        m = np.zeros((A.H, A.W), np.float32)
        tmp = A.ch[1].copy()
        A.ch[1][:] = 0
        A.rect(1, wp[0], wp[1], wp[2], wp[3])
        m = A.ch[1].copy()
        A.ch[1] = tmp
        # blobby noise from random gaussians
        i, j = np.mgrid[0:A.H:8, 0:A.W:8]
        nz = np.zeros(i.shape, np.float32)
        for _ in range(40):
            cx, cy = rng.uniform(wp[0], wp[1]), rng.uniform(wp[2], wp[3])
            ci, cj = A.ij(cx, cy)
            s = rng.uniform(0.6, 2.0) / A.res
            nz += np.exp(-((i - ci) ** 2 + (j - cj) ** 2) / (2 * s * s))
        nz = np.kron(nz, np.ones((8, 8), np.float32))[:A.H, :A.W]
        wet = _blur(m, 25) * np.clip(nz * 1.2, 0, 1)
        A.ch[1] = np.maximum(A.ch[1], np.clip(wet * 1.6, 0, 1))
    # --- B: yellow paint: walkways, rack-front lines, hatching in front of the dock, stack bays
    for wk in world.walkway_rects():
        A.outline(2, wk["xmin"], wk["xmax"], wk["ymin"], wk["ymax"], 0.1)
    # walkway crossing stripes where the dock walkway meets the north walkway
    for k in range(10):
        y0 = world.DOCK_WALKWAY["ymin"] + 0.2 + k * 1.0
        if y0 + 0.5 < world.DOCK_WALKWAY["ymax"]:
            A.rect(2, world.DOCK_WALKWAY["xmin"] + 0.25, world.DOCK_WALKWAY["xmax"] - 0.25, y0, y0 + 0.08, 0.6)
    for (x0, x1) in world.RACK_ROWS.values():
        for (ya, yb) in ((world.RACK_Y[0], world.RACK_Y[1]), (-21.0, -7.0)):
            A.rect(2, x0 - 0.22, x0 - 0.12, ya, yb)
            A.rect(2, x1 + 0.12, x1 + 0.22, ya, yb)
    L = world.LEVELLER
    xs = np.arange(L["xmin"] - 1.0, L["xmin"], 0.025)
    for x in xs:   # hazard hatching (diagonal stripes) in front of the leveller
        ys = np.arange(L["ymin"], L["ymax"], 0.025)
        band = ((x + ys) / 0.3) % 1.0 < 0.5
        A.splat(2, np.full(band.sum(), x), ys[band], 1.0)
    A.ch[2] = np.clip(A.ch[2], 0, 1)
    # --- A: white paint: stop lines at the aisle mouths, fence areas, pallet bays around staging stacks
    for nm, (a0, a1) in world.AISLES.items():
        A.rect(3, a0 + 0.1, a1 - 0.1, world.RACK_Y[1] + 0.25, world.RACK_Y[1] + 0.45)
    for seg in ("AISLE", "DOCK"):
        for f in world.fence_rects(seg):
            A.outline(3, f["xmin"], min(f["xmax"], 31.9), f["ymin"], f["ymax"], 0.06)
    for s in layout["stacks"]:
        if s["kind"] in ("staging", "hide"):
            b = s["box"]
            A.outline(3, b[0], b[1], b[2], b[3], 0.06, inside=False)
    return A


# ============================================================================= building shell

def build_shell(rng, open_side_door: bool):
    B, t = world.BUILDING, world.WALL_T
    x0, x1, y0, y1 = FLOOR_EXT
    H = 9.0
    clad_tint = [(0.82, 0.83, 0.84), (0.7, 0.72, 0.74), (0.78, 0.76, 0.72)][int(rng.integers(0, 3))]
    mats = {
        "panel": M.pbr_box("wall_panel", "wall_metal", 1.2, tint=clad_tint, dirt=0.25, bump=0.3),
        "plinth": M.pbr_box("wall_plinth", "concrete", 2.0, tint=(0.75, 0.75, 0.73), dirt=0.4),
        "roof": M.paint("roof_sheet", (0.32, 0.33, 0.35), 0.6, 0.4, dirt=0.2, grad_dirt=False, ribs=("Y", 0.3)),
        "girder": M.paint("roof_girder", (0.4, 0.42, 0.44), 0.5, 0.6, dirt=0.2, grad_dirt=False),
        "rail": M.stripes("wall_rail", (0.92, 0.7, 0.03), (0.04, 0.04, 0.04), period=0.4, angle_mix=False, axis="X"),
        "window": M.emission("window_band", (0.55, 0.62, 0.72), 0.0),
        "door": M.paint("pers_door", (0.4, 0.42, 0.45), 0.45, 0.4, dirt=0.25),
        "cabinet": M.paint("cabinet", (0.75, 0.75, 0.72), 0.45, 0.3, dirt=0.25),
        "red": M.paint("extinguisher", (0.7, 0.03, 0.02), 0.35, 0.1, dirt=0.1, grad_dirt=False),
    }
    order = list(mats)
    mi = {k: i for i, k in enumerate(order)}
    b = Batch()
    DR = world.DOOR
    side_open = list(D.OPEN_DOORS) if open_side_door else []

    def wall_x(xa, xb, ya, yb):   # wall slab along y at x in [xa, xb], with plinth + panels
        b.box(xa, xb, ya, yb, 0.0, 1.2, mi["plinth"])
        b.box(xa, xb, ya, yb, 1.2, H, mi["panel"])

    def wall_y(xa, xb, ya, yb):
        b.box(xa, xb, ya, yb, 0.0, 1.2, mi["plinth"])
        b.box(xa, xb, ya, yb, 1.2, H, mi["panel"])

    wall_x(B["xmin"] - t, B["xmin"], y0, B["ymax"] + t)           # west (continues south)
    wall_y(B["xmin"] - t, B["xmax"] + t, B["ymax"], B["ymax"] + t)  # north
    wall_y(x0, x1, y0 - t, y0)                                     # far south wall of the south hall
    # east wall: segments around the main door (and an optional open side door), lintels above
    xe0, xe1 = B["xmax"], B["xmax"] + t
    cuts = [(DR["ymin"], DR["ymax"])]
    for so in side_open:
        cuts.append((so - D.DOOR_W / 2, so + D.DOOR_W / 2))
    cuts.sort()
    ya = y0
    for (c0, c1) in cuts:
        wall_x(xe0, xe1, ya, c0)
        b.box(xe0, xe1, c0, c1, DR["height"], H, mi["panel"])
        ya = c1
    wall_x(xe0, xe1, ya, B["ymax"] + t)
    # high window bands (polycarbonate): south wall and upper east wall; dark at night
    b.box(x0 + 1.0, x1 - 1.0, y0 - 0.02, y0 + 0.01, 5.5, 7.0, mi["window"])
    b.box(xe0 - 0.01, xe0 + 0.02, -20.0, -2.0, 5.5, 7.0, mi["window"])
    # roof + girders every 6 m + purlins
    b.box(x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5, ROOF_Z, ROOF_Z + 0.2, mi["roof"])
    for gx in np.arange(-9.0, 32.0, 6.0):
        b.box(gx - 0.12, gx + 0.12, y0, y1, ROOF_Z - 0.75, ROOF_Z, mi["girder"])
    for gy in np.arange(y0 + 3.0, y1, 3.0):
        b.box(x0, x1, gy - 0.05, gy + 0.05, ROOF_Z - 0.2, ROOF_Z, mi["girder"])
    # yellow wall-protection rail along the north wall (flush, 6 cm)
    b.box(B["xmin"], B["xmax"], B["ymax"] - 0.06, B["ymax"], 0.25, 0.45, mi["rail"])
    # personnel door + exit sign in the north wall
    pdx = world.PERSON_DOOR["x"]
    b.box(pdx - 0.5, pdx + 0.5, B["ymax"] - 0.03, B["ymax"], 0.0, 2.1, mi["door"])
    # wall cabinets / extinguishers (flush with walls, < 0.2 m deep)
    for x in (-8.0, 6.0, 20.0):
        b.box(x - 0.4, x + 0.4, B["ymax"] - 0.15, B["ymax"], 1.2, 2.0, mi["cabinet"])
        b.box(x + 0.7, x + 0.9, B["ymax"] - 0.15, B["ymax"], 0.9, 1.4, mi["red"])
    for y in (2.0, 12.0):
        b.box(B["xmin"], B["xmin"] + 0.15, y - 0.1, y + 0.1, 0.9, 1.4, mi["red"])
    ob = b.build("shell", [mats[k] for k in order], "static")
    exit_m = M.emission("exit_sign", (0.05, 0.9, 0.25), 6.0)
    box("exit_sign", pdx - 0.2, pdx + 0.2, B["ymax"] - 0.05, B["ymax"], 2.3, 2.5, exit_m)
    box("exit_sign_w", B["xmin"], B["xmin"] + 0.05, 10.0 - 0.2, 10.0 + 0.2, 2.6, 2.8, exit_m)
    return {"obj": ob, "mats": mats}


def build_floor(layout, rng):
    A = floor_atlas(layout, rng)
    img = A.image("floor_atlas")
    tone = [(1.0, 1.0, 1.0), (1.02, 1.0, 0.96), (0.95, 0.97, 1.0)][int(rng.integers(0, 3))]
    m = M.floor("floor", img, FLOOR_EXT, seed=float(rng.uniform(0, 100)), tone=tone)
    x0, x1, y0, y1 = FLOOR_EXT
    fl = plane("floor", x0, x1, y0, y1, 0.0, m, uv_tile=3.0)
    # floor text on the walkway (Swedish: 'pedestrian walkway')
    pm = M.worn_paint_line("floor_text", (0.8, 0.58, 0.03), 0.5, seed=float(rng.uniform(0, 50)))
    for x in (-6.0, 6.0, 18.0):
        text(f"gangbana_{x}", "GÅNGBANA", (x, 28.1, 0.003), 0.38, pm, rot=(0, 0, 0), extrude=0.0)
    return fl


def build_stacks(layout, rng, rack_mats):
    """Pallet units exactly filling the layout's stack boxes. Each unit is its own object with a pallet mask id."""
    objs = []
    for si, s in enumerate(layout["stacks"]):
        units = D.build_pallet_units(s["box"], rng, rack_mats["wood"], rack_mats, f"stack{si}_{s['kind']}")
        objs += units
    for j, ob in enumerate(objs):
        set_mask([ob], "pallet", j + 1)
    return objs


def build_static(sc, rng, open_side_door=False, south_hall=True):
    layout = sc["layout"]
    for c in ("static", "racks", "stacks", "lights", "forklift", "person"):
        collection(c)
    build_floor(layout, rng)
    shell = build_shell(rng, open_side_door)
    rack_objs, rack_mats = R.build_racks(layout, rng, south_hall=south_hall)
    dock = D.build_dock(layout, rng, open_side_door=open_side_door)
    stacks = build_stacks(layout, rng, rack_mats)
    return {"shell": shell, "racks": rack_objs, "rack_mats": rack_mats, "dock": dock, "stacks": stacks}
