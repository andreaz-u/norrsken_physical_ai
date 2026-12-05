"""Stage 9: floor warnability map and site interventions.

Geometric upper bound per 0.5 m cell (reference layout, cameras at 5 m):
  * seen                 : a person there is seen by at least one camera -> warnable (P / E)
  * unseen, V-covered    : unseen within 1 m (walking) of a forklift corridor -> V slows the forklift there
  * unseen, UNWARNABLE   : unseen and within (1 m, v_walk * t_req] walking distance of a corridor: a person
                           stepping out from here reaches the path in less than the required lead at nominal
                           speed, and V does not slow for it
  * unseen, far          : farther; the person is seen before they can reach the path
Corridors = the swept footprints (+ lateral margin) of every forklift route. t_req = t_react + v/a at v = 2.5 m/s.

Interventions (Cam-2 above the rack-end corner, Cam-DF on the dock-door frame, Cam-T inside the trailer, convex
mirror at the intersection = extra *driver* visibility, manned mode only; staging stacks moved 1.5 m back from
the lanes) are ranked by unwarnable floor area (m^2) and by near misses prevented (closed loop, eval/interventions).

    python site/danger_map.py        -> outputs/danger_map.json, outputs/danger_map.png
("site" is also a Python stdlib module, so the files in site/ run as scripts.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from hsutil import load_config, p, write_json
from sim import visibility as vis
from sim import world
from sim.kinematics import Path, camera_matrices, footprint_local, path_poses, rect_corners

V_REF = 2.5


def reference_layout(cfg, move_stacks_m: float = 0.0):
    rng = np.random.default_rng(4242)
    lay = world.sample_layout(rng, cfg)
    lay["rack_h"] = 6.5
    if move_stacks_m:
        lay = json.loads(json.dumps(lay))
        for s in lay["stacks"]:
            if s["kind"] != "staging":
                continue
            b = s["box"]
            cy = 0.5 * (b[2] + b[3])
            # push away from the dock lane / cross-aisle (y) and from the vertical legs (x)
            dy = -move_stacks_m if cy < world.DOCK_LANE_Y else move_stacks_m
            if cy > 18.2:
                dy = -move_stacks_m
            b[2] += dy
            b[3] += dy
    return lay


def cameras(cfg, names, h=5.0):
    C = cfg["cameras"]
    raw = world.camera_poses(np.random.default_rng(1), cfg, heights={"cam_A": h, "cam_D": h})
    raw["cam_X"]["pos"][2] = h
    raw["mirror_A"] = dict(name="mirror_A", pos=[-1.9, 22.1, 2.6], target=[-6.0, 24.5, 0.8], focal_mm=3.2)
    return [camera_matrices(raw[n], C["width_px"], C["height_px"], C["sensor_width_mm"]) for n in names]


def corridor_mask(grid, cfg):
    F = cfg["forklift"]
    m = np.zeros((grid.ny, grid.nx), bool)
    lat = cfg["zone"]["lateral_margin_m"]
    for name, R in world.ROUTES.items():
        path = Path(R["wps"], 2.4)
        xs, ys, hs, _ = path_poses(path, 0.0, path.length, R["dir"], step=0.25)
        rect = footprint_local(F, True, lateral=lat)
        for k in range(0, len(xs)):
            c = rect_corners(xs[k], ys[k], hs[k], rect)
            x0, x1, y0, y1 = c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()
            sel = (grid.X >= x0) & (grid.X <= x1) & (grid.Y >= y0) & (grid.Y <= y1)
            if not sel.any():
                continue
            from sim.kinematics import signed_dist_rect
            d = signed_dist_rect(grid.X[sel], grid.Y[sel], xs[k], ys[k], hs[k], rect)
            sub = np.zeros(sel.sum(), bool)
            sub[d <= 0] = True
            mm = m[sel]
            m[sel] = mm | sub
    return m


def warnability(cfg, cam_names, layout, res=0.5):
    grid = vis.Grid("ALL", res)
    P = cfg["person"]
    cams = cameras(cfg, cam_names)
    walk = vis.walkable_mask(grid, layout)
    seen = vis.seen_map(grid, cams, layout, P["probe_heights_m"], P["visible_frac"])
    corr = corridor_mask(grid, cfg) & walk
    Z = cfg["zone"]
    t_req = Z["t_react_s"] + V_REF / Z["a_brake_mps2"]
    d_req = cfg["person"]["speed_mps"][1] * t_req
    D = vis.reach_distance(corr, walk, res, d_req + 2.0)
    unseen = walk & ~seen
    cls = np.zeros(walk.shape, int)                    # 0 not relevant
    near = D <= d_req + 2.0
    cls[walk & seen & near] = 1                        # seen
    cls[unseen & (D <= 1.0)] = 2                       # V-covered
    cls[unseen & (D > 1.0) & (D <= d_req)] = 3         # unwarnable
    cls[unseen & (D > d_req) & near] = 4               # unseen far
    area = res * res
    seg = np.where(grid.X < world.SEGMENT_X["AISLE"][1], "AISLE", "DOCK")
    stats = {s: dict(unwarnable_m2=float(((cls == 3) & (seg == s)).sum() * area),
                     v_covered_m2=float(((cls == 2) & (seg == s)).sum() * area),
                     seen_m2=float(((cls == 1) & (seg == s)).sum() * area)) for s in ("AISLE", "DOCK")}
    stats["total_unwarnable_m2"] = stats["AISLE"]["unwarnable_m2"] + stats["DOCK"]["unwarnable_m2"]
    stats["total_v_covered_m2"] = stats["AISLE"]["v_covered_m2"] + stats["DOCK"]["v_covered_m2"]
    return grid, cls, stats, dict(t_req=t_req, d_req=d_req)


INTERVENTIONS = {
    "baseline": dict(cams=["cam_A", "cam_X", "cam_D"], move=0.0, label="Current cameras"),
    "cam_2": dict(cams=["cam_A", "cam_X", "cam_D", "cam_2"], move=0.0, label="Cam-2 above the rack-end corner"),
    "cam_DF": dict(cams=["cam_A", "cam_X", "cam_D", "cam_DF"], move=0.0, label="Camera on the dock-door frame"),
    "cam_T": dict(cams=["cam_A", "cam_X", "cam_D", "cam_T"], move=0.0, label="Camera inside the trailer"),
    "move_stacks": dict(cams=["cam_A", "cam_X", "cam_D"], move=1.5, label="Staging stacks moved 1.5 m back"),
    "mirror": dict(cams=["cam_A", "cam_X", "cam_D", "mirror_A"], move=0.0,
                   label="Convex mirror at the intersection (driver only)"),
}


def main():
    cfg = load_config()
    out = {}
    maps = {}
    for k, iv in INTERVENTIONS.items():
        lay = reference_layout(cfg, iv["move"])
        grid, cls, stats, meta = warnability(cfg, iv["cams"], lay)
        out[k] = dict(label=iv["label"], **stats)
        maps[k] = (grid, cls, lay)
        print(k, stats["total_unwarnable_m2"], flush=True)
    out["meta"] = meta
    write_json(p("outputs/danger_map.json"), out)
    np.savez_compressed(p("outputs/danger_map_cls.npz"), **{k: v[1] for k, v in maps.items()})
    # figure: baseline vs best camera option
    from viz.plan import draw_cams, draw_static, setup
    from viz.style import C, fonts
    fonts()
    best = min((k for k in INTERVENTIONS if k != "baseline"), key=lambda k: out[k]["total_unwarnable_m2"])
    fig, axs = plt.subplots(1, 2, figsize=(22, 7.2))
    cmap = matplotlib.colors.ListedColormap(["#00000000", "#1F3A4A", C["amber"], C["red"], "#3A4458"])
    for ax, k in zip(axs, ["baseline", best]):
        grid, cls, lay = maps[k]
        setup(ax)
        ax.imshow(cls, extent=(grid.x0, grid.x1, grid.y0, grid.y1), origin="lower", cmap=cmap, vmin=-0.5, vmax=4.5,
                  interpolation="nearest", alpha=0.9, zorder=2)
        draw_static(ax, lay, labels=False, alpha=0.9)
        cams_all = {c["name"]: c for c in cameras(cfg, INTERVENTIONS[k]["cams"])}
        draw_cams(ax, cams_all, list(cams_all))
        vc = out[k]["AISLE"]["v_covered_m2"] + out[k]["DOCK"]["v_covered_m2"]
        ax.set_title(f"{INTERVENTIONS[k]['label']}: unwarnable {out[k]['total_unwarnable_m2']:.0f} m² · V slows on {vc:.0f} m²",
                     color=C["paper"], fontsize=13)
    import matplotlib.patches as mp
    hs = [mp.Patch(color="#1F3A4A", label="seen by a camera"), mp.Patch(color=C["amber"], label="unseen, V slows for it"),
          mp.Patch(color=C["red"], label="unseen, too close to warn in time"), mp.Patch(color="#3A4458", label="unseen, far")]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=11, labelcolor=C["paper"])
    fig.suptitle("SIMULATED · Danger map: where a hidden person could reach the forklift's path before it can react",
                 color=C["paper"], fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(p("outputs/danger_map.png"), dpi=120)
    fig.savefig(p("outputs/danger_map.svg"))
    out["best_option"] = best
    write_json(p("outputs/danger_map.json"), out)
    print("best", best)


if __name__ == "__main__":
    main()
