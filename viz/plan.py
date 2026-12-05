"""Top-down floor plan: racks, stacks, walkways, fences, routes, cameras and unseen space (hatched).

    python -m viz.plan --check            # outputs/sampler_check.png (envelopes, unseen, conflict points)
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np

from hsutil import ROOT, load_config, p
from sim import visibility as vis
from sim import world
from sim.kinematics import Path, footprint_local, path_poses, rect_corners
from viz.style import C, fonts

fonts()


def draw_static(ax, layout, seg=None, alpha=1.0, labels=True):
    for bx, tag in world.all_boxes(layout):
        if tag.startswith("trailer_roof") or tag == "wall_E_lintel":
            continue
        col = C["line"] if tag.startswith("wall") else ("#3B4F75" if tag.startswith("rack") else
                                                        ("#8A6D3B" if "stack" in tag else "#5C6B82"))
        ax.add_patch(mp.Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fc=col, ec="none", alpha=alpha, zorder=3))
    for r in world.walkway_rects():
        ax.add_patch(mp.Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                                  fc="none", ec="#D9C24A", lw=1.0, ls="-", hatch="////", alpha=0.35, zorder=2))
    T = world.TRAILER
    ax.add_patch(mp.Rectangle((T["xmin"], T["ymin"]), T["xmax"] - T["xmin"], T["ymax"] - T["ymin"], fc="#1A2538",
                              ec=C["line"], lw=1, zorder=1))
    if labels:
        ax.text(0, 1.0, "main aisle", color=C["muted"], ha="center", fontsize=7, zorder=6)
        ax.text(-5.8, 1.0, "west aisle", color=C["muted"], ha="center", fontsize=7, zorder=6)
        ax.text(38.8, 16.0, "trailer", color=C["muted"], ha="center", va="center", fontsize=8, zorder=6)
        ax.text(20, 28.1, "walkway", color="#D9C24A", ha="center", va="center", fontsize=7, zorder=6)


def draw_unseen(ax, grid, unseen, color="#AEBBCC", alpha=0.5, hatch="xxx"):
    m = np.ma.masked_where(~unseen, np.ones_like(unseen, float))
    ax.contourf(grid.X, grid.Y, unseen.astype(float), levels=[0.5, 1.5], colors="none", hatches=[hatch], zorder=2)
    ax.imshow(m, extent=(grid.x0, grid.x1, grid.y0, grid.y1), origin="lower", cmap=matplotlib.colors.ListedColormap([color]),
              alpha=alpha * 0.35, zorder=1, interpolation="nearest")


def draw_cams(ax, cams, names):
    for n in names:
        c = cams[n]
        x, y = c["pos"][:2]
        tx, ty = c["target"][:2]
        a = math.atan2(ty - y, tx - x)
        ax.plot([x], [y], marker="o", color=C["amber"], ms=5, zorder=8)
        ax.arrow(x, y, 1.6 * math.cos(a), 1.6 * math.sin(a), color=C["amber"], width=0.05, zorder=8)
        ax.text(x, y + 0.6, n.replace("cam_", "Cam-"), color=C["amber"], fontsize=7, ha="center", zorder=8)


def setup(ax, seg=None):
    ax.set_facecolor(C["ink"])
    ax.set_aspect("equal")
    if seg == "AISLE":
        ax.set_xlim(-11.5, 12.5)
    elif seg == "DOCK":
        ax.set_xlim(9.5, 46.5)
    else:
        ax.set_xlim(-11.5, 46.5)
    ax.set_ylim(-0.5, 29.5)
    ax.tick_params(colors=C["muted"], labelsize=7)
    for s in ax.spines.values():
        s.set_color(C["line"])


def check(n_per_family=1):
    cfg = load_config()
    idx = __import__("pandas").read_csv(p("data/scenarios/index.csv"))
    fams = sorted(idx.family.unique(), key=lambda f: (f[0] != "S", f))
    fig, axs = plt.subplots(4, 4, figsize=(24, 15), facecolor=C["ink"])
    for ax, fam in zip(axs.flat, fams):
        sid = int(idx[idx.family == fam].id.iloc[0])
        sc = json.loads((ROOT / f"data/scenarios/scenario_{sid:05d}.json").read_text())
        seg = sc["segment"]
        setup(ax, seg)
        grid = vis.Grid(seg, 0.25)
        cams = [sc["cameras"][c] for c in sc["base_cams"]]
        seen = vis.seen_map(grid, cams, sc["layout"], cfg["person"]["probe_heights_m"], cfg["person"]["visible_frac"])
        walk = vis.walkable_mask(grid, sc["layout"])
        draw_unseen(ax, grid, (~seen) & walk)
        draw_static(ax, sc["layout"], labels=False)
        for r in world.FENCES[seg]:
            ax.add_patch(mp.Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"], fc="none",
                                      ec=C["teal"], lw=1.2, ls="--", zorder=4))
        draw_cams(ax, sc["cameras"], sc["base_cams"])
        fl = sc["forklift"]
        ax.plot(fl["x"], fl["y"], color=C["paper"], lw=1, zorder=5)
        # true stopping envelope at the event (or mid-window)
        L = sc["labels"]
        i = int(round((L["t_event"] if L["t_event"] is not None else sc["t"][len(sc["t"]) // 2]) * sc["hz"]))
        i = max(min(i - int(1.0 * sc["hz"]), len(sc["t"]) - 1), 0)
        R = world.ROUTES[sc["route"]]
        path = Path(R["wps"], sc["params"]["radius"])
        xs, ys, hds, _ = path_poses(path, fl["s"][i], fl["d_stop"][i], fl["dir"])
        for k in range(0, len(xs), 2):
            cc = rect_corners(xs[k], ys[k], hds[k], fl["rect"])
            ax.add_patch(mp.Polygon(cc, closed=True, fc=C["red"], ec="none", alpha=0.10, zorder=5))
        cc = rect_corners(fl["x"][i], fl["y"][i], fl["heading"][i], fl["rect"])
        ax.add_patch(mp.Polygon(cc, closed=True, fc=C["paper"], ec=C["ink"], zorder=6))
        for pp in sc["people"]:
            col = C["red"] if pp["role"] == "actor" else C["muted"]
            ax.plot(pp["x"], pp["y"], color=col, lw=1, zorder=6)
            ax.plot(pp["x"][i], pp["y"][i], "o", color=col, ms=4, zorder=7)
            cf = np.flatnonzero(np.asarray(pp["conflict"]) > 0)
            if len(cf):
                ax.plot(pp["x"][cf[0]], pp["y"][cf[0]], marker="X", color=C["amber"], ms=10, zorder=9)
        ttl = f"{fam} · #{sid} · {sc['route']} · v {sc['conditions']['speed']:.1f} m/s · {'LOADED' if fl['loaded'] else 'EMPTY'}"
        if L["t_event"] is not None:
            ttl += f"\nt_event {L['t_event']:.1f} s · hidden {L['hidden_s']:.1f} s · req lead {L['required_lead']:.2f} s"
        ax.set_title(ttl, color=C["paper"], fontsize=9)
    for ax in axs.flat[len(fams):]:
        ax.axis("off")
    fig.suptitle("SIMULATED · sampler check: unseen floor (hatched), true stopping envelope 1 s before the event (red), "
                 "conflict point (X), fixed fence (dashed teal)", color=C["paper"], fontsize=13)
    fig.tight_layout()
    out = p("outputs/sampler_check.png")
    fig.savefig(out, dpi=110, facecolor=C["ink"])
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check()
