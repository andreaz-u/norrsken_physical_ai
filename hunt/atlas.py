"""Failure atlas: MAP-Elites archive heat map (emergence angle x occluder-to-path distance) + 12 failure thumbnails,
each with a one-line cause derived from the data.

    python -m hunt.atlas --make     -> data/scenarios/scenario_95xxx.json + data/hunt/atlas_manifest.json
    (render: python tools/render_queue.py --ids <id> --preset dataset --cam <cam> --t0 <t> --t1 <t>)
    python -m hunt.atlas --build    -> outputs/atlas.png (+ .svg)
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hsutil import load_config, p, write_json
from hunt.map_elites import NA, ND
from sim.sampler import Reject, simulate, to_jsonable

BASE = 95000


def cause(r, lab) -> str:
    te, tm, req = lab["t_event"], lab["t_emerge"], lab["required_lead"]
    fam = r["family"]
    if tm is None:
        return f"{fam}: never seen by a camera before the conflict"
    vis = te - tm
    if vis < req:
        return f"{fam}: visible only {vis:.1f} s before the conflict, {req:.1f} s needed"
    lead = r.get("lead")
    return f"{fam}: visible {vis:.1f} s early, warned {0 if lead is None else lead:.1f} s ahead (model-limited)"


def make(tag="C_hunt", n=12):
    cfg = load_config()
    h = json.loads(p(f"outputs/hunt_{tag}.json").read_text())
    arc = [a for a in h["archive"] if a["failure"]]
    arc.sort(key=lambda a: -a["fitness"])
    picked, fams = [], {}
    for a in arc:                       # diverse: at most 3 per family
        if fams.get(a["family"], 0) >= 3:
            continue
        picked.append(a)
        fams[a["family"]] = fams.get(a["family"], 0) + 1
        if len(picked) >= n:
            break
    man = []
    for k, a in enumerate(picked):
        prm = a["params"] if isinstance(a["params"], dict) else json.loads(a["params"])
        try:
            sc, lab = simulate(prm, cfg)
        except Reject:
            continue
        sid = BASE + k
        sc["id"] = sid
        sc["split"] = "hunt"
        (p("data/scenarios") / f"scenario_{sid:05d}.json").write_text(json.dumps(to_jsonable(sc), separators=(",", ":")))
        act = next(q for q in sc["people"] if q["role"] == "actor")
        cams = sc["base_cams"]
        i_em = int(round((lab["t_emerge"] if lab["t_emerge"] is not None else lab["t_event"] - 0.3) * sc["hz"]))
        i_em = min(max(i_em, 0), len(sc["t"]) - 1)
        cam = max(cams, key=lambda c: act["vis"][c][i_em] + 0.01 * np.mean(act["vis"][c]))
        man.append(dict(id=sid, cam=cam, t=float(sc["t"][i_em]), cell=a["cell"], fitness=a["fitness"], family=a["family"],
                        cause=cause(a, lab), lead=a.get("lead"), required_lead=a["required_lead"]))
    write_json(p("data/hunt/atlas_manifest.json"), dict(tag=tag, shots=man))
    print(json.dumps(man, indent=1))


def build(tag="C_hunt"):
    from PIL import Image
    from viz.style import C, fonts
    fonts()
    h = json.loads(p(f"outputs/hunt_{tag}.json").read_text())
    grid = np.full((ND, NA), np.nan)
    for a in h["archive"]:
        i, j = a["cell"]
        grid[j, i] = a["fitness"]
    man = json.loads(p("data/hunt/atlas_manifest.json").read_text())["shots"] if p("data/hunt/atlas_manifest.json").exists() else []
    fig = plt.figure(figsize=(22, 12.5))
    gs = fig.add_gridspec(4, 7, width_ratios=[2.4, 2.4, 0.15, 1, 1, 1, 1], hspace=0.45, wspace=0.12)
    ax = fig.add_subplot(gs[:, :2])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("f", [C["ink2"], C["amber"], C["red"]])
    im = ax.imshow(grid, origin="lower", cmap=cmap, extent=(0, 180, 0, 6), aspect="auto", vmin=0)
    for k, s in enumerate(man):
        i, j = s["cell"]
        ax.text((i + 0.5) * 180 / NA, (j + 0.5) * 6 / ND, str(k + 1), ha="center", va="center", color=C["paper"],
                fontsize=12, fontweight="bold")
    ax.set_xlabel("emergence angle between the person's walk and the forklift's travel (deg)")
    ax.set_ylabel("distance from the nearest occluder edge to the path (m)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("how late: required lead − actual lead (s)", color=C["muted"])
    ax.set_title(f"MAP-Elites archive, hunter vs Headstart C ({h['budget']:,} evaluations): worst failure per cell", fontsize=13)
    for k, s in enumerate(man[:12]):
        r, c = divmod(k, 4)
        a2 = fig.add_subplot(gs[r if r < 3 else 3, 3 + c])
        rdir = p(f"data/render_checks/dataset/{s['cam']}/{s['id']:05d}_atlas/rgb")
        jpg = sorted(rdir.glob("*.jpg")) if rdir.exists() else []
        if jpg:
            a2.imshow(Image.open(jpg[len(jpg) // 2]))
        else:
            a2.text(0.5, 0.5, "render pending", color=C["muted"], ha="center", va="center", transform=a2.transAxes)
            a2.set_facecolor(C["panel"])
        a2.set_xticks([]), a2.set_yticks([])
        a2.set_title(f"{k + 1}. {s['cause']}", fontsize=8.5, color=C["paper"], wrap=True, loc="left")
    fig.suptitle("SIMULATED · Failure atlas: where Headstart warns too late, and why", fontsize=16, color=C["paper"])
    fig.savefig(p("outputs/atlas.png"), dpi=110)
    fig.savefig(p("outputs/atlas.svg"))
    print("outputs/atlas.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--tag", default="C_hunt")
    a = ap.parse_args()
    if a.make:
        make(a.tag)
    if a.build:
        build(a.tag)
