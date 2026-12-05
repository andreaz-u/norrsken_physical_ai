"""Glance test (ask first; 5-8 volunteers who have not seen the project, ~2 min each).

    python tools/glance_test.py --make          # 20 base frames (10 danger, 10 safe) x {headstart, fence} overlays
    open docs/tests/glance.html; volunteers download glance_*.json
    python tools/glance_test.py --aggregate results/*.json   -> outputs/glance_test.json

Correct = (danger frame and the click lands on the person at risk, box +30 %) or (safe frame and "N").
Frames come from rendered TEST clips with perception tracks; overlays from viz.overlay (SIMULATED badge kept).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hsutil import load_config, p, write_json


def make(n_each=10, seed=7):
    from PIL import Image
    from eval.runner import run
    from predict.train import load_entry
    from sim import world
    from sim.kinematics import project
    from sim.sampler import load_scenario
    from viz.overlay import Overlay, compose_frame
    cfg = load_config()
    op = json.loads(p("outputs/operating_points.json").read_text())
    rs = json.loads(p("data/render_set.json").read_text())["clips"]
    rng = np.random.default_rng(seed)
    out = p("docs/tests/glance")
    out.mkdir(parents=True, exist_ok=True)
    em = load_entry("entry_E")
    frames, n_d, n_s = [], 0, 0
    for c in rng.permutation(rs):
        if n_d >= n_each and n_s >= n_each:
            break
        sid, cam = int(c["id"]), c["cam"]
        rdir = p(f"data/renders/dataset/{cam}/{sid:05d}")
        jpgs = sorted((rdir / "rgb").glob("*.jpg"))
        if not jpgs:
            continue
        sc = load_scenario(sid)
        sc["id"] = sid
        r_c = run(sc, cfg, "C", param=op["points"]["C"]["param"], noisy=True, record=True, emodel=em, margin=op["margin_for_E"])
        r_a = run(sc, cfg, "A", param=op["points"]["A"]["param"], noisy=True, record=True)
        danger = sc["cls"] == "danger" and sc["labels"]["t_event"] is not None
        if danger and n_d >= n_each or (not danger and n_s >= n_each):
            continue
        i = int(round((sc["labels"]["t_event"] - 1.0) * sc["hz"])) if danger else int(rng.integers(10, len(sc["t"]) - 5))
        i = max(0, min(i, len(jpgs) - 1))
        act = next((q for q in sc["people"] if q["role"] == "actor"), None)
        box = None
        if danger and act is not None:
            K, R, C = np.asarray(sc["cameras"][cam]["K"]), np.asarray(sc["cameras"][cam]["R_world_to_cam"]), np.asarray(sc["cameras"][cam]["pos"])
            u, v, _ = project(K, R, C, np.array([[act["x"][i], act["y"][i], 0.0], [act["x"][i], act["y"][i], 1.8]]))
            W, H = sc["cameras"][cam]["width_px"], sc["cameras"][cam]["height_px"]
            hgt = abs(v[0] - v[1])
            box = [float((u[0] - 0.35 * hgt) / W), float(v[1] / H), float((u[0] + 0.35 * hgt) / W), float(v[0] / H)]
        bg = Image.open(jpgs[i]).convert("RGBA").resize((1280, 720))
        ov = Overlay(sc["cameras"][cam], (1280, 720))
        names = {}
        for style, r, fence in (("headstart", r_c, None), ("fence", r_a, world.FENCES[sc["segment"]])):
            rec = r["record"][i]
            img = compose_frame(ov, sc, i, rec, rec["mode"], rec["cap"], rec["causes"], sc["t"][i], fence=fence,
                                show_zone=style == "headstart", cfg=cfg)
            f = bg.copy()
            f.alpha_composite(img)
            name = f"{sid:05d}_{style}.jpg"
            f.convert("RGB").save(out / name, quality=88)
            names[style] = name
        frames.append(dict(id=sid, danger=danger, box=box, **names))
        n_d += danger
        n_s += not danger
    write_json(out / "manifest.json", dict(frames=frames))
    print(len(frames), "frames ->", out)


def aggregate(files):
    rows = []
    for f in files:
        d = json.loads(Path(f).read_text())
        for a in d["answers"]:
            if a["danger"]:
                ok = a["click"] is not None and a["box"] is not None and (
                    a["box"][0] - 0.3 * (a["box"][2] - a["box"][0]) <= a["click"][0] <= a["box"][2] + 0.3 * (a["box"][2] - a["box"][0]) and
                    a["box"][1] - 0.3 * (a["box"][3] - a["box"][1]) <= a["click"][1] <= a["box"][3] + 0.3 * (a["box"][3] - a["box"][1]))
            else:
                ok = a["click"] is None
            rows.append(dict(vol=d["volunteer"], style=a["style"], ok=ok, rt=a["rt_ms"] / 1000.0))
    import pandas as pd
    df = pd.DataFrame(rows)
    out = dict(n_volunteers=int(df.vol.nunique()), n_answers=int(len(df)))
    for st in ("headstart", "fence"):
        g = df[df.style == st]
        out[f"accuracy_{st}"] = float(g.ok.mean()) if len(g) else None
        out[f"median_rt_s_{st}"] = float(g.rt.median()) if len(g) else None
    write_json(p("outputs/glance_test.json"), out)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--aggregate", nargs="*")
    a = ap.parse_args()
    if a.make:
        make()
    if a.aggregate:
        aggregate(sorted(sum((glob.glob(x) for x in a.aggregate), [])))
