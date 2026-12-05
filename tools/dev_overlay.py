"""Overlay smoke test on a plain background with the floor plan projected (no renders needed)."""
import sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from hsutil import load_config, p
from sim.sampler import load_scenario
from sim import world
from eval.runner import run
from viz.overlay import Overlay, compose_frame
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
out = []
for fam, strat in [("S5", "PV"), ("S7", "PV"), ("S1", "P"), ("S3", "P")]:
    sid = int(idx[idx.family == fam].id.iloc[1]); sc = load_scenario(sid); sc["id"] = sid
    r = run(sc, cfg, strat, noisy=False, record=True)
    ie = int(round((sc["labels"]["t_event"] or 5) * sc["hz"])) - 12
    ie = max(0, min(ie, len(sc["t"]) - 1))
    cam_name = max(sc["base_cams"], key=lambda c: np.mean(sc["people"][0]["vis"][c]) if sc["people"] else 0)
    cam = sc["cameras"][cam_name]
    ov = Overlay(cam, (1280, 720))
    bg = Image.new("RGBA", (1280, 720), (30, 34, 40, 255))
    # floor plan lines for orientation
    d = ImageDraw.Draw(bg)
    for bx, tag in world.all_boxes(sc["layout"]):
        c = [(bx[0], bx[2]), (bx[1], bx[2]), (bx[1], bx[3]), (bx[0], bx[3])]
        pg = ov.poly(c)
        if pg:
            d.polygon([(x / 2, y / 2) for x, y in pg], outline=(90, 100, 120))
    rec = r["record"][ie]
    img = compose_frame(ov, sc, ie, rec, rec["mode"], rec["cap"], rec["causes"], sc["t"][ie], fence=world.FENCES[sc["segment"]], cfg=cfg)
    bg.alpha_composite(img)
    out.append(bg)
W = Image.new("RGBA", (2560, 1440))
for k, im in enumerate(out):
    W.paste(im, ((k % 2) * 1280, (k // 2) * 720))
W.convert("RGB").save(p("outputs/dev_overlay.jpg"), quality=88)
