import copy, json, sys, numpy as np
from PIL import Image
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
from viz.overlay import Overlay, compose_frame
from zone.fixed import FixedZone
cfg = load_config(); cfg25 = copy.deepcopy(cfg); cfg25["sim"]["hz"] = 25
hid, cam_name, strat, fi = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
sc = load_scenario(hid); sc["id"] = hid
r = run(sc, cfg25, strat, noisy=True, record=True)
rdir = p(f"data/renders/hero/{cam_name}/{hid:05d}")
camj = json.loads((rdir / "camera.json").read_text()); k1 = camj["k1"]
cam = sc["cameras"][cam_name]; W, H = 1920, 1080
K = np.asarray(cam["K"], float); sx = (W * 2) / cam["width_px"]; fx, cx, cy = K[0, 0] * sx, K[0, 2] * sx, K[1, 2] * sx
def dist(u, v):
    x, y = (u - cx) / fx, (v - cy) / fx; r2 = x * x + y * y
    return cx + fx * x * (1 + k1 * r2), cy + fx * y * (1 + k1 * r2)
ov = Overlay(cam, (W, H), distort=dist)
rec = r["record"][fi]
fz = FixedZone(cfg25).build(rec["st"]) if strat == "B" else None
img = compose_frame(ov, sc, fi, rec, rec["mode"], rec["cap"], rec["causes"], sc["t"][fi], fixed_zone=fz, cfg=cfg25, show_zone=strat != "B")
bg = Image.open(sorted((rdir / "rgb").glob("*.jpg"))[fi]).convert("RGBA").resize((W, H))
bg.alpha_composite(img); bg.convert("RGB").save(p(f"outputs/dev_hero_{hid}_{fi}.jpg"), quality=88)
print("ok", rec["mode"], [c for c in rec["causes"]])
