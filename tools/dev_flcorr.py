import json, pickle, numpy as np
from hsutil import p
def rs(e):
    r = e - np.median(e, 0); return float(np.mean(1.4826 * np.median(np.abs(r), 0)))
for push in (0.0, 0.6, 0.9, 1.2):
    errs = []
    for f in sorted(p("data/tracks").glob("*/*.pkl")):
        tr = pickle.loads(f.read_bytes())
        cam, sid = f.parent.name, int(f.stem)
        d = p(f"data/renders/dataset/{cam}/{sid:05d}")
        C = np.asarray(json.loads((d / "camera.json").read_text())["pos"])[:2]
        gt = json.loads((d / "gt.json").read_text())["frames"]
        o = tr["fl_obs"]
        for i, g in enumerate(gt):
            if i >= len(o) or not np.isfinite(o[i, 0]): continue
            u = o[i] - C; u = u / (np.linalg.norm(u) + 1e-9)
            q = o[i] + push * u
            errs.append(q - np.array([g["forklift"]["x"], g["forklift"]["y"]]))
    e = np.asarray(errs)
    print(f"push {push}: robust sigma {rs(e):.3f} m, median |err| {np.median(np.hypot(*(e - np.median(e,0)).T)):.3f}, bias {np.median(e,0).round(2)}")
