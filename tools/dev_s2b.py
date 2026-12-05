import numpy as np
from hsutil import load_config
from sim.sampler import load_scenario
from eval.runner import run
from sim.kinematics import signed_dist_rect
from zone.physics import PhysicsZone
cfg = load_config()
sid = 395
sc = load_scenario(sid); sc["id"] = sid
r = run(sc, cfg, "P", param=0.5, noisy=True, record=True)
fl = sc["forklift"]; act = sc["people"][0]
P = PhysicsZone(cfg, margin=0.5)
d_nom = signed_dist_rect(np.asarray(act["x"]), np.asarray(act["y"]), np.asarray(fl["x"]), np.asarray(fl["y"]), np.asarray(fl["heading"]), tuple(fl["rect"]))
for i in range(40, 62):
    rec = r["record"][i]; st = rec["st"]
    z = rec["zone"]
    trk = rec["tracks"]
    dz = [round(float(P.dist(z, np.array([q["x"]]), np.array([q["y"]]))[0]), 2) for q in trk]
    dz_true = round(float(P.dist(z, np.array([act["x"][i]]), np.array([act["y"][i]]))[0]), 2)
    print(i, "gap", round(float(d_nom[i]), 2), "v", round(fl["v"][i], 2), "v_est", round(st["v"], 2), "kappa", z.get("kappa"), "L", round(z["length"], 2),
          "trk_d", dz, "true_d", dz_true, "ages", [q["age"] for q in trk], "conf", [round(q["conf"], 2) for q in trk], "raw", rec["raw"], "mode", rec["mode"],
          "pos_err", round(float(np.hypot(st["x"] - fl["x"][i], st["y"] - fl["y"][i])), 2), "hd_err", round(float(np.degrees(st["heading"] - fl["heading"][i])), 1))
