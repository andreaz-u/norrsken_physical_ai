import math, numpy as np, pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
for fam in ("N4", "N3"):
    k = 0
    for sid in idx[(idx.split == "val") & (idx.family == fam)].id.head(40):
        sc = load_scenario(int(sid)); sc["id"] = int(sid)
        r = run(sc, cfg, "P", param=0.5, noisy=True, record=True)
        fl = sc["forklift"]
        for e in r["episodes"]:
            i = e["i0"]; rec = r["record"][i]; st = rec["st"]
            for kind, tid in rec["causes"]:
                q = next((t for t in rec["tracks"] if t["tid"] == tid), None)
                if q is None: continue
                c, s = math.cos(st["heading"]), math.sin(st["heading"])
                lon, lat = c * (q["x"] - st["x"]) + s * (q["y"] - st["y"]), -s * (q["x"] - st["x"]) + c * (q["y"] - st["y"])
                a = sc["people"][q["gt"]] if q["gt"] >= 0 else None
                tl = (c * (a["x"][i] - fl["x"][i]) + s * (a["y"][i] - fl["y"][i])) if a else None
                print(fam, sid, sc["route"], f"i={i} v_true={fl['v'][i]:.2f} v_est={st['v']:.2f} dir={st['dir']} true_dir={fl['dir']} kappa={rec['zone'].get('kappa')} "
                      f"L={rec['zone']['length']:.1f} lon={lon:.1f} lat={lat:.1f} true_lon={tl if tl is None else round(tl,1)} hd_err={math.degrees(st['heading']-fl['heading'][i]):.0f}")
                k += 1
                break
        if k >= 7: break
