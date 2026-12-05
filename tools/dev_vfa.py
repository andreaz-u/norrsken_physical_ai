import pandas as pd, numpy as np
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
rows = []
for sid in idx[idx.cls == "safe"].id.values[:80]:
    sc = load_scenario(int(sid)); sc["id"] = int(sid)
    r = run(sc, cfg, "PV", noisy=False, record=True)
    for e in r["episodes"]:
        st = r["record"][e["i0"]]["st"]; ve = r["record"][e["i0"]]["v_eval"]
        rows.append(dict(id=sid, fam=sc["family"], route=sc["route"], x=round(st["x"], 1), y=round(st["y"], 1), v=round(st["v"], 2),
                         cap=ve["v_cap"] if ve else None, dur=round(e["t1"] - e["t0"], 1), h=sc["conditions"]["cam_h"]))
d = pd.DataFrame(rows); print(d.to_string()); print(d.route.value_counts())
