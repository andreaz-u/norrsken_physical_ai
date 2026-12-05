import numpy as np, pandas as pd, math
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
E = []
for sid in idx[idx.cls == "safe"].id.values[:60]:
    sc = load_scenario(int(sid)); sc["id"] = int(sid)
    r = run(sc, cfg, "PV", noisy=True, record=True)
    fl = sc["forklift"]
    for i, rc in enumerate(r["record"]):
        st = rc["st"]
        dh = (st["heading"] - fl["heading"][i] + math.pi) % (2 * math.pi) - math.pi
        on = any(e["i0"] == i for e in r["episodes"] if any(c[0] == "unseen" for c in e["causes"]))
        E.append(dict(dv=st["v"] - fl["v"][i], dh=math.degrees(dh), dyr=st["yaw_rate"] - fl["yaw_rate"][i],
                      dpos=math.hypot(st["x"] - fl["x"][i], st["y"] - fl["y"][i]), onset=on, v=fl["v"][i], cap=(rc["v_cap"] or 0)))
d = pd.DataFrame(E)
print(d[d.v > 0.5][["dv", "dh", "dyr", "dpos"]].describe().round(3))
print("at unseen onsets:\n", d[d.onset].round(2).to_string())
