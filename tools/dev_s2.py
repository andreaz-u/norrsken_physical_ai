import numpy as np, pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
from sim.kinematics import signed_dist_rect
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
for sid in idx[(idx.split == "val") & (idx.family == "S2")].id.head(8):
    sc = load_scenario(int(sid)); sc["id"] = int(sid)
    r = run(sc, cfg, "P", param=0.5, noisy=True, closed=True, driver=dict(kind="ideal", rt=1.0), record=True)
    fl = sc["forklift"]; act = sc["people"][0]; hz = sc["hz"]
    ons = [e for e in r["episodes"]]
    e0 = ons[0] if ons else None
    i0 = e0["i0"] if e0 else None
    tr = r["closed"]["traj"]
    vis = np.asarray(act["vis"]["cam_D"]) if "cam_D" in act["vis"] else None
    fv = np.max([np.asarray(act["vis"][c]) for c in sc["base_cams"]], 0)
    first_vis = int(np.argmax(fv >= 0.5)) if (fv >= 0.5).any() else None
    d_nom = signed_dist_rect(np.asarray(act["x"]), np.asarray(act["y"]), np.asarray(fl["x"]), np.asarray(fl["y"]), np.asarray(fl["heading"]), tuple(fl["rect"]))
    print(f"#{sid} v={fl['v'][0]:.1f} loaded={fl['loaded']} a={sc['truth']['a_brake']:.2f} t_r={sc['truth']['t_react']:.2f} t_ev={sc['labels']['t_event']} "
          f"first_vis_t={None if first_vis is None else first_vis/hz} onset_t={None if i0 is None else i0/hz} "
          f"gap_at_onset={None if i0 is None else round(float(d_nom[i0]),2)} zoneL={None if i0 is None else round(r['record'][i0]['zone']['length'],2)} "
          f"v_est={None if i0 is None else round(r['record'][i0]['st']['v'],2)} true_dstop={None if i0 is None else round(fl['d_stop'][i0],2)} outcome={r.get('outcome')} dmin={min(q['d_min'] for q in r['closed']['people']):.2f}")
