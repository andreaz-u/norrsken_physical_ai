"""Stage 9b: near misses prevented per site intervention (closed loop, ideal driver, Headstart C+ or C).

* extra camera (Cam-2 / Cam-DF / Cam-T): the scenario's precomputed per-camera visibility is fused in the
  ground plane with the base cameras; V uses the new floor coverage too
* convex mirror at the intersection (manned mode only): modelled as extra visibility for the driver, fused like a
  camera view (AISLE scenarios); this is an approximation and labelled as such
* staging stacks moved 1.5 m back from the lane: S5 scenarios re-simulated with the hiding stack 1.5 m farther
  from the lane (other families unchanged)

    python site/interventions.py      -> outputs/interventions.json
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from eval.runner import run
from hsutil import load_config, p, write_json
from sim import visibility as vis
from sim.kinematics import camera_matrices
from sim.sampler import Reject, build, load_scenario

_EM = {}


def em(name):
    if name not in _EM:
        from predict.train import load_entry
        _EM[name] = load_entry(name)
    return _EM[name]


def mirror_cam(cfg):
    C = cfg["cameras"]
    raw = dict(name="mirror_A", pos=[-1.9, 22.1, 2.6], target=[-6.0, 24.5, 0.8], focal_mm=3.2)
    return camera_matrices(raw, C["width_px"], C["height_px"], C["sensor_width_mm"])


def _task(a):
    sid, cfg, name, strat, param, margin, model = a
    sc = load_scenario(sid)
    sc["id"] = sid
    base = list(sc["base_cams"])
    cams = base
    if name in ("cam_2", "cam_DF", "cam_T"):
        cams = base + [name]
    elif name == "mirror":
        if sc["segment"] != "AISLE":
            pass
        else:
            mc = mirror_cam(cfg)
            sc["cameras"]["mirror_A"] = mc
            from sim import world
            boxes = [b for b, _ in world.all_boxes(sc["layout"])]
            for pp in sc["people"]:
                pp["vis"]["mirror_A"] = vis.visible_frac(mc, np.asarray(pp["x"]), np.asarray(pp["y"]), boxes,
                                                         cfg["person"]["probe_heights_m"]).tolist()
            cams = base + ["mirror_A"]
    elif name == "move_stacks" and sc["family"] == "S5":
        prm = dict(sc["params"])
        prm["stack_gap"] = prm["stack_gap"] + 1.5
        try:
            sc2 = build(prm, cfg)
            sc2["id"] = sid
            sc = sc2
        except Reject:
            pass
    r = run(sc, cfg, strat, param=param, noisy=True, closed=True, driver=dict(kind="ideal", rt=cfg["driver"]["ideal_reaction_s"]),
            emodel=em(model), margin=margin, cams=cams)
    return dict(id=sid, family=sc["family"], segment=sc["segment"], intervention=name, outcome=r.get("outcome"),
                lead=r.get("lead"))


def main():
    cfg = load_config()
    op = json.loads(p("outputs/operating_points.json").read_text())
    strat = "Cp" if "Cp" in op["points"] else "C"
    model = "entry_Cp" if strat == "Cp" else "entry_E"
    param, margin = op["points"][strat]["param"], op["margin_for_E"]
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    te = idx[(idx.split == "test") & (idx.cls == "danger")].copy()
    te["h"] = (te.id * 2654435761 % 2**32)
    ids = te.sort_values("h").id.values[:800]          # fixed subsample (closed loop with V ~1 s per run)
    names = ["baseline", "cam_2", "cam_DF", "cam_T", "mirror", "move_stacks"]
    rows = []
    with Pool(max(os.cpu_count() - 1, 1)) as pool:
        for nm in names:
            rows += pool.map(_task, [(int(i), cfg, nm, strat, param, margin, model) for i in ids], chunksize=8)
            print(nm, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(p("outputs/interventions.parquet"))
    base = df[df.intervention == "baseline"].set_index("id").outcome
    dm = json.loads(p("outputs/danger_map.json").read_text()) if p("outputs/danger_map.json").exists() else {}
    out = dict(strategy=strat, n=int(len(ids)), options={})
    for nm, g in df.groupby("intervention"):
        g = g.set_index("id")
        prev = int((g.outcome == "prevented").sum())
        newly = int(((g.outcome == "prevented") & (base.reindex(g.index) != "prevented")).sum())
        lost = int(((g.outcome != "prevented") & (base.reindex(g.index) == "prevented")).sum())
        out["options"][nm] = dict(prevented=prev, extra_prevented=prev - int((base == "prevented").sum()),
                                  newly_prevented=newly, newly_lost=lost,
                                  unwarnable_m2=dm.get(nm, {}).get("total_unwarnable_m2"),
                                  v_covered_m2=dm.get(nm, {}).get("total_v_covered_m2"),
                                  label=dm.get(nm, {}).get("label", nm))
    ranked = sorted((k for k in out["options"] if k != "baseline"),
                    key=lambda k: (-out["options"][k]["extra_prevented"], out["options"][k]["unwarnable_m2"] or 0))
    out["ranking"] = ranked
    out["best_option"] = ranked[0] if ranked else None
    write_json(p("outputs/interventions.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k != "options"}), json.dumps(out["options"], indent=1))


if __name__ == "__main__":
    main()
