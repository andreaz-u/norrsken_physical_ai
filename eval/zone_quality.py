"""Zone quality against the TRUE stopping envelope (frames where the forklift moves).

* length error: zone length ahead of the footprint minus the true stopping distance (truth t_react, a_brake)
* coverage: share of the true envelope's area inside the zone; excess: zone area outside the true envelope (m^2)
* inside-zone precision / recall: person-frames inside the zone vs inside the true envelope
* shrink correctness: when stopped, the zone is footprint + margin (P) — B never shrinks

    python -m eval.zone_quality --split test --noisy 0|1
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eval import tracks as T
from hsutil import load_config, p, write_json
from sim import world
from sim.kinematics import Path, path_poses, point_in_sweep
from sim.sampler import load_scenario
from zone.fixed import FixedZone
from zone.physics import PhysicsZone


def scenario_quality(sc, cfg, noisy: bool, seed=0, every=5) -> list[dict]:
    fl = sc["forklift"]
    n = len(sc["t"])
    R = world.ROUTES[sc["route"]]
    path = Path(R["wps"], sc["params"]["radius"])
    rect = tuple(fl["rect"])
    Pz = PhysicsZone(cfg)
    Bz = FixedZone(cfg)
    fn = T.ForkliftNoise(n, cfg, np.random.default_rng([seed, sc["id"], 78]), sc["conditions"]["light"], fl["loaded"], hz=sc["hz"]) if noisy else None
    rows = []
    sts = [fn.estimate(fl["x"], fl["y"], fl["heading"], i) for i in range(n)] if fn is not None else None
    for i in range(0, n, every):
        if fn is not None:
            st = sts[i]
        else:
            yr = fl["yaw_rate"][i]
            st = dict(x=fl["x"][i], y=fl["y"][i], heading=fl["heading"][i], v=fl["v"][i], dir=fl["dir"], yaw_rate=yr,
                      loaded=fl["loaded"])
        v_true = fl["v"][i]
        moving = v_true > 0.3
        zP, zB = Pz.build(st), Bz.build(st)
        ex, ey, eh, _ = path_poses(path, fl["s"][i], fl["d_stop"][i], fl["dir"], step=0.25)
        # area on a local grid
        allx = np.concatenate([ex, zP["xs"], [st["x"]]])
        ally = np.concatenate([ey, zP["ys"], [st["y"]]])
        pad = 4.5 + cfg["zone"]["fixed"]["default_length_m"]
        gx, gy = np.meshgrid(np.arange(allx.min() - pad, allx.max() + pad, 0.2), np.arange(ally.min() - pad, ally.max() + pad, 0.2))
        gx, gy = gx.ravel(), gy.ravel()
        e_in = point_in_sweep(gx, gy, ex, ey, eh, rect)[0] <= 0
        p_in = Pz.dist(zP, gx, gy) <= 0
        b_in = Bz.dist(zB, gx, gy) <= 0
        cell = 0.04
        row = dict(id=sc["id"], family=sc["family"], segment=sc["segment"], i=i, moving=moving, v=v_true,
                   loaded=fl["loaded"], turning=abs(fl["yaw_rate"][i]) > 0.1, d_true=fl["d_stop"][i],
                   len_P=zP["length"], len_B=Bz.L,
                   cov_P=float((e_in & p_in).sum() / max(e_in.sum(), 1)), cov_B=float((e_in & b_in).sum() / max(e_in.sum(), 1)),
                   exc_P=float((p_in & ~e_in).sum() * cell), exc_B=float((b_in & ~e_in).sum() * cell),
                   stopped_true=v_true < 0.15, P_shrunk=zP["kind"] == "stopped")
        # person-frame inside agreement (true person position)
        for pp in sc["people"]:
            px, py = np.array([pp["x"][i]]), np.array([pp["y"][i]])
            row_p = dict(gt_in=bool(pp["env_d"][i] <= 0.25), P_in=bool(Pz.dist(zP, px, py)[0] <= 0.25),
                         B_in=bool(Bz.dist(zB, px, py)[0] <= 0.25))
            rows.append(dict(row, **row_p, person=pp["id"]))
        if not sc["people"]:
            rows.append(dict(row, gt_in=None, P_in=None, B_in=None, person=-1))
    return rows


def _task(a):
    sid, cfg, noisy = a
    sc = load_scenario(sid)
    sc["id"] = sid
    return scenario_quality(sc, cfg, noisy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--noisy", type=int, default=0)
    ap.add_argument("--limit", type=int, default=1500)
    a = ap.parse_args()
    cfg = load_config()
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    ids = idx[(idx.split == a.split) & (idx.family != "N1")].id.values[: a.limit]
    with Pool(max(os.cpu_count() - 1, 1)) as pool:
        rows = [r for rr in pool.imap_unordered(_task, [(int(i), cfg, bool(a.noisy)) for i in ids], chunksize=8) for r in rr]
    df = pd.DataFrame(rows)
    tag = "noisy" if a.noisy else "gt"
    df.to_parquet(p(f"outputs/zone_quality_{tag}.parquet"))
    fr = df.drop_duplicates(["id", "i"])
    mv = fr[fr.moving]
    out = {}
    for z in ("P", "B"):
        err = mv[f"len_{z}"] - mv.d_true
        pf = df[df.moving & df.gt_in.notna()]
        tp = (pf[f"{z}_in"] & pf.gt_in).sum()
        out[z] = dict(len_err_median_abs=float(err.abs().median()), len_err_mean=float(err.mean()),
                      len_err_std=float(err.std()), len_corr=float(np.corrcoef(mv[f"len_{z}"], mv.d_true)[0, 1]) if mv[f"len_{z}"].std() > 0 else 0.0,
                      len_err_median_abs_debiased=float((err - err.median()).abs().median()),
                      len_err_mae_by={"empty": float((mv[mv.loaded == 0][f"len_{z}"] - mv[mv.loaded == 0].d_true).abs().median()),
                                      "loaded": float((mv[mv.loaded == 1][f"len_{z}"] - mv[mv.loaded == 1].d_true).abs().median()),
                                      "turning": float((mv[mv.turning][f"len_{z}"] - mv[mv.turning].d_true).abs().median())},
                      coverage_median=float(mv[f"cov_{z}"].median()), coverage_mean=float(mv[f"cov_{z}"].mean()),
                      excess_m2_median=float(mv[f"exc_{z}"].median()),
                      inside_precision=float(tp / max(pf[f"{z}_in"].sum(), 1)), inside_recall=float(tp / max(pf.gt_in.sum(), 1)))
    st = fr[fr.stopped_true]
    out["shrink_correct_P"] = float(st.P_shrunk.mean()) if len(st) else None
    out["n_frames_moving"] = int(len(mv))
    out["n_scenarios"] = int(fr.id.nunique())
    out["tracks"] = tag
    write_json(p(f"outputs/zone_quality_{tag}.json"), out)
    print(out)


if __name__ == "__main__":
    main()
