"""Train the entry predictor E (LightGBM): P(person enters the true stopping envelope within 3 s).

    python -m predict.train                     # models/entry_E.txt  (+ outputs/entry_model.json)
    python -m predict.train --extra hunt        # C+: adds hunter failures (<= 30 % of the training rows)

Training rows: sampler tracks with calibrated perception noise, TRAIN split, bright light only (night shift and
backlight are held out as the out-of-distribution test). Early stopping on the VAL split (all lights).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eval import tracks as T
from hsutil import load_config, p
from predict.features import FEATS, track_features
from sim import world
from sim.sampler import load_scenario
from zone.physics import PhysicsZone


def rows_for(sc: dict, cfg: dict, seed: int = 0, max_rows: int | None = None) -> pd.DataFrame:
    hz = sc["hz"]
    n = len(sc["t"])
    fl = sc["forklift"]
    rng = np.random.default_rng([seed, sc["id"], 77])
    trks, _ = T.person_tracks(sc, cfg, rng, sc["base_cams"], fusion=True)
    fn = T.ForkliftNoise(n, cfg, np.random.default_rng([seed, sc["id"], 78]), sc["conditions"]["light"], fl["loaded"], hz=sc["hz"])
    P = PhysicsZone(cfg)
    edges = world.occluder_edges(sc["layout"])
    H = cfg["predict"]["horizon_s"]
    k_h = int(round(H * hz))
    env = {pp["id"]: np.asarray(pp["env_d"]) for pp in sc["people"]}
    prev = {}
    out = []
    for i in range(n):
        st = fn.estimate(fl["x"], fl["y"], fl["heading"], i)
        z = P.build(st)
        if z["kind"] == "stopped":
            prev.clear()
            continue
        ta = T.tracks_at(trks, i, hz)
        if not ta:
            continue
        px = np.array([q["x"] for q in ta]); py = np.array([q["y"] for q in ta])
        ed = np.min(np.hypot(px[:, None] - edges[None, :, 0], py[:, None] - edges[None, :, 1]), 1)
        X = track_features(z, st, ta, prev, ed, hz)
        for j, q in enumerate(ta):
            if X[j, 0] <= 0.25:          # already inside the zone: that is a STOP, not an entry prediction
                continue
            if q["gt"] >= 0:
                e = env[q["gt"]]
                y = int((e[i + 1:i + 1 + k_h] <= 0.25).any()) if i + 1 < n else 0
            else:
                y = 0
            out.append([sc["id"], i, q["gt"]] + list(X[j]) + [y])
    df = pd.DataFrame(out, columns=["sid", "frame", "gt"] + FEATS + ["y"])
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=sc["id"])
    return df


def _work(a):
    sid, cfg, seed = a
    sc = load_scenario(sid)
    sc["id"] = sid
    return rows_for(sc, cfg, seed)


def build_table(ids, cfg, seed=0, workers=None):
    workers = workers or max(os.cpu_count() - 1, 1)
    with Pool(workers) as pool:
        parts = pool.map(_work, [(int(i), cfg, seed) for i in ids], chunksize=8)
    parts = [d for d in parts if len(d)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["sid", "frame", "gt"] + FEATS + ["y"])


class EntryModel:
    def __init__(self, path):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_file=str(path))

    def predict(self, X):
        if len(X) == 0:
            return np.zeros(0)
        return self.booster.predict(np.asarray(X, float), num_threads=1)


def load_entry(name: str = "entry_E"):
    f = p(f"models/{name}.txt")
    return EntryModel(f) if f.exists() else None


def train(extra: str | None = None, out_name: str = "entry_E"):
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    cfg = load_config()
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    tr_ids = idx[(idx.split == "train") & (idx.light == "bright") & (idx.family != "N5")].id.values
    va_ids = idx[(idx.split == "val") & (idx.family != "N5")].id.values
    t0 = time.time()
    cache = p("data/entry_train.parquet")
    if cache.exists():
        tr = pd.read_parquet(cache)
    else:
        tr = build_table(tr_ids, cfg, seed=1)
        tr.to_parquet(cache)
    cache_v = p("data/entry_val.parquet")
    if cache_v.exists():
        va = pd.read_parquet(cache_v)
    else:
        va = build_table(va_ids, cfg, seed=2)
        va.to_parquet(cache_v)
    n_tracks = tr.groupby(["sid", "gt"]).ngroups
    info = dict(n_train_scenarios=int(len(tr_ids)), n_train_rows=int(len(tr)), n_train_tracks=int(n_tracks),
                n_val_rows=int(len(va)), pos_rate_train=float(tr.y.mean()), build_s=round(time.time() - t0, 1))
    if extra:
        ex = pd.read_parquet(p(f"data/entry_extra_{extra}.parquet"))
        cap = int(0.3 / 0.7 * len(tr))
        if len(ex) > cap:
            ex = ex.sample(cap, random_state=0)
        info["n_extra_rows"] = int(len(ex))
        tr = pd.concat([tr, ex], ignore_index=True)
    L = cfg["predict"]["lgbm"]
    m = lgb.LGBMClassifier(n_estimators=L["n_estimators"], learning_rate=L["learning_rate"], num_leaves=L["num_leaves"],
                           min_child_samples=L["min_child_samples"], subsample=L["subsample"], subsample_freq=1,
                           colsample_bytree=L["colsample_bytree"], verbose=-1, n_jobs=4)   # OpenMP busy-waits when oversubscribed
    m.fit(tr[FEATS].values, tr.y.values, eval_set=[(va[FEATS].values, va.y.values)],
          callbacks=[lgb.early_stopping(L["early_stopping_rounds"], verbose=False)])
    pv = m.predict_proba(va[FEATS].values)[:, 1]
    info.update(best_iteration=int(m.best_iteration_ or L["n_estimators"]), val_auc=float(roc_auc_score(va.y, pv)),
                val_ap=float(average_precision_score(va.y, pv)), features=FEATS, out=out_name)
    p("models").mkdir(exist_ok=True)
    m.booster_.save_model(str(p(f"models/{out_name}.txt")), num_iteration=m.best_iteration_)
    (p(f"outputs/{out_name}.json")).write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default=None)
    ap.add_argument("--out", default="entry_E")
    a = ap.parse_args()
    train(a.extra, a.out)
