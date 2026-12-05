"""Classify hunter failures and retrain E on the model-limited ones (C+).

unwarnable    : no camera sees the person early enough (t_event - t_emerge < required lead, or never seen) —
                only geometry (a camera, a mirror, moving a stack) can fix it
model-limited : the person was visible >= required lead before the event, yet C warned too late — learnable

    python -m hunt.retrain --tag C_hunt     -> data/entry_extra_hunt.parquet, models/entry_Cp.txt, outputs/hunt_classify.json
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import pandas as pd

from hsutil import load_config, p, write_json
from predict.train import rows_for, train
from sim.sampler import Reject, simulate


def classify(df: pd.DataFrame) -> pd.Series:
    seen_in_time = df.t_emerge.notna() & ((df.t_event - df.t_emerge) >= df.required_lead)
    return seen_in_time.map({True: "model-limited", False: "unwarnable"})


def _rows(a):
    prm, cfg, seed = a
    try:
        sc, _ = simulate(prm, cfg, vis_cams=cfg["cameras"]["base_sets"]["DOCK"])
    except Reject:
        return None
    sc["id"] = int(seed % 2**31)
    return rows_for(sc, cfg, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="C_hunt")
    a = ap.parse_args()
    cfg = load_config()
    df = pd.read_parquet(p(f"data/hunt/{a.tag}.parquet"))
    df = df[df.valid]
    fail = df[df.failure].copy()
    fail["kind"] = classify(fail)
    by = fail.groupby(["kind", "family"]).size().unstack(fill_value=0)
    info = dict(tag=a.tag, n_failures=int(len(fail)), kinds=fail.kind.value_counts().to_dict(),
                by_family={k: {f: int(v) for f, v in r.items()} for k, r in by.iterrows()})
    ml = fail[fail.kind == "model-limited"]
    # de-duplicate near-identical archive descendants: at most 400 scenarios
    ml = ml.sort_values("fitness", ascending=False).head(400)
    with Pool(max(os.cpu_count() - 1, 1)) as pool:
        parts = pool.map(_rows, [(json.loads(r.params), cfg, int(r.seed)) for r in ml.itertuples()], chunksize=4)
    parts = [x for x in parts if x is not None and len(x)]
    if parts:
        ex = pd.concat(parts, ignore_index=True)
        ex.to_parquet(p("data/entry_extra_hunt.parquet"))
        info["n_extra_rows"] = int(len(ex))
        info["n_extra_scenarios"] = int(len(parts))
        info["train"] = train(extra="hunt", out_name="entry_Cp")
    else:
        info["note"] = "no model-limited failures: nothing to retrain on"
    write_json(p("outputs/hunt_classify.json"), info)
    print(info)


if __name__ == "__main__":
    main()
