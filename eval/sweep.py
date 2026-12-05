"""Open-loop sweep of every strategy over its parameter grid on a scenario split.

    python -m eval.sweep --split val  [--noisy 1] [--tag base]     -> outputs/sweep_<tag>_<split>.parquet
One task per scenario evaluates all strategies / parameters, so the visibility field is computed once.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")    # LightGBM in many worker processes: one thread each
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eval.runner import run
from hsutil import load_config, p
from sim.sampler import load_scenario

_E = {}


def grids(cfg: dict, chosen: dict | None = None) -> list[tuple[str, float]]:
    Z = cfg["zone"]
    g = [("A", r) for r in Z["fence"]["stop_radius_m"]] + [("B", L) for L in Z["fixed"]["length_m"]]
    g += [("P", m) for m in Z["margin_m"]] + [("PV", m) for m in Z["margin_m"]]
    g += [("PE", t) for t in cfg["predict"]["threshold"]] + [("C", t) for t in cfg["predict"]["threshold"]]
    if os.path.exists(p("models/entry_Cp.txt")):
        g += [("Cp", t) for t in cfg["predict"]["threshold"]]
    return g


def emodel(name):
    if name not in _E:
        from predict.train import load_entry
        _E[name] = load_entry(name)
    return _E[name]


def scen_rows(sc: dict, cfg: dict, combos, noisy: bool, seed: int, ctrl=None, cams=None, margin=None,
              closed=False, driver=None, record=False) -> list[dict]:
    fc = {}
    rows = []
    T = len(sc["t"]) / sc["hz"]
    for s, prm in combos:
        em = None
        if s in ("PE", "C"):
            em = emodel("entry_E")
        elif s == "Cp":
            em = emodel("entry_Cp")
        mg = margin if s in ("PE", "C", "Cp") else None
        r = run(sc, cfg, s, param=prm, seed=seed, noisy=noisy, field_cache=fc, emodel=em, ctrl=ctrl, cams=cams,
                margin=mg, closed=closed, driver=driver)
        cause = {}
        for e in r["episodes"]:
            for kind, gt in e["causes"]:
                key = "glitch" if gt == -1 else kind
                cause[key] = cause.get(key, 0) + 1
        row = dict(id=sc["id"], family=sc["family"], cls=sc["cls"], segment=sc["segment"], strategy=s, param=prm,
                   lead=r.get("lead"), required_lead=sc["labels"]["required_lead"], n_eps=len(r["episodes"]),
                   n_stop_eps=r["stop_eps"], slow_share=r["slow_share"], duration=T,
                   ep_causes=";".join(sorted({c for e in r["episodes"] for c, _ in e["causes"]})),
                   ep_glitch=int(any(gt == -1 for e in r["episodes"] for _, gt in e["causes"])),
                   **{f"c_{k}": v for k, v in cause.items()})
        if closed:
            row.update(outcome=r.get("outcome"), s_end=r["closed"]["s_end"], s_nom_end=r["closed"]["s_nom_end"])
        rows.append(row)
    return rows


def _task(a):
    sid, cfg, combos, noisy, seed, ctrl, cams, margin, closed, driver = a
    sc = load_scenario(sid)
    sc["id"] = sid
    cc = cams(sc) if callable(cams) else cams
    return scen_rows(sc, cfg, combos, noisy, seed, ctrl, cc, margin, closed, driver)


def run_many(ids, cfg, combos, noisy=True, seed=0, ctrl=None, cams=None, margin=None, closed=False, driver=None,
             workers=None) -> pd.DataFrame:
    workers = workers or max(os.cpu_count() - 1, 1)
    args = [(int(i), cfg, combos, noisy, seed, ctrl, cams, margin, closed, driver) for i in ids]
    out = []
    with Pool(workers) as pool:
        for rows in pool.imap_unordered(_task, args, chunksize=4):
            out.extend(rows)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--noisy", type=int, default=1)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--strategies", default=None)
    ap.add_argument("--margin", type=float, default=None)
    a = ap.parse_args()
    cfg = load_config()
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    ids = idx[idx.split == a.split].id.values
    if a.limit:
        ids = ids[: a.limit]
    combos = grids(cfg)
    if a.strategies:
        keep = a.strategies.split(",")
        combos = [c for c in combos if c[0] in keep]
    t0 = time.time()
    df = run_many(ids, cfg, combos, noisy=bool(a.noisy), margin=a.margin)
    f = p(f"outputs/sweep_{a.tag}_{a.split}.parquet")
    df.to_parquet(f)
    print(f"{len(ids)} scenarios x {len(combos)} combos in {time.time() - t0:.0f} s -> {f}")


if __name__ == "__main__":
    main()
