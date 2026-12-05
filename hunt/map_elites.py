"""Stage 8: blind-spot hunter (MAP-Elites) and the random-search control with the same budget.

    python -m hunt.map_elites --mode random    --budget 10000 --seed 101 --tag C_random
    python -m hunt.map_elites --mode mapelites --budget 10000 --seed 202 --tag C_hunt
    python -m hunt.map_elites --mode mapelites --budget 10000 --seed 303 --strategy Cp --model entry_Cp --tag Cp_hunt

Fitness = clip(required_lead - lead) on near misses (0 = an actionable warning). Archive: emergence angle
(10 bins, 0-180 deg) x distance from the nearest occluder edge to the path (10 bins, 0-6 m).
Output: outputs/hunt_<tag>.json (summary + archive), data/hunt/<tag>.parquet (every evaluation).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hsutil import load_config, p, write_json
from hunt.evaluate import evaluate
from hunt.search_space import mutate, random_params

NA, ND = 10, 10


def cell(angle, dist):
    if angle is None or dist is None:
        return None
    return (min(int(angle / 180.0 * NA), NA - 1), min(int(dist / 6.0 * ND), ND - 1))


def _ev(a):
    prm, cfg, strat, param, margin, seed, model = a
    r = evaluate(prm, cfg, strat, param, margin, seed, model)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mapelites")
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--strategy", default="C")
    ap.add_argument("--model", default="entry_E")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch", type=int, default=280)
    a = ap.parse_args()
    cfg = load_config()
    op = json.loads(p("outputs/operating_points.json").read_text())
    strat_key = a.strategy if a.strategy in op["points"] else "C"
    param = op["points"][strat_key]["param"]
    margin = op["margin_for_E"]
    tag = a.tag or f"{a.strategy}_{a.mode}"
    rng = np.random.default_rng(a.seed)
    archive = {}        # cell -> best record
    rows = []
    n_eval = 0
    t0 = time.time()
    workers = max(os.cpu_count() - 1, 1)
    n_init = a.budget if a.mode == "random" else min(2000, a.budget // 5)
    with Pool(workers) as pool:
        while n_eval < a.budget:
            nb = min(a.batch, a.budget - n_eval)
            cands = []
            for _ in range(nb):
                if n_eval + len(cands) < n_init or not archive:
                    cands.append(random_params(rng, cfg))
                else:
                    keys = list(archive)
                    # bias parents toward the worst failures
                    fits = np.array([archive[k]["fitness"] for k in keys]) + 0.05
                    k = keys[rng.choice(len(keys), p=fits / fits.sum())]
                    cands.append(mutate(archive[k]["params"], rng, cfg))
            seeds = rng.integers(0, 2**31 - 1, len(cands))
            res = pool.map(_ev, [(c, cfg, a.strategy, param, margin, int(s), a.model) for c, s in zip(cands, seeds)],
                           chunksize=4)
            for r, s in zip(res, seeds):
                n_eval += 1
                if r is None:
                    rows.append(dict(valid=False))
                    continue
                r["seed"] = int(s)
                r["valid"] = True
                rows.append({k: v for k, v in r.items() if k != "params"} | {"params": json.dumps(r["params"])})
                c = cell(r["angle"], r["occ_dist"])
                if c is not None and (c not in archive or r["fitness"] > archive[c]["fitness"]):
                    archive[c] = r
            print(f"{tag}: {n_eval}/{a.budget} evals, archive {len(archive)}, failures "
                  f"{sum(1 for q in rows if q.get('failure'))}, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    p("data/hunt").mkdir(parents=True, exist_ok=True)
    df.to_parquet(p(f"data/hunt/{tag}.parquet"))
    v = df[df.valid]
    summ = dict(tag=tag, mode=a.mode, strategy=a.strategy, model=a.model, seed=a.seed, budget=a.budget,
                n_valid=int(len(v)), n_failures=int(v.failure.sum()),
                failures_per_1000=float(1000 * v.failure.sum() / max(len(v), 1)),
                failures_per_1000_budget=float(1000 * v.failure.sum() / a.budget),
                archive_cells=len(archive), archive_failure_cells=int(sum(1 for r in archive.values() if r["failure"])),
                elapsed_s=round(time.time() - t0, 1),
                archive=[dict(cell=list(k), fitness=r["fitness"], failure=r["failure"], family=r["family"],
                              route=r["route"], angle=r["angle"], occ_dist=r["occ_dist"], seed=r["seed"],
                              lead=r["lead"], required_lead=r["required_lead"], params=r["params"])
                         for k, r in archive.items()])
    write_json(p(f"outputs/hunt_{tag}.json"), summ)
    print({k: v for k, v in summ.items() if k != "archive"})


if __name__ == "__main__":
    main()
