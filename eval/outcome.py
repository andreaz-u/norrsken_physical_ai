"""Stage 7: counterfactual outcomes and productivity (closed loop) at every strategy's operating point.

Danger scenarios: the system's commands act on the forklift; STOP brakes at the scenario's true deceleration after
system latency + the driver's reaction; SLOW limits speed to the slow-mode speed (or V's cap). The person keeps
their path. Outcome: prevented (no conflict) / mitigated (speed at the conflict <= 50 % of the nominal speed) /
not prevented.

Driver settings:  ideal (always obeys, reaction 1.0 s) · realistic (reaction sampled per event, obeys amber with
p_comply that falls with the strategy's false-alarm rate: alarm fatigue) · realistic + speed limiter (SLOW enforced).
Sensitivity: ideal driver with reaction 0.75 / 1.0 / 1.5 s.

Safe scenarios (N2-N6): time in SLOW/STOP and the route time lost vs the unhindered run.

    python -m eval.outcome --split test
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from eval.metrics import bootstrap
from eval.sweep import run_many
from hsutil import load_config, p, write_json


def p_comply(cfg: dict, fa_per_h: float) -> float:
    D = cfg["driver"]
    return float(max(D["fatigue_floor"], D["p_comply_base"] / (1.0 + max(fa_per_h, 0.0) / D["fatigue_fa_half"])))


def measured_rt(cfg) -> list | None:
    f = p("outputs/reaction_test.json")
    if f.exists():
        d = json.loads(f.read_text())
        s = d.get("samples_s")
        if s and len(s) >= 10:
            return s
    return None


def summarize_outcomes(df: pd.DataFrame) -> dict:
    d = df[df.cls == "danger"]
    n = len(d)
    vc = d.outcome.value_counts()
    return dict(n=int(n), prevented=int(vc.get("prevented", 0)), mitigated=int(vc.get("mitigated", 0)),
                not_prevented=int(vc.get("not_prevented", 0)),
                prevented_share=float(vc.get("prevented", 0) / n) if n else np.nan)


def boot_prevented(df: pd.DataFrame, n=1000, seed=0):
    d = df[df.cls == "danger"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    v = [(d.outcome.values[rng.integers(0, len(d), len(d))] == "prevented").mean() for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def productivity(df: pd.DataFrame, idx: pd.DataFrame, cfg: dict) -> dict:
    s = df[(df.cls == "safe") & df.family.isin(["N2", "N3", "N4", "N5", "N6"])].merge(idx[["id", "speed"]], on="id")
    lost_m = (s.s_nom_end - s.s_end).clip(lower=0)
    lost_s = lost_m / s.speed.clip(lower=0.5)
    base_t = s.duration
    return dict(n=int(len(s)), slow_share=float(s.slow_share.mean()), lost_s_mean=float(lost_s.mean()),
                time_increase=float((lost_s / base_t).mean()),
                lost_min_per_shift=float(lost_s.mean() * cfg["productivity"]["manoeuvres_per_shift"] / 60.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_danger", type=int, default=1200)
    ap.add_argument("--n_safe", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config()
    op = json.loads(p("outputs/operating_points.json").read_text())
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    # fixed, seeded subsample (same scenarios for every strategy): closed loop with V costs ~1 s per scenario-run
    te = idx[idx.split == a.split].copy()
    te["h"] = (te.id * 2654435761 % 2**32)
    te = te.sort_values("h")
    dang = te[te.cls == "danger"].id.values[: a.n_danger]
    safe = te[te.cls == "safe"].id.values[: a.n_safe]
    ids = np.concatenate([dang, safe])
    if a.limit:
        ids = ids[: a.limit]
    rts = measured_rt(cfg)
    res = {}
    rows_all = []
    t0 = time.time()
    for s, o in op["points"].items():
        combos = [(s, o["param"])]
        fa = o["test"]["fa_per_h"] if "test" in o else o["val"]["fa_per_h"]
        settings = {
            "ideal": dict(kind="ideal", rt=cfg["driver"]["ideal_reaction_s"]),
            "realistic": dict(kind="realistic", p_comply=p_comply(cfg, fa), rt_samples=rts),
            "limiter": dict(kind="realistic", p_comply=p_comply(cfg, fa), rt_samples=rts, limiter=True),
        }
        if s not in ("A", "B", "C", "Cp"):          # realistic / limiter only for the strategies the deck compares
            settings = {"ideal": settings["ideal"]}
        if s in ("A", "C"):                             # reaction-time sensitivity: best baseline candidate and Headstart
            for rt in cfg["driver"]["sensitivity_reaction_s"]:
                settings[f"ideal_rt{rt}"] = dict(kind="ideal", rt=rt)
        res[s] = {}
        for name, drv in settings.items():
            sel = ids if name in ("ideal", "realistic", "limiter") else dang
            df = run_many(sel, cfg, combos, noisy=True, closed=True, driver=drv, margin=op.get("margin_for_E"))
            df["driver"] = name
            rows_all.append(df)
            r = summarize_outcomes(df)
            r["prevented_ci"] = boot_prevented(df, cfg["eval"]["bootstrap"])
            if name in ("ideal", "realistic", "limiter"):
                r["productivity"] = productivity(df, idx, cfg)
                r["stops_per_100_safe"] = float(100 * df[df.cls == "safe"].n_stop_eps.sum() / max((df.cls == "safe").sum(), 1))
            r["p_comply"] = drv.get("p_comply")
            res[s][name] = r
            print(s, name, {k: v for k, v in r.items() if k != "productivity"}, f"{time.time() - t0:.0f}s", flush=True)
    pd.concat(rows_all).to_parquet(p(f"outputs/outcomes_{a.split}.parquet"))
    write_json(p("outputs/outcomes.json"), dict(split=a.split, driver_rt_measured=rts is not None, n_danger=int(len(dang)),
                                                n_safe=int(len(safe)), sampling="fixed hash-ordered subsample of the test split",
                                                results=res))


if __name__ == "__main__":
    main()
