"""Fixed metric definitions.

Warning (open loop, danger scenarios): an alarm episode is STOP or SLOW (person or unseen space) held >= 3 frames,
ended by 2 s clear. Lead = t_event - onset of the episode active at t_event; no such episode = miss (lead 0 in the
median). Actionable = lead >= required lead (t_react + v / a_brake(load), truth values of the scenario).
False alarms (safe scenarios N1-N6): every safe scenario is one dense close encounter (~13 s), so episodes per hour
of scenario time would overstate a real shift ~20x. FA/h = false-alarm episodes per safe manoeuvre x manoeuvres per
hour (ASSUMPTION productivity.manoeuvres_per_shift / 8 h). The raw per-scenario-hour rate is reported as fa_per_h_raw. Unnecessary stops: STOP episodes per
100 safe manoeuvres (one scenario = one manoeuvre). Slow-mode share: share of time in SLOW or STOP on N2-N6.
Operating point: best median lead with FA/h <= budget, chosen on VAL; if no setting meets the budget, the
lowest-FA setting (flagged). Same rule for every strategy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


MANOEUVRES_PER_H = 15.0   # set from the config by set_rate()


def set_rate(cfg: dict) -> None:
    global MANOEUVRES_PER_H
    MANOEUVRES_PER_H = cfg["productivity"]["manoeuvres_per_shift"] / 8.0


def summarize(df: pd.DataFrame) -> dict:
    d = df[df.cls == "danger"]
    s = df[df.cls == "safe"]
    lead = d.lead.fillna(0.0).clip(lower=0.0)
    hours = s.duration.sum() / 3600.0
    n2n6 = s[s.family.isin(["N2", "N3", "N4", "N5", "N6"])]
    out = dict(
        n_danger=int(len(d)), n_safe=int(len(s)),
        median_lead=float(lead.median()) if len(d) else np.nan,
        miss_rate=float(d.lead.isna().mean()) if len(d) else np.nan,
        actionable=float((d.lead.fillna(-1) >= d.required_lead).mean()) if len(d) else np.nan,
        fa_per_h=float(s.n_eps.sum() / len(s) * MANOEUVRES_PER_H) if len(s) else np.nan,
        fa_per_h_raw=float(s.n_eps.sum() / hours) if hours > 0 else np.nan,
        fa_per_100=float(100 * s.n_eps.sum() / len(s)) if len(s) else np.nan,
        stops_per_100=float(100 * s.n_stop_eps.sum() / len(s)) if len(s) else np.nan,
        slow_share=float(n2n6.slow_share.mean()) if len(n2n6) else np.nan,
        safe_hours=float(hours),
    )
    return out


def bootstrap(df: pd.DataFrame, n: int = 1000, seed: int = 0, keys=("median_lead", "fa_per_h", "miss_rate",
                                                                      "actionable", "stops_per_100", "slow_share")) -> dict:
    rng = np.random.default_rng(seed)
    d = df[df.cls == "danger"].reset_index(drop=True)
    s = df[df.cls == "safe"].reset_index(drop=True)
    vals = {k: [] for k in keys}
    for _ in range(n):
        dd = d.iloc[rng.integers(0, len(d), len(d))] if len(d) else d
        ss = s.iloc[rng.integers(0, len(s), len(s))] if len(s) else s
        m = summarize(pd.concat([dd, ss]))
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def pick_operating_point(per_param: dict, budget: float) -> tuple:
    """per_param: {param: summary}. Returns (param, met_budget)."""
    ok = {k: v for k, v in per_param.items() if v["fa_per_h"] <= budget}
    if ok:
        best = max(ok, key=lambda k: (ok[k]["median_lead"], -ok[k]["fa_per_h"]))
        return best, True
    best = min(per_param, key=lambda k: (per_param[k]["fa_per_h"], -per_param[k]["median_lead"]))
    return best, False
