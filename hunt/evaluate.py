"""One hunter evaluation: simulate(params) -> calibrated noise -> run strategy C -> outcome / fitness."""
from __future__ import annotations

import numpy as np

from eval.runner import run
from sim.sampler import Reject, simulate

_EM = {}


def _em(name):
    if name not in _EM:
        from predict.train import load_entry
        _EM[name] = load_entry(name)
    return _EM[name]


def evaluate(prm: dict, cfg: dict, strategy: str, param: float, margin: float, seed: int, model: str = "entry_E",
             keep: bool = False) -> dict | None:
    try:
        sc, lab = simulate(prm, cfg, vis_cams=cfg["cameras"]["base_sets"]["DOCK"])
    except Reject:
        return None
    sc["id"] = int(seed % 2**31)
    em = _em(model) if strategy in ("PE", "C", "Cp") else None
    r = run(sc, cfg, strategy, param=param, seed=seed, noisy=True, emodel=em, margin=margin if strategy in ("PE", "C", "Cp") else None)
    req = lab["required_lead"]
    lead = r.get("lead")
    lead0 = 0.0 if lead is None else lead
    fit = float(np.clip(req - lead0, 0.0, 10.0))
    ax = sc.get("hunt_axes") or {}
    out = dict(params=prm, family=prm["family"], route=prm["route"], lead=lead, required_lead=req, fitness=fit,
               failure=bool(lead0 < req), t_emerge=lab["t_emerge"], t_event=lab["t_event"], hidden_s=lab["hidden_s"],
               angle=ax.get("emerge_angle_deg"), occ_dist=ax.get("occluder_to_path_m"))
    if keep:
        out["scenario"] = sc
    return out
