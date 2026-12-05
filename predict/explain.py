"""Stage 10: why-chips. SHAP values of the entry predictor (LightGBM's exact TreeSHAP, pred_contrib) at every alarm
onset, mapped to short phrases; STOP and unseen-space alarms get their reason from the physics / visibility.

    python -m predict.explain       -> outputs/reasons.json, outputs/reasons_summary.png
"""
from __future__ import annotations

import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hsutil import load_config, p, write_json
from predict.features import FEATS

PHRASE = {
    "edge_d": "Emerging from blind spot", "age_s": "Emerging from blind spot",
    "head_cos": "Walking into the path", "d_zone": "Walking into the path", "lat_y": "Walking into the path",
    "lon_x": "Walking into the path", "conf": "Walking into the path",
    "fl_loaded": "Loaded: longer stopping distance",
    "fl_yaw": "Tail swing on turn", "fl_dir": "Walking into the path",
    "closing": "Closing fast", "dd_zone": "Closing fast", "ttc_zone": "Closing fast", "rel_vx": "Closing fast",
    "rel_vy": "Closing fast", "speed_p": "Closing fast", "fl_v": "Closing fast",
}
PHRASES = ["Emerging from blind spot", "Walking into the path", "Loaded: longer stopping distance",
           "Tail swing on turn", "Can't see behind stack", "Closing fast"]


def why_entering(booster, X: np.ndarray) -> list[str]:
    """Top positive SHAP contribution per row -> phrase."""
    if len(X) == 0:
        return []
    contrib = booster.predict(np.asarray(X, float), pred_contrib=True)[:, :-1]
    out = []
    for row, x in zip(contrib, X):
        k = int(np.argmax(row))
        ph = PHRASE[FEATS[k]]
        if ph == "Emerging from blind spot" and x[FEATS.index("edge_d")] > 3.0:
            ph = "Walking into the path"
        out.append(ph)
    return out


def why_inside(st: dict, trk: dict) -> str:
    import math
    c, s = math.cos(st["heading"]), math.sin(st["heading"])
    lon = c * (trk["x"] - st["x"]) + s * (trk["y"] - st["y"])
    if abs(st["yaw_rate"]) > 0.15 and lon * st["dir"] < -0.3:
        return "Tail swing on turn"
    if st["loaded"]:
        return "Loaded: longer stopping distance"
    return "Closing fast" if st["v"] > 2.0 else "Walking into the path"


def _task(a):
    sid, cfg, strat, param, margin = a
    from eval.runner import run
    from predict.features import track_features
    from predict.train import load_entry
    from sim import world
    from sim.sampler import load_scenario
    em = load_entry("entry_Cp") if strat == "Cp" else load_entry("entry_E")
    sc = load_scenario(sid)
    sc["id"] = sid
    r = run(sc, cfg, strat, param=param, noisy=True, emodel=em, margin=margin, record=True)
    edges = world.occluder_edges(sc["layout"])
    out = []
    for e in r["episodes"]:
        rec = r["record"][e["i0"]]
        kinds = {k for k, _ in rec["causes"]}
        if "unseen" in kinds and not (kinds & {"inside", "entering"}):
            out.append(("Can't see behind stack", sc["family"]))
            continue
        trk = {q["tid"]: q for q in rec["tracks"]}
        for kind, tid in rec["causes"]:
            q = trk.get(tid)
            if q is None:
                continue
            if kind == "inside":
                out.append((why_inside(rec["st"], q), sc["family"]))
            elif kind == "entering":
                ed = np.min(np.hypot(q["x"] - edges[:, 0], q["y"] - edges[:, 1]))
                X = track_features(rec["zone"], rec["st"], [q], {}, np.array([ed]), sc["hz"])
                out.append((why_entering(em.booster, X)[0], sc["family"]))
            break
    return out


def main():
    cfg = load_config()
    op = json.loads(p("outputs/operating_points.json").read_text())
    strat = "Cp" if "Cp" in op["points"] else "C"
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    ids = idx[(idx.split == "test")].id.values[:1500]
    with Pool(max(os.cpu_count() - 1, 1)) as pool:
        res = pool.map(_task, [(int(i), cfg, strat, op["points"][strat]["param"], op["margin_for_E"]) for i in ids], chunksize=8)
    flat = [x for r in res for x in r]
    cnt = Counter(ph for ph, _ in flat)
    by_cls = {"danger": Counter(ph for ph, f in flat if f.startswith("S")), "safe": Counter(ph for ph, f in flat if f.startswith("N"))}
    write_json(p("outputs/reasons.json"), dict(strategy=strat, n_onsets=len(flat), counts=dict(cnt),
                                               by_class={k: dict(v) for k, v in by_cls.items()}))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viz.style import C, fonts
    fonts()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    vals = [cnt.get(ph, 0) for ph in PHRASES]
    ax.barh(PHRASES[::-1], vals[::-1], color=C["amber"])
    for y, v in enumerate(vals[::-1]):
        ax.text(v, y, f" {v}", va="center", color=C["paper"], fontsize=11)
    ax.set_xlabel("alarm onsets (test scenarios)")
    ax.set_title(f"SIMULATED · Why Headstart alarmed ({len(flat)} alarm onsets, SHAP on the entry predictor)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(p("outputs/reasons_summary.png"), dpi=200)
    fig.savefig(p("outputs/reasons_summary.svg"))
    print(dict(cnt))


if __name__ == "__main__":
    main()
