"""Ablation: ground-truth tracks vs perception tracks on the rendered test clips (same scenarios, operating points).

    python -m eval.perception_eval      -> outputs/perception_eval.json (+ merged into outputs/results.json)
Lead times are counted only up to the rendered emergency stop (render_stop), since the rendered forklift brakes there.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from eval.metrics import set_rate, summarize
from eval.runner import run
from hsutil import load_config, p, write_json
from predict.train import load_entry
from sim.sampler import load_scenario


def main():
    cfg = load_config()
    set_rate(cfg)
    op = json.loads(p("outputs/operating_points.json").read_text())
    cal = cfg.get("noise_calibrated") or {}
    bias = tuple(cal.get("forklift_bias_m") or (0.0, 0.0))
    em = {"E": load_entry("entry_E"), "Cp": load_entry("entry_Cp")}
    rows = []
    for f in sorted(p("data/tracks").glob("*/*.pkl")):
        tr = pickle.loads(f.read_bytes())
        sid = int(f.stem)
        sc = load_scenario(sid)
        sc["id"] = sid
        for s, v in op["points"].items():
            e = em["Cp"] if s == "Cp" else (em["E"] if s in ("PE", "C") else None)
            for mode in ("perception", "gt_tracks", "gt_noise"):
                kw = dict(ext=dict(tracks=tr["tracks"], lost=tr["lost"], fl_obs=tr["fl_obs"], load_obs=tr["load_obs"], bias=bias)) \
                    if mode == "perception" else dict(noisy=mode == "gt_noise", cams=[f.parent.name])
                r = run(sc, cfg, s, param=v["param"], emodel=e, margin=op["margin_for_E"] if s in ("PE", "C", "Cp") else None, **kw)
                lead = r.get("lead")
                ib = tr.get("braking_from")
                if lead is not None and ib is not None and sc["labels"]["t_event"] is not None:
                    onset_i = int(round((sc["labels"]["t_event"] - lead) * sc["hz"]))
                    if onset_i > ib:
                        lead = None
                rows.append(dict(id=sid, cam=f.parent.name, family=sc["family"], cls=sc["cls"], strategy=s, mode=mode, lead=lead,
                                 required_lead=sc["labels"]["required_lead"], n_eps=len(r["episodes"]), n_stop_eps=r["stop_eps"],
                                 slow_share=r["slow_share"], duration=len(sc["t"]) / sc["hz"], light=sc["conditions"]["light"]))
    df = pd.DataFrame(rows)
    df.to_parquet(p("outputs/perception_eval.parquet"))
    out = {m: {s: summarize(g) for s, g in d.groupby("strategy")} for m, d in df.groupby("mode")}
    out["by_light_perception_C"] = {lt: summarize(g) for lt, g in df[(df["mode"] == "perception") & (df.strategy == "C")].groupby("light")}
    out["n_clips"] = int(df.id.nunique())
    out["note"] = "single camera per rendered clip (gt_tracks / gt_noise use the same camera); leads counted up to the rendered brake start"
    write_json(p("outputs/perception_eval.json"), out)
    res = json.loads(p("outputs/results.json").read_text())
    res["perception_eval"] = out
    write_json(p("outputs/results.json"), res)
    print(json.dumps({m: {s: (round(v["median_lead"], 2), round(v["fa_per_h"], 1)) for s, v in d.items()} for m, d in out.items()
                      if m in ("perception", "gt_tracks", "gt_noise")}, indent=1))


if __name__ == "__main__":
    main()
