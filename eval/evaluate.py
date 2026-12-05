"""Stage 6: evaluation of every strategy on the scenario pool (ground-truth tracks and GT + calibrated noise).

    python -m eval.evaluate            -> outputs/operating_points.json, outputs/results.json, outputs/eval_*.parquet

1. sweep every strategy's parameter on VAL (noisy tracks), pick the operating point with the same rule
   (best median lead at <= budget FA/h); E strategies use P's chosen margin
2. TEST at the operating points: noisy tracks and ground-truth tracks, bootstrap 95 % CIs
3. breakdowns (segment, family, light, clothing, camera height, load, path type)
4. V result: step-outs from unseen space (S1, S5, S7), P vs P+V and P+E vs C
5. false-alarm controls: ablation (each control off) on C — FA/h, misses, lead, and false alarms by cause
6. second camera (Cam-2 above the rack-end corner) fused in the ground plane
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from eval.metrics import bootstrap, pick_operating_point, set_rate, summarize
from eval.sweep import grids, run_many
from hsutil import load_config, p, write_json
from zone.control import STRATEGIES

ABLATIONS = ["two_tier", "ttc_gate", "path_aware", "shrink_at_stop", "debounce", "track_filter", "fusion", "verified_empty"]


def per_param(df):
    out = {}
    for (s, prm), g in df.groupby(["strategy", "param"]):
        out.setdefault(s, {})[float(prm)] = summarize(g)
    return out


def cam_bin(h):
    return "3-4.5 m" if h < 4.5 else ("4.5-6 m" if h < 6 else "6-8 m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of steps: sweep,test,breakdown,v,ablation,cam2")
    a = ap.parse_args()
    cfg = load_config()
    set_rate(cfg)
    B = cfg["control"]["operating_fa_per_h"]
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    val = idx[idx.split == "val"].id.values
    test = idx[idx.split == "test"].id.values
    if a.limit:
        val, test = val[: a.limit], test[: a.limit]
    steps = set((a.only or "sweep,test,breakdown,v,ablation,cam2").split(","))
    if "cp" in steps and "sweep" not in (a.only or ""):
        a.skip_sweep = True
    t0 = time.time()
    have_cp = p("models/entry_Cp.txt").exists()
    strategies = [s for s in STRATEGIES if s != "Cp" or have_cp]

    # ---- 1. operating points on VAL
    opf = p("outputs/operating_points.json")
    if "sweep" in steps and not a.skip_sweep:
        g = grids(cfg)
        g1 = [c for c in g if c[0] in ("A", "B", "P", "PV")]
        sw1 = run_many(val, cfg, g1, noisy=True)
        pp1 = per_param(sw1)
        mP, _ = pick_operating_point(pp1["P"], B)
        g2 = [c for c in g if c[0] in ("PE", "C", "Cp")]
        sw2 = run_many(val, cfg, g2, noisy=True, margin=mP)
        sw = pd.concat([sw1, sw2])
        sw.to_parquet(p("outputs/eval_sweep_val.parquet"))
        pp = per_param(sw)
        points = {}
        for s in strategies:
            if s not in pp:
                continue
            prm, met = pick_operating_point(pp[s], B)
            points[s] = dict(param=prm, met_budget=met, val=pp[s][prm], curve={str(k): v for k, v in pp[s].items()})
        op = dict(budget_fa_per_h=B, margin_for_E=mP, points=points, n_val=int(len(val)))
        write_json(opf, op)
        print("operating points", {s: (v["param"], v["met_budget"]) for s, v in points.items()}, f"{time.time() - t0:.0f}s", flush=True)
    op = json.loads(opf.read_text())
    combos = [(s, v["param"]) for s, v in op["points"].items()]
    mE = op["margin_for_E"]
    res = json.loads(p("outputs/results.json").read_text()) if p("outputs/results.json").exists() else {}
    res["operating_points"] = {s: dict(param=v["param"], met_budget=v["met_budget"]) for s, v in op["points"].items()}

    # ---- 1b. C+ after the hunter: own operating point on VAL, then TEST rows appended
    if "cp" in steps and have_cp:
        g = [c for c in grids(cfg) if c[0] == "Cp"]
        sw = run_many(val, cfg, g, noisy=True, margin=mE)
        pp = per_param(sw)["Cp"]
        prm, met = pick_operating_point(pp, B)
        op["points"]["Cp"] = dict(param=prm, met_budget=met, val=pp[prm], curve={str(k): v for k, v in pp.items()})
        res["operating_points"]["Cp"] = dict(param=prm, met_budget=met)
        for noisy in (True, False):
            tag = "noisy" if noisy else "gt"
            df = run_many(test, cfg, [("Cp", prm)], noisy=noisy, margin=mE)
            f_t = p(f"outputs/eval_test_{tag}.parquet")
            old = pd.read_parquet(f_t)
            pd.concat([old[old.strategy != "Cp"], df]).to_parquet(f_t)
            m = summarize(df)
            m["ci"] = bootstrap(df, cfg["eval"]["bootstrap"])
            res.setdefault("test", {}).setdefault(tag, {})["Cp"] = m
            if noisy:
                op["points"]["Cp"]["test"] = m
        write_json(opf, op)
        print("C+", prm, met, res["test"]["noisy"]["Cp"]["median_lead"], res["test"]["noisy"]["Cp"]["fa_per_h"], flush=True)
    # ---- 2. TEST
    if "test" in steps:
        out = {}
        for noisy in (True, False):
            df = run_many(test, cfg, combos, noisy=noisy, margin=mE)
            df.to_parquet(p(f"outputs/eval_test_{'noisy' if noisy else 'gt'}.parquet"))
            tag = "noisy" if noisy else "gt"
            out[tag] = {}
            for s, g in df.groupby("strategy"):
                m = summarize(g)
                m["ci"] = bootstrap(g, cfg["eval"]["bootstrap"])
                out[tag][s] = m
                if noisy:
                    op["points"][s]["test"] = m
            print("test", tag, {s: (round(v["median_lead"], 2), round(v["fa_per_h"], 1)) for s, v in out[tag].items()},
                  f"{time.time() - t0:.0f}s", flush=True)
        res["test"] = out
        write_json(opf, op)
    # ---- 3. breakdowns
    if "breakdown" in steps:
        df = pd.read_parquet(p("outputs/eval_test_noisy.parquet")).merge(
            idx[["id", "light", "clothing", "cam_h", "loaded", "path_type", "wet"]], on="id")
        df["cam_h_bin"] = df.cam_h.map(cam_bin)
        bd = {}
        for col in ("segment", "family", "light", "clothing", "cam_h_bin", "loaded", "path_type", "wet"):
            bd[col] = {}
            for (s, k), g in df.groupby(["strategy", col]):
                m = summarize(g)
                bd[col].setdefault(str(k), {})[s] = {kk: m[kk] for kk in ("n_danger", "n_safe", "median_lead", "miss_rate",
                                                                         "actionable", "fa_per_h", "slow_share")}
        res["breakdown"] = bd
    # ---- 4. V result
    if "v" in steps:
        df = pd.read_parquet(p("outputs/eval_test_noisy.parquet"))
        sub = df[df.family.isin(["S1", "S5", "S7"])]
        vr = {}
        for fam in ("S1", "S5", "S7", "all"):
            g = sub if fam == "all" else sub[sub.family == fam]
            vr[fam] = {s: dict(n=int(len(gg)), warned=float(gg.lead.notna().mean()),
                               median_lead=float(gg.lead.fillna(0).median()),
                               actionable=float((gg.lead.fillna(-1) >= gg.required_lead).mean()))
                       for s, gg in g.groupby("strategy")}
        res["v_result"] = vr
    # ---- 5. ablation of false-alarm controls on C (and fence/baselines unaffected)
    if "ablation" in steps:
        s_c = "C"
        base = [(s_c, op["points"][s_c]["param"])]
        ab = {}
        rows = []
        for ctl in ["none"] + ABLATIONS:
            ctrl = None if ctl == "none" else {ctl: False}
            df = run_many(test[:1500], cfg, base, noisy=True, margin=mE, ctrl=ctrl)
            df["ablation"] = ctl
            rows.append(df)
            m = summarize(df)
            causes = {c[2:]: int(df[df.cls == "safe"][c].fillna(0).sum()) for c in df.columns if c.startswith("c_")}
            ab[ctl] = dict(fa_per_h=m["fa_per_h"], miss_rate=m["miss_rate"], median_lead=m["median_lead"],
                           stops_per_100=m["stops_per_100"], slow_share=m["slow_share"], fa_causes=causes)
            print("ablation", ctl, round(m["fa_per_h"], 2), round(m["median_lead"], 2), flush=True)
        pd.concat(rows).to_parquet(p("outputs/eval_ablation.parquet"))
        res["ablation"] = ab
        res["ablation_n_scenarios"] = int(min(len(test), 1500))
    # ---- 6. second camera
    if "cam2" in steps:
        sub_ids = idx[(idx.split == "test") & (idx.segment == "AISLE")].id.values[:1500]
        cr = {}
        for name, cams in (("base", None), ("base+cam_2", ["cam_A", "cam_X", "cam_D", "cam_2"])):
            df = run_many(sub_ids, cfg, [c for c in combos if c[0] in ("P", "PV", "C")], noisy=True, margin=mE, cams=cams)
            cr[name] = {s: summarize(g) for s, g in df.groupby("strategy")}
        res["second_camera"] = dict(segment="AISLE", n=int(len(sub_ids)), results=cr)
    # FA by cause at the operating points (noisy test)
    if p("outputs/eval_test_noisy.parquet").exists():
        df = pd.read_parquet(p("outputs/eval_test_noisy.parquet"))
        saf = df[df.cls == "safe"]
        fc = {}
        for s, g in saf.groupby("strategy"):
            causes = {}
            for _, r in g[g.n_eps > 0].iterrows():
                if r.ep_glitch:
                    k = "detector glitch"
                elif "unseen" in r.ep_causes and "inside" not in r.ep_causes and "entering" not in r.ep_causes:
                    k = "unseen space"
                else:
                    k = {"N1": "stopped forklift", "N2": "walkway", "N3": "crossing ahead", "N4": "behind",
                         "N5": "no person", "N6": "worker far from path"}.get(r.family, r.family)
                causes[k] = causes.get(k, 0) + int(r.n_eps)
            fc[s] = causes
        res["fa_by_cause"] = fc
    res["elapsed_s"] = round(time.time() - t0, 1)
    write_json(p("outputs/results.json"), res)
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
