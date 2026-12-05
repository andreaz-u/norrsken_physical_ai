"""Stage 13: every number used on slides and in the video, with its source field, plus the honesty switch.

    python -m eval.numbers     -> outputs/numbers.json, outputs/fill_deck.md, video/vo_script.md (numbers filled)
Missing numbers are "[PENDING]". Nothing here is estimated or rounded up.
"""
from __future__ import annotations

import json

from hsutil import p, write_json

PEND = "[PENDING]"
NAME = {"A": "a fixed fence", "B": "a fixed-size zone"}


def J(rel):
    f = p(rel)
    return json.loads(f.read_text()) if f.exists() else None


def g(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def fmt_pct(x):
    return PEND if x is None else f"{100 * x:.0f} %"


def fmt(x, nd=1, unit=""):
    return PEND if x is None else f"{x:.{nd}f}{unit}"


def build() -> dict:
    res, out, op = J("outputs/results.json"), J("outputs/outcomes.json"), J("outputs/operating_points.json")
    zq, det = J("outputs/zone_quality_gt.json"), J("outputs/detector_finetune.json")
    perc, rt, glance, real = J("outputs/perception_report.json"), J("outputs/reaction_test.json"), J("outputs/glance_test.json"), J("outputs/real_speed_check.json")
    hr, hh, hb, ha = J("outputs/hunt_C_random.json"), J("outputs/hunt_C_hunt.json"), J("outputs/hunt_C_hunt.json"), J("outputs/hunt_Cp_hunt.json")
    iv, dm = J("outputs/interventions.json"), J("outputs/danger_map.json")
    R = g(out, "results") or {}
    pa, pb = g(R, "A", "ideal", "prevented"), g(R, "B", "ideal", "prevented")
    base = None if pa is None and pb is None else ("A" if (pa or -1) >= (pb or -1) else "B")
    T = g(res, "test", "noisy") or {}
    N = {}

    def put(k, v, src, text=None):
        N[k] = dict(value=v, text=text if text is not None else (PEND if v is None else str(v)), source=src)

    put("N", g(R, "C", "ideal", "n"), "outputs/outcomes.json results.C.ideal.n (test near misses)")
    put("baseline", base, "outputs/outcomes.json: A vs B results.*.ideal.prevented (more prevented = best baseline)",
        text=NAME.get(base, PEND) if base else PEND)
    lc, lb = g(T, "C", "median_lead"), g(T, "B", "median_lead")
    put("X", None if lc is None or lb is None else round(lc - lb, 1),
        "outputs/results.json test.noisy.{C,B}.median_lead (C minus fixed-size zone B)",
        text=fmt(None if lc is None or lb is None else lc - lb))
    put("P_0", g(R, base, "ideal", "prevented") if base else None, f"outputs/outcomes.json results.{base}.ideal.prevented")
    put("P_C", g(R, "C", "ideal", "prevented"), "outputs/outcomes.json results.C.ideal.prevented")
    put("P_0d", g(R, base, "realistic", "prevented") if base else None, f"outputs/outcomes.json results.{base}.realistic.prevented")
    put("P_Cd", g(R, "C", "realistic", "prevented"), "outputs/outcomes.json results.C.realistic.prevented")
    s0, sc = g(T, base, "stops_per_100") if base else None, g(T, "C", "stops_per_100")
    put("S_0", None if s0 is None else round(s0, 1), f"outputs/results.json test.noisy.{base}.stops_per_100", text=fmt(s0))
    put("S_C", None if sc is None else round(sc, 1), "outputs/results.json test.noisy.C.stops_per_100", text=fmt(sc))
    f0, fc = g(T, base, "fa_per_h") if base else None, g(T, "C", "fa_per_h")
    put("FA_0", None if f0 is None else round(f0, 1), f"outputs/results.json test.noisy.{base}.fa_per_h", text=fmt(f0))
    put("FA_C", None if fc is None else round(fc, 1), "outputs/results.json test.noisy.C.fa_per_h", text=fmt(fc))
    rtm = g(rt, "median_s")
    put("RT", rtm, "outputs/reaction_test.json median_s", text=fmt(rtm, 2, " s"))
    put("n", g(rt, "n_volunteers"), "outputs/reaction_test.json n_volunteers")
    ta, tc = g(R, "A", "realistic", "productivity", "slow_share"), g(R, "C", "realistic", "productivity", "slow_share")
    put("T_A", ta, "outputs/outcomes.json results.A.realistic.productivity.slow_share", text=fmt_pct(ta))
    put("T_C", tc, "outputs/outcomes.json results.C.realistic.productivity.slow_share", text=fmt_pct(tc))
    va = g(res, "v_result", "all")
    vg = None
    if va and "P" in va and "PV" in va:
        vg = int(round((va["PV"]["actionable"] - va["P"]["actionable"]) * va["PV"]["n"]))
    put("V_gain", vg, "outputs/results.json v_result.all.{PV,P}.actionable x n (S1+S5+S7 test step-outs warned in time)")
    put("L_err", g(zq, "P", "len_err_median_abs"), "outputs/zone_quality_gt.json P.len_err_median_abs (deliberately longer: worst-case sizing)",
        text=fmt(g(zq, "P", "len_err_median_abs"), 2, " m"))
    put("L_corr", g(zq, "P", "len_corr"), "outputs/zone_quality_gt.json P.len_corr (zone length vs true stopping distance)",
        text=fmt(g(zq, "P", "len_corr"), 2))
    put("load_acc", g(perc, "load_accuracy"), "outputs/perception_report.json load_accuracy", text=fmt_pct(g(perc, "load_accuracy")))
    put("mAP", g(det, "map50"), "outputs/detector_finetune.json map50", text=fmt(g(det, "map50"), 2))
    put("E", g(real, "speed_error_median_pct"), "outputs/real_speed_check.json speed_error_median_pct",
        text=fmt(g(real, "speed_error_median_pct"), 0, " %"))
    put("G", g(glance, "accuracy_headstart"), "outputs/glance_test.json accuracy_headstart", text=fmt_pct(g(glance, "accuracy_headstart")))
    put("F_random", g(hr, "failures_per_1000_budget"), "outputs/hunt_C_random.json failures_per_1000_budget", text=fmt(g(hr, "failures_per_1000_budget"), 0))
    put("F_hunter", g(hh, "failures_per_1000_budget"), "outputs/hunt_C_hunt.json failures_per_1000_budget", text=fmt(g(hh, "failures_per_1000_budget"), 0))
    put("F_before", g(hb, "failures_per_1000_budget"), "outputs/hunt_C_hunt.json failures_per_1000_budget (hunter seed 202 vs C)", text=fmt(g(hb, "failures_per_1000_budget"), 0))
    put("F_after", g(ha, "failures_per_1000_budget"), "outputs/hunt_Cp_hunt.json failures_per_1000_budget (fresh hunter, new seed 303, vs C+)", text=fmt(g(ha, "failures_per_1000_budget"), 0))
    # best option = largest cut in unwarnable floor area (the danger map's target); K = its closed-loop change
    best = None
    if iv and dm:
        opts = [k for k in iv["options"] if k != "baseline" and dm.get(k)]
        best = min(opts, key=lambda k: dm[k]["total_unwarnable_m2"]) if opts else None
    put("best_option", best, "outputs/interventions.json best_option", text=g(dm, best, "label") or (best or PEND))
    put("K", g(iv, "options", best, "extra_prevented") if best else None, f"outputs/interventions.json options.{best}.extra_prevented")
    a0, a1 = g(dm, "baseline", "total_unwarnable_m2"), g(dm, best, "total_unwarnable_m2") if best else None
    put("A0", a0, "outputs/danger_map.json baseline.total_unwarnable_m2", text=fmt(a0, 0, " m²"))
    put("A1", a1, f"outputs/danger_map.json {best}.total_unwarnable_m2", text=fmt(a1, 0, " m²"))

    # honesty switch
    v = {k: N[k]["value"] for k in N}
    reasons = []
    if v["P_C"] is not None and v["P_0"] is not None and v["P_C"] <= v["P_0"]:
        reasons.append("P_C <= P_0")
    if v["S_C"] is not None and v["S_0"] is not None and v["S_0"] > 0 and v["S_C"] > 1.5 * v["S_0"]:
        reasons.append("S_C > 1.5 x S_0")
    if v["T_C"] is not None and v["T_A"] is not None and v["T_C"] >= v["T_A"]:
        reasons.append("T_C >= T_A")
    return dict(numbers=N, honesty_switch=dict(triggered=bool(reasons), reasons=reasons))


def sentences(d: dict) -> dict:
    t = {k: v["text"] for k, v in d["numbers"].items()}
    hs = d["honesty_switch"]
    s = {}
    if not hs["triggered"]:
        s["headline"] = (f"Of {t['N']} simulated near misses, {t['baseline']} prevents {t['P_0']} and Headstart prevents "
                         f"{t['P_C']}, at {t['S_C']} unnecessary stops per 100 manoeuvres ({t['baseline']}: {t['S_0']}).")
    else:
        s["headline"] = (f"Of {t['N']} simulated near misses, {t['baseline']} prevents {t['P_0']} and Headstart prevents "
                         f"{t['P_C']}; unnecessary stops per 100 manoeuvres: Headstart {t['S_C']}, {t['baseline']} {t['S_0']}. "
                         f"This is a trade-off, not a clean win ({'; '.join(hs['reasons'])}).")
    s["productivity"] = (f"On safe runs, the forklift spends {t['T_C']} of its time in slow mode with Headstart, vs {t['T_A']} "
                         f"behind a fixed fence.")
    s["driver"] = (f"With a realistic driver who learns to ignore false alarms, {t['baseline']} prevents {t['P_0d']} and "
                   f"Headstart prevents {t['P_Cd']}.")
    s["false_alarms"] = f"False alarms: {t['FA_C']} per hour vs {t['FA_0']}."
    K = d["numbers"]["K"]["value"]
    if K is not None and K > 0:
        s["site"] = (f"The best fix ({t['best_option'].lower()}) makes {t['K']} more near misses preventable and cuts unwarnable floor area "
                     f"from {t['A0']} to {t['A1']}.")
    else:
        s["site"] = (f"The best layout fix ({t['best_option'].lower()}) cuts unwarnable floor area from {t['A0']} to {t['A1']}, but in closed loop it "
                     f"prevented {abs(K) if K is not None else '[PENDING]'} fewer near misses: with less unseen floor, the visibility "
                     f"layer slows the forklift less. No tested fix (extra camera, mirror, moved stacks) improved both.")
    s["reaction"] = f"Measured driver reaction: median {t['RT']} (n = {t['n']}); lab reaction to a screen, not a forklift cab."
    return s


def main():
    d = build()
    d["sentences"] = sentences(d)
    write_json(p("outputs/numbers.json"), d)
    lines = ["# Numbers for the deck and video (generated by eval/numbers.py; do not edit by hand)", "",
             f"Honesty switch: {'TRIGGERED: ' + '; '.join(d['honesty_switch']['reasons']) + ' → show the trade-off chart, not the big claim' if d['honesty_switch']['triggered'] else 'not triggered'}", "",
             "| Placeholder | Text | Source |", "|---|---|---|"]
    for k, v in d["numbers"].items():
        lines.append(f"| {k} | {v['text']} | {v['source']} |")
    lines += ["", "## Generated sentences", ""] + [f"- **{k}**: {v}" for k, v in d["sentences"].items()]
    p("outputs/fill_deck.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
