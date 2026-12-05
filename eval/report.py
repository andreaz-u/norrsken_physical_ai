"""Writes README.md from the template below + outputs/*.json + outputs/numbers.json (no hand-typed numbers).

    python -m eval.report
"""
from __future__ import annotations

import json

import yaml

from hsutil import load_config, p

PEND = "[PENDING]"
REPO_URL = "https://github.com/andreaz-u/norrsken_physical_ai"


def J(rel):
    f = p(rel)
    return json.loads(f.read_text()) if f.exists() else None


def fmt(x, nd=2):
    return PEND if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def results_md():
    r, o, zq, op = J("outputs/results.json"), J("outputs/outcomes.json"), J("outputs/zone_quality_gt.json"), J("outputs/operating_points.json")
    if not r:
        return "Results are written here by `python -m eval.report` after `run_all.py`."
    lab = {"A": "A fixed fence", "B": "B fixed-size moving zone", "P": "P physics zone", "PV": "P+V (+ visibility)",
           "PE": "P+E (+ entry predictor)", "C": "C Headstart (P+V+E)", "Cp": "C+ retrained on hunter failures"}
    T = r.get("test", {}).get("noisy", {})
    G = r.get("test", {}).get("gt", {})
    L = ["### Warnings and false alarms (test scenarios, perception-noise tracks; ground-truth tracks in brackets)", "",
         "| Strategy | Operating point | Median lead, s [95 % CI] | Miss rate | Actionable | False alarms / h of operation [95 % CI] | Stops / 100 safe manoeuvres |",
         "|---|---|---|---|---|---|---|"]
    for s in ("A", "B", "P", "PV", "PE", "C", "Cp"):
        if s not in T:
            continue
        m, ci, g = T[s], T[s].get("ci", {}), G.get(s, {})
        pt = r["operating_points"].get(s, {})
        L.append(f"| {lab[s]} | {pt.get('param')}{'' if pt.get('met_budget') else ' (budget not met: lowest-FA setting)'} | "
                 f"{m['median_lead']:.2f} [{ci['median_lead'][0]:.2f}–{ci['median_lead'][1]:.2f}] ({fmt(g.get('median_lead'))}) | "
                 f"{m['miss_rate']:.2f} | {m['actionable']:.2f} | {m['fa_per_h']:.1f} [{ci['fa_per_h'][0]:.1f}–{ci['fa_per_h'][1]:.1f}] "
                 f"({fmt(g.get('fa_per_h'), 1)}) | {m['stops_per_100']:.1f} |")
    if o:
        R = o["results"]
        L += ["", "### Outcomes in closed loop (test near misses)", "",
              "| Strategy | Ideal driver: prevented / mitigated / not | Realistic driver (fatigue) prevented | + speed limiter prevented | Slow-mode share on safe runs | Route time lost / shift |",
              "|---|---|---|---|---|---|"]
        for s in ("A", "B", "P", "PV", "PE", "C", "Cp"):
            if s not in R:
                continue
            i = R[s]["ideal"]
            rl, lm = R[s].get("realistic", {}), R[s].get("limiter", {})
            pr = rl.get("productivity", i.get("productivity", {}))
            L.append(f"| {lab[s]} | {i['prevented']} / {i['mitigated']} / {i['not_prevented']} of {i['n']} "
                     f"[{100 * i['prevented_ci'][0]:.0f}–{100 * i['prevented_ci'][1]:.0f} %] | "
                     f"{str(rl['prevented']) + ' (p_comply ' + format(rl['p_comply'], '.2f') + ')' if rl else '–'} | "
                     f"{lm.get('prevented', '–')} | {100 * pr.get('slow_share', float('nan')):.1f} % | {pr.get('lost_min_per_shift', float('nan')):.1f} min |")
        sens = [f"{s}: " + ", ".join(f"{k.split('rt')[1]} s → {R[s][k]['prevented']}" for k in R[s] if k.startswith("ideal_rt"))
                for s in ("A", "C") if s in R]
        L += ["", "Driver-reaction sensitivity (ideal driver, prevented): " + "; ".join(sens)]
    if zq:
        L += ["", "### Zone quality vs the true stopping envelope (ground-truth tracks)", "",
              "| Zone | Median abs. length error (m) | Mean error (m) | Correlation with true distance | Median abs. error after removing the bias (m) | Coverage of true envelope (median) | Excess area (m², median) | Inside precision / recall |",
              "|---|---|---|---|---|---|---|---|"]
        for z in ("B", "P"):
            q = zq[z]
            L.append(f"| {z} | {q['len_err_median_abs']:.2f} | {q['len_err_mean']:+.2f} | {q.get('len_corr', float('nan')):.2f} | "
                     f"{q.get('len_err_median_abs_debiased', float('nan')):.2f} | {q['coverage_median']:.2f} | {q['excess_m2_median']:.1f} | "
                     f"{q['inside_precision']:.2f} / {q['inside_recall']:.2f} |")
        L.append("\nP is sized for the worst case of the stated ranges (reaction 1.8 s, 1.5 m/s² × 0.6 loaded), so it is "
                 "deliberately longer than the true stopping distance; what matters is that it follows it. With perception-noise "
                 "tracks see `outputs/zone_quality_noisy.json` (forklift speed estimation is the weak point).")
        L.append(f"\nShrink when stopped (P): {zq.get('shrink_correct_P')} of stopped frames show footprint + margin.")
    v = r.get("v_result")
    if v:
        L += ["", "### Knows what it can't see: step-outs from unseen space (S1, S5, S7)", "",
              "| Family | P warned in time | P+V warned in time | P median lead | P+V median lead |", "|---|---|---|---|---|"]
        for f in ("S1", "S5", "S7", "all"):
            if "P" in v.get(f, {}) and "PV" in v[f]:
                L.append(f"| {f} (n={v[f]['P']['n']}) | {v[f]['P']['actionable']:.2f} | {v[f]['PV']['actionable']:.2f} | "
                         f"{v[f]['P']['median_lead']:.2f} s | {v[f]['PV']['median_lead']:.2f} s |")
    ab = r.get("ablation")
    if ab:
        L += ["", f"### False-alarm controls: each switched off on C ({r.get('ablation_n_scenarios')} test scenarios)", "",
              "| Control off | False alarms / h | Miss rate | Median lead (s) | Slow-mode share |", "|---|---|---|---|---|"]
        for k, m in ab.items():
            L.append(f"| {k} | {m['fa_per_h']:.1f} | {m['miss_rate']:.2f} | {m['median_lead']:.2f} | {100 * m['slow_share']:.1f} % |")
    fc = r.get("fa_by_cause")
    if fc:
        L += ["", "False-alarm episodes by cause (safe test runs): " + "; ".join(
            f"**{s}** " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])) for s, c in fc.items() if s in ("A", "B", "C"))]
    cam = r.get("second_camera")
    if cam:
        b, a = cam["results"]["base"], cam["results"]["base+cam_2"]
        L += ["", f"Second camera (Cam-2 above the rack-end corner, AISLE test scenarios, n={cam['n']}): C median lead "
                  f"{b['C']['median_lead']:.2f} s → {a['C']['median_lead']:.2f} s, false alarms {b['C']['fa_per_h']:.1f} → {a['C']['fa_per_h']:.1f} /h."]
    for name, f in (("Detector", "outputs/detector_finetune.json"), ("Perception on renders", "outputs/perception_report.json"),
                    ("Hunter vs C", "outputs/hunt_C_hunt.json"), ("Random search vs C", "outputs/hunt_C_random.json"),
                    ("Fresh hunter vs C+", "outputs/hunt_Cp_hunt.json"), ("Interventions", "outputs/interventions.json")):
        d = J(f)
        if d:
            keep = {k: v for k, v in d.items() if not isinstance(v, (list, dict)) or k in ("kinds",)}
            L.append(f"\n**{name}** (`{f}`): " + ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}" for k, v in list(keep.items())[:12]))
    return "\n".join(L)


def assumptions_md():
    lines = p("configs/default.yaml").read_text().splitlines()
    out = ["| Parameter | Value | Note |", "|---|---|---|"]
    sec = ""
    for ln in lines:
        if ln and not ln.startswith(" ") and ln.endswith(":"):
            sec = ln[:-1]
        if "# ASSUMPTION" in ln:
            k, _, rest = ln.strip().partition(":")
            val, _, note = rest.partition("#")
            out.append(f"| {sec}.{k} | {val.strip()} | {note.replace('ASSUMPTION', '').strip()} |")
    return "\n".join(out)


def main():
    tpl = p("eval/README_template.md").read_text()
    N = J("outputs/numbers.json") or {"sentences": {}}
    S = N.get("sentences", {})
    links = J("submission/links.json") or {}
    txt = (tpl.replace("{{HEADLINE}}", S.get("headline", PEND)).replace("{{PRODUCTIVITY}}", S.get("productivity", PEND))
           .replace("{{RESULTS}}", results_md()).replace("{{ASSUMPTIONS}}", assumptions_md())
           .replace("{{REPO}}", links.get("repo", REPO_URL))
           .replace("{{VIDEO}}", "`submission/demo_video.mp4`"))
    p("README.md").write_text(txt)
    print("README.md written")


if __name__ == "__main__":
    main()
