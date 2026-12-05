"""Writes outputs/report.md (all result tables, for reference; README.md is written by hand) from eval/README_template.md + outputs/*.json + outputs/numbers.json (no hand-typed numbers).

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
        sc = zq.get("shrink_correct_P")
        L.append(f"\nShrink when stopped (P): {100 * sc:.0f} % of stopped frames show footprint + margin." if isinstance(sc, (int, float)) else "")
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
    return "\n".join(L)


def glance_md():
    """Headline comparison, Headstart (C) vs the fixed fence (A), straight from the result files."""
    r, o = J("outputs/results.json"), J("outputs/outcomes.json")
    if not r or not o:
        return PEND
    T, R = r["test"]["noisy"], o["results"]
    c, a = R["C"], R["A"]
    n = c["ideal"]["n"]
    sl = lambda x: 100 * x.get("realistic", x["ideal"]).get("productivity", x["ideal"].get("productivity", {})).get("slow_share", float("nan"))
    rows = [("Near misses prevented, ideal driver", f"{c['ideal']['prevented']} of {n:,}", f"{a['ideal']['prevented']} of {n:,}"),
            ("Near misses prevented, realistic driver (alarm fatigue)", f"{c['realistic']['prevented']}", f"{a['realistic']['prevented']}"),
            ("Near misses prevented, with a speed limiter", f"{c['limiter']['prevented']}", f"{a['limiter']['prevented']}"),
            ("Median warning lead time", f"{T['C']['median_lead']:.1f} s", f"{T['A']['median_lead']:.1f} s"),
            ("Time slowed down on safe runs", f"{sl(c):.0f} %", f"{sl(a):.0f} %"),
            ("False alarms per hour of operation", f"{T['C']['fa_per_h']:.1f}", f"{T['A']['fa_per_h']:.1f}"),
            ("**Stops per 100 safe runs (the cost)**", f"**{T['C']['stops_per_100']:.1f}**", f"**{T['A']['stops_per_100']:.1f}**")]
    return "\n".join(["| | Headstart | Fixed fence |", "|---|---|---|"] + [f"| {k} | {x} | {y} |" for k, x, y in rows])


def honest_md():
    N = J("outputs/numbers.json") or {}
    hs = N.get("honesty_switch", {})
    if hs.get("triggered"):
        return ("**The honest read.** Headstart prevents nearly twice as many near misses and keeps the forklift slowed less "
                "of the time, but it brings the forklift to a stop more than twice as often on runs where nobody was at risk. "
                "That is a trade-off, not a clean win, and cutting those stops is the main thing to improve next.")
    return "**The honest read.** " + N.get("sentences", {}).get("headline", PEND)


def hunt_md():
    rows = [("Blind-spot hunter (MAP-Elites) vs Headstart", "outputs/hunt_C_hunt.json"),
            ("Random search vs Headstart", "outputs/hunt_C_random.json"),
            ("Fresh hunter vs Headstart retrained on the hunter's finds (C+)", "outputs/hunt_Cp_hunt.json")]
    L = ["| Search | Late warnings found per 1,000 evaluations | Budget |", "|---|---|---|"]
    for name, f in rows:
        d = J(f)
        if d:
            L.append(f"| {name} | {d['failures_per_1000_budget']:.0f} | {d['budget']:,} |")
    return "\n".join(L)


def site_md():
    I = J("outputs/interventions.json")
    if not I:
        return PEND
    o = I["options"]
    L = [f"Closed loop, ideal driver, {I['n']} test near misses, Headstart C{'+' if I.get('strategy') == 'Cp' else ''}:", "",
         "| Fix | Near misses prevented | Change | Floor where no warning can come in time |", "|---|---|---|---|"]
    order = ["baseline"] + sorted((k for k in o if k != "baseline"), key=lambda k: -o[k]["extra_prevented"])
    for k in order:
        v = o[k]
        um = v.get("unwarnable_m2")
        change = "" if k == "baseline" else f"{v['extra_prevented']:+d}"
        area = "" if um is None else f"{um:.0f} m²"
        L.append(f"| {v.get('label', k)} | {v['prevented']} | {change} | {area} |")
    best = max((k for k in o if k != "baseline"), key=lambda k: o[k]["extra_prevented"])
    if o[best]["extra_prevented"] <= 0:
        L += ["", "No tested fix prevented more near misses. Moving the staging stacks shrinks the floor where no warning can come "
                  "in time, but with less unseen floor the visibility layer slows the forklift less, so fewer near misses are prevented."]
    return "\n".join(L)


def perception_md():
    d, q = J("outputs/detector_finetune.json"), J("outputs/perception_report.json")
    L = ["| Measure | Value |", "|---|---|"]
    if d:
        L += [f"| Detector mAP50 / mAP50-95 (held-out cameras and scenarios) | {d['map50']:.2f} / {d['map50_95']:.2f} |",
              f"| Detector mAP50, dim light | {d['dim_light_map50']:.2f} |",
              f"| Training / validation images | {d['n_train']:,} / {d['n_val'] + d.get('n_val_dim', 0):,} |"]
    if q:
        L += [f"| Person recall when visible | {q['person_recall_when_visible']:.2f} |",
              f"| Person position error, median | {q['person_pos_err_median_m']:.2f} m |",
              f"| Ghost tracks | {q['ghost_tracks_per_min']:.2f} per minute |",
              f"| Forklift detected / position error, median | {100 * q['forklift_detect_rate']:.0f} % / {q['forklift_err_median_m']:.2f} m |",
              f"| Load (pallet on forks) read correctly | {100 * q['load_accuracy']:.0f} % |",
              f"| Rendered test clips | {q['n_clips']} |"]
    return "\n".join(L)


def assumptions_md():
    lines = p("configs/default.yaml").read_text().splitlines()
    out = ["| Parameter | Value | Note |", "|---|---|---|"]
    sec = ""
    for ln in lines:
        if ln and not ln.startswith(" ") and ln.endswith(":"):
            sec = ln[:-1]
        if "# ASSUMPTION" in ln and not ln.lstrip().startswith("#"):
            k, _, rest = ln.strip().partition(":")
            val, _, note = rest.partition("#")
            out.append(f"| {sec}.{k} | {val.strip()} | {note.replace('ASSUMPTION', '').strip()} |")
    return "\n".join(out)


def main():
    tpl = p("eval/README_template.md").read_text()
    N = J("outputs/numbers.json") or {"sentences": {}}
    S = N.get("sentences", {})
    links = J("submission/links.json") or {}
    txt = (tpl.replace("{{GLANCE}}", glance_md()).replace("{{HONEST}}", honest_md()).replace("{{HUNT}}", hunt_md())
           .replace("{{SITE}}", site_md()).replace("{{PERCEPTION}}", perception_md())
           .replace("{{RESULTS}}", results_md()).replace("{{ASSUMPTIONS}}", assumptions_md())
           .replace("{{REPO}}", links.get("repo", REPO_URL))
           .replace("{{VIDEO}}", "[submission/demo_video.mp4](submission/demo_video.mp4)"))
    p("outputs/report.md").write_text(txt)
    print("outputs/report.md written (README.md is written by hand)")


if __name__ == "__main__":
    main()
