"""Result charts (PNG at 2x + SVG) on the Headstart ink background. Every number is read from outputs/*.json.

Form: emphasis. Headstart (C / C+) in amber, the best baseline in teal, other strategies in a context grey; every
bar is direct-labelled so identity is never colour alone. Outcome bars use the state colours with text labels.

    python -m viz.charts
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hsutil import p
from viz.style import C, fonts
from zone.control import LABEL

fonts()
CTX = "#46536B"
ORDER = ["A", "B", "P", "PV", "PE", "C", "Cp"]
SHORT = {"A": "A fixed fence", "B": "B fixed zone", "P": "P physics", "PV": "P+V", "PE": "P+E", "C": "Headstart (C)",
         "Cp": "Headstart C+"}


def J(name):
    f = p(f"outputs/{name}")
    return json.loads(f.read_text()) if f.exists() else None


def best_baseline():
    o = J("outcomes.json")
    if o:
        r = o["results"]
        a = r.get("A", {}).get("ideal", {}).get("prevented", -1)
        b = r.get("B", {}).get("ideal", {}).get("prevented", -1)
        return "A" if a >= b else "B"
    return "B"


def color_of(s, base):
    if s in ("C", "Cp"):
        return C["amber"]
    if s == base:
        return C["teal"]
    return CTX


def save(fig, name):
    fig.savefig(p(f"outputs/{name}.png"), dpi=200)
    fig.savefig(p(f"outputs/{name}.svg"))
    plt.close(fig)


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def tradeoff():
    op = J("operating_points.json")
    if not op:
        return
    base = best_baseline()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for s in ORDER:
        if s not in op["points"]:
            continue
        cur = op["points"][s]["curve"]
        xs = [max(v["fa_per_h"], 0.05) for v in cur.values()]
        ys = [v["median_lead"] for v in cur.values()]
        o = np.argsort(xs)
        col = color_of(s, base)
        ax.plot(np.array(xs)[o], np.array(ys)[o], "-", color=col, lw=2, alpha=0.9)
        ax.plot(np.array(xs)[o], np.array(ys)[o], "o", color=col, ms=6, mec=C["ink"], mew=1.5)
        pt = op["points"][s]["val"]
        ax.plot([max(pt["fa_per_h"], 0.05)], [pt["median_lead"]], "o", ms=12, mfc="none", mec=col, mew=2)
        ax.annotate(SHORT[s], (max(pt["fa_per_h"], 0.05), pt["median_lead"]), xytext=(8, 6), textcoords="offset points",
                    color=C["paper"], fontsize=10)
    ax.axvline(op["budget_fa_per_h"], color=C["muted"], ls="--", lw=1)
    ax.text(op["budget_fa_per_h"], ax.get_ylim()[1], f" budget {op['budget_fa_per_h']:g} FA/h", color=C["muted"],
            va="top", fontsize=9)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("false alarms per hour of operation (log scale)")
    ax.set_ylabel("median warning lead time (s)")
    ax.set_title("SIMULATED · Warning lead vs false alarms (validation sweep, ring = operating point)", fontsize=12)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "tradeoff")


def outcome_chart(driver="realistic"):
    o = J("outcomes.json")
    if not o:
        return
    base = best_baseline()
    rows = [(s, o["results"][s][driver]) for s in ORDER if s in o["results"] and driver in o["results"][s]]
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(rows) + 1.6))
    for k, (s, r) in enumerate(rows[::-1]):
        n = max(r["n"], 1)
        segs = [("prevented", r["prevented"], C["teal"]), ("mitigated", r["mitigated"], C["amber"]),
                ("not prevented", r["not_prevented"], C["red"])]
        left = 0
        for name, v, col in segs:
            w = 100 * v / n
            ax.barh(k, w - 0.4 if w > 0.5 else w, left=left, color=col, height=0.62, edgecolor=C["ink"], linewidth=2)
            if w >= 7:
                ax.text(left + w / 2, k, f"{v}", ha="center", va="center", color=C["ink"], fontsize=10, fontweight="bold")
            left += w
        ax.text(-1.5, k, SHORT[s] + ("  (best baseline)" if s == base else ""), ha="right", va="center",
                color=C["paper"] if s in ("C", "Cp", base) else C["muted"], fontsize=10.5,
                fontweight="bold" if s in ("C", "Cp") else None)
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"share of {rows[0][1]['n']} simulated near misses (%)")
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=C["teal"], label="prevented"), mp.Patch(color=C["amber"], label="mitigated (≥ 50 % slower)"),
                       mp.Patch(color=C["red"], label="not prevented")], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, fontsize=10, labelcolor=C["paper"])
    drv = {"ideal": "ideal driver", "realistic": "realistic driver (reaction, compliance, alarm fatigue)",
           "limiter": "realistic driver + speed limiter"}[driver]
    ax.set_title(f"SIMULATED · Outcome of every near miss, {drv}", fontsize=12, pad=34)
    style_ax(ax)
    fig.subplots_adjust(left=0.26)
    fig.tight_layout()
    save(fig, f"outcome_chart_{driver}" if driver != "realistic" else "outcome_chart")


def productivity_chart():
    o = J("outcomes.json")
    if not o:
        return
    base = best_baseline()
    rows = [(s, (o["results"][s].get("realistic") or o["results"][s]["ideal"])["productivity"]) for s in ORDER if s in o["results"]]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.4))
    for k, (s, r) in enumerate(rows[::-1]):
        v = 100 * r["slow_share"]
        ax.barh(k, v, color=color_of(s, base) if s in ("A", "C", "Cp", base) else CTX, height=0.6)
        ax.text(v, k, f"  {v:.1f} %", va="center", color=C["paper"], fontsize=10)
        ax.text(-0.5, k, SHORT[s], ha="right", va="center", color=C["paper"] if s in ("A", "C", "Cp") else C["muted"], fontsize=10.5)
    ax.set_yticks([])
    ax.set_xlabel("share of time in SLOW or STOP on safe runs (N2–N6, closed loop)")
    ax.set_title("SIMULATED · Time the forklift spends slowed when nobody is at risk", fontsize=12)
    style_ax(ax)
    fig.subplots_adjust(left=0.2)
    fig.tight_layout()
    save(fig, "productivity_chart")


def zone_length():
    f = p("outputs/zone_quality_gt.parquet")
    if not f.exists():
        return
    df = pd.read_parquet(f).drop_duplicates(["id", "i"])
    mv = df[df.moving].sample(min(4000, int(df.moving.sum())), random_state=0)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(mv.d_true, mv.len_B, ".", color=C["teal"], ms=3, alpha=0.35, label="B fixed-size zone")
    ax.plot(mv.d_true, mv.len_P, ".", color=C["amber"], ms=3, alpha=0.35, label="P physics zone")
    m = float(max(mv.d_true.max(), mv.len_P.max()))
    ax.plot([0, m], [0, m], color=C["muted"], lw=1, ls="--")
    ax.text(m * 0.98, m * 0.93, "zone = true stopping distance", color=C["muted"], ha="right", fontsize=9)
    q = J("zone_quality_gt.json")
    if q:
        ax.text(0.02, 0.97, f"median |error|  P {q['P']['len_err_median_abs']:.2f} m · B {q['B']['len_err_median_abs']:.2f} m",
                transform=ax.transAxes, va="top", color=C["paper"], fontsize=10)
    ax.set_xlabel("true stopping distance (m)")
    ax.set_ylabel("zone length ahead of the forklift (m)")
    ax.legend(loc="lower right", labelcolor=C["paper"], markerscale=4)
    ax.set_title("SIMULATED · Zone length vs the true stopping distance", fontsize=12)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "zone_length")


def v_result():
    r = J("results.json")
    if not r or "v_result" not in r:
        return
    vr = r["v_result"]
    fams = ["S1", "S5", "S7"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, lab in ((axs[0], "actionable", "warned early enough (%)"), (axs[1], "median_lead", "median lead (s)")):
        for j, (s, col) in enumerate((("P", CTX), ("PV", C["amber"]))):
            vals = [vr[f].get(s, {}).get(key, np.nan) * (100 if key == "actionable" else 1) for f in fams]
            x = np.arange(len(fams)) + (j - 0.5) * 0.38
            ax.bar(x, vals, width=0.36, color=col, label="P physics only" if s == "P" else "P+V knows what it can't see")
            for xx, v in zip(x, vals):
                ax.text(xx, v, f"{v:.0f}" if key == "actionable" else f"{v:.1f}", ha="center", va="bottom", color=C["paper"], fontsize=9)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(["S1 blind corner", "S5 behind a stack", "S7 hidden worker"])
        ax.set_ylabel(lab)
        style_ax(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", alpha=0.25)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, labelcolor=C["paper"], fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2)
    fig.suptitle("SIMULATED · Step-outs from unseen space: physics zone vs + visibility (test scenarios)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "v_result")


def hunter_chart():
    rows = []
    for tag, lab in (("C_random", "random search vs C"), ("C_hunt", "hunter vs C"), ("Cp_hunt", "fresh hunter (new seed) vs C+")):
        h = J(f"hunt_{tag}.json")
        if h:
            rows.append((lab, h["failures_per_1000_budget"], h["budget"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, (lab, v, b) in enumerate(rows):
        col = C["amber"] if "C+" in lab else (C["teal"] if "random" in lab else CTX)
        ax.barh(k, v, color=col, height=0.6)
        ax.text(v, k, f"  {v:.0f} per 1,000", va="center", color=C["paper"], fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=C["paper"])
    ax.invert_yaxis()
    ax.set_xlabel(f"failures (warning later than required) per 1,000 evaluations, budget {rows[0][2]:,} each")
    ax.set_title("SIMULATED · Blind-spot hunter: failures found, before and after retraining", fontsize=12)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "hunter_chart")


def fa_by_cause():
    r = J("results.json")
    if not r or "fa_by_cause" not in r:
        return
    base = best_baseline()
    strategies = [s for s in (base, "C") if s in r["fa_by_cause"]]
    causes = sorted({c for s in strategies for c in r["fa_by_cause"][s]})
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(causes) + 1.8))
    y = np.arange(len(causes))
    for j, s in enumerate(strategies):
        vals = [r["fa_by_cause"][s].get(c, 0) for c in causes]
        ax.barh(y + (j - 0.5) * 0.38, vals, height=0.36, color=C["teal"] if s == base else C["amber"],
                label=SHORT[s] + (" (best baseline)" if s == base else ""))
        for yy, v in zip(y + (j - 0.5) * 0.38, vals):
            ax.text(v, yy, f" {v}", va="center", color=C["paper"], fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(causes, color=C["paper"])
    ax.invert_yaxis()
    ax.set_xlabel("alarm episodes on safe test runs")
    ax.legend(labelcolor=C["paper"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
    ax.set_title("SIMULATED · False alarms by cause", fontsize=12, pad=30)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fa_by_cause")


def main():
    for f in (tradeoff, outcome_chart, productivity_chart, zone_length, v_result, hunter_chart, fa_by_cause):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("skip", f.__name__, e)
    for d in ("ideal", "limiter"):
        try:
            outcome_chart(d)
        except Exception as e:
            print("skip outcome", d, e)


if __name__ == "__main__":
    main()
