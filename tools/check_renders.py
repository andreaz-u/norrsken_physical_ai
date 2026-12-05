"""QA over rendered dataset clips -> outputs/render_qa.json

    python tools/check_renders.py [--preset dataset]

Per clip: min gap between every person and the forklift footprint AS RENDERED (gt.json poses, scenario rect) -
must stay > 0 (no contact is ever shown); projection check (person mask bottom vs projected GT feet, px);
render timings. Aggregates: s/frame, clips per family/light/cam, projection error percentiles.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.kinematics import signed_dist_rect  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dataset")
    a = ap.parse_args()
    rows = []
    for mp in sorted((ROOT / "data" / "renders" / a.preset).glob("*/*/meta.json")):
        d = mp.parent
        m = json.loads(mp.read_text())
        g = json.loads((d / "gt.json").read_text())
        rect = g["forklift_rect"]
        gaps = []
        for fr in g["frames"]:
            f = fr["forklift"]
            for p in fr["people"]:
                if p["x"] is None:
                    continue
                gaps.append(float(signed_dist_rect(p["x"], p["y"], f["x"], f["y"], f["heading"], rect)))
        braked = any(fr["forklift"]["braking"] for fr in g["frames"])
        rows.append({"id": m["scenario_id"], "cam": m["cam"], "family": m["family"], "cls": m["cls"],
                     "light": m["conditions"]["light"], "frames": m["frames"],
                     "min_gap_m": round(min(gaps), 3) if gaps else None, "braked": braked,
                     "render_stop_gap": (m.get("render_stop") or {}).get("gap"),
                     "proj": m["projection_check"], "s_per_frame": m["timing"]["rgb_s_per_frame"],
                     "blender_wall_s": m["timing"]["blender_wall_s"]})
    if not rows:
        print("no clips")
        return
    pe = [r["proj"]["median_err_px"] for r in rows if r["proj"].get("n")]
    gaps = [r["min_gap_m"] for r in rows if r["min_gap_m"] is not None]
    dz = [r for r in rows if r["cls"] == "danger"]
    out = {"n_clips": len(rows), "frames": int(sum(r["frames"] for r in rows)),
           "s_per_frame_median": round(float(np.median([r["s_per_frame"] for r in rows])), 3),
           "blender_wall_s_median": round(float(np.median([r["blender_wall_s"] for r in rows])), 1),
           "projection_median_err_px": {"clips": len(pe), "median": round(float(np.median(pe)), 2) if pe else None,
                                        "p90": round(float(np.percentile(pe, 90)), 2) if pe else None},
           "min_gap_m_all_clips": round(float(min(gaps)), 3) if gaps else None,
           "contact_clips": [r["id"] for r in rows if r["min_gap_m"] is not None and r["min_gap_m"] <= 0.0],
           "danger_clips": len(dz), "danger_braked": sum(r["braked"] for r in dz),
           "per_family": dict(Counter(r["family"] for r in rows)), "per_light": dict(Counter(r["light"] for r in rows)),
           "per_cam": dict(Counter(r["cam"] for r in rows)), "clips": rows}
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "render_qa.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "clips"})


if __name__ == "__main__":
    main()
