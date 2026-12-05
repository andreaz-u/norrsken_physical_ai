"""Point the S4 pair and the projection concept at the Cam-D renders (clearer than cam_X) and force their overlays to rebuild."""
import json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "data/hero/manifest.json").read_text())
alt = {"s4_empty": "data/render_checks/hero/cam_D/90005_altcam", "s4_loaded": "data/render_checks/hero/cam_D/90006_altcam",
       "projection": "data/render_checks/hero/cam_D/90006_projection_camD"}
for s in m["shots"]:
    d = alt.get(s["shot"])
    if d and (ROOT / d / "meta.json").exists():
        s["render_dir"], s["cam"] = d, "cam_D"
        pv = ROOT / "data/hero" / s["shot"] / "preview.mp4"
        if pv.exists():
            pv.unlink()
        print("->", s["shot"], d)
(ROOT / "data/hero/manifest.json").write_text(json.dumps(m, indent=1))
