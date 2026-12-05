"""Dev helper: list scenarios whose actor is well visible in a camera (for render tests)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
cam, fam = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
n = 0
for f in sorted((ROOT / "data/scenarios").glob("scenario_*.json"))[:800]:
    sc = json.loads(f.read_text())
    if fam and sc["family"] != fam:
        continue
    act = [p for p in sc["people"] if p["role"] == "actor"]
    if not act:
        continue
    v = np.asarray(act[0]["vis"][cam])
    if v.mean() > 0.7:
        print(sc["id"], sc["family"], sc["segment"], sc["conditions"]["light"], sc["conditions"]["clothing"],
              sc["forklift"]["loaded"], round(float(v.mean()), 2), len(sc["t"]), len(sc["people"]))
        n += 1
    if n >= 6:
        break
