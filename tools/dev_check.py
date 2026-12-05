"""Developer smoke test of the runner on one scenario per family."""
import sys, time, traceback
import pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run

cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
fams = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S1", "S2", "S3", "S5", "S7", "N1", "N2", "N6"]
strats = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B", "P", "PV"]
for fam in fams:
    sid = int(idx[idx.family == fam].id.iloc[0]); sc = load_scenario(sid); sc["id"] = sid
    row = [fam, sid, sc["route"]]
    for s in strats:
        for noisy in (False, True):
            t0 = time.time()
            try:
                r = run(sc, cfg, s, noisy=noisy)
                tag = "n" if noisy else "g"
                row.append(f"{s}{tag}: lead={r.get('lead')} eps={len(r['episodes'])} sl={r['slow_share']:.2f} {time.time()-t0:.2f}s")
            except Exception:
                traceback.print_exc(); row.append(f"{s} ERR")
    print(" | ".join(map(str, row)))
for fam in ["S2", "S5"]:
    sid = int(idx[idx.family == fam].id.iloc[0]); sc = load_scenario(sid); sc["id"] = sid
    for s in strats:
        r = run(sc, cfg, s, closed=True, noisy=True)
        print("closed", fam, s, r.get("outcome"), [(q["role"], q["conflict"], q["v_at"], round(q["d_min"], 2)) for q in r["closed"]["people"]],
              round(r["closed"]["s_end"], 1), round(r["closed"]["s_nom_end"], 1), "v_event", sc["labels"]["v_event"])

if "--fa" in sys.argv:
    import numpy as np
    from eval.runner import run as _run
    ids = idx[(idx.cls == "safe")].id.values[:40]
    for s in ["P", "PV"]:
        for noisy in (False, True):
            tot = 0; causes = {}
            for sid in ids:
                sc = load_scenario(int(sid)); sc["id"] = int(sid)
                r = _run(sc, cfg, s, noisy=noisy)
                for e in r["episodes"]:
                    tot += 1
                    for c in e["causes"]:
                        causes[c[0] + ("_ghost" if c[1] == -1 else "")] = causes.get(c[0] + ("_ghost" if c[1] == -1 else ""), 0) + 1
            print("FA", s, "noisy" if noisy else "gt", tot, causes)
