import copy, pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
cfg0 = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
ids = idx[idx.cls == "safe"].id.values[:60]
for name, ov in [("base", {}), ("fl_pos0", {"fl_pos_sigma_m": 0.02}), ("fl_head0", {"fl_heading_sigma_deg": 0.5}),
                 ("fl_both0", {"fl_pos_sigma_m": 0.02, "fl_heading_sigma_deg": 0.5}), ("people0", {"pos_sigma_m": 0.01, "dropout": 0.0, "id_switch_per_s": 0, "ghost_per_min": 0})]:
    cfg = copy.deepcopy(cfg0); cfg["noise"].update(ov)
    tot = 0
    for sid in ids:
        sc = load_scenario(int(sid)); sc["id"] = int(sid)
        r = run(sc, cfg, "PV", noisy=True)
        tot += sum(1 for e in r["episodes"] if any(c[0] == "unseen" for c in e["causes"]))
    print(name, "unseen episodes", tot, "/", len(ids))
