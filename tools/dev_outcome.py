"""Per-family closed-loop outcomes (ideal driver) on a sample, to sanity-check the zone sizing."""
import sys, json, copy
import pandas as pd
from hsutil import load_config, p
from eval.sweep import run_many
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
ids = []
for fam in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
    ids += idx[(idx.split == "val") & (idx.family == fam)].id.head(int(sys.argv[1]) if len(sys.argv) > 1 else 25).tolist()
variants = {"current": {}, "t1.8_a1.5_lf0.6": {"t_react_s": 1.8, "a_brake_mps2": 1.5, "load_factor": 0.6},
            "t1.8_a1.5_lf0.6_m1": {"t_react_s": 1.8, "a_brake_mps2": 1.5, "load_factor": 0.6, "margin_default_m": 1.0}}
for name, ov in variants.items():
    c = copy.deepcopy(cfg); c["zone"].update(ov)
    m = c["zone"]["margin_default_m"]
    df = run_many(ids, c, [("P", m)], noisy=True, closed=True, driver=dict(kind="ideal", rt=1.0))
    saf = idx[(idx.split == "val") & (idx.cls == "safe")].id.head(150).tolist()
    ds = run_many(saf, c, [("P", m)], noisy=True)
    print(name, "FA per 100 safe:", round(100 * ds.n_eps.sum() / len(ds), 1), "stops/100:", round(100 * ds.n_stop_eps.sum() / len(ds), 1))
    t = df.pivot_table(index="family", columns="strategy", values="outcome", aggfunc=lambda s: (s == "prevented").mean()).round(2)
    print(name, "\n", t.T.to_string())
