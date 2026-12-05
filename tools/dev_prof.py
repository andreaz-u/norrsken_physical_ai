import time, cProfile, pstats, pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from eval.runner import run
from predict.train import load_entry
cfg = load_config(); em = load_entry()
idx = pd.read_csv(p("data/scenarios/index.csv"))
sc = load_scenario(int(idx[idx.family == "S5"].id.iloc[3])); sc["id"] = 1
for s in ["A", "B", "P", "PV", "PE", "C"]:
    t0 = time.time(); run(sc, cfg, s, emodel=em); print(s, round(time.time() - t0, 3))
fc = {}
t0 = time.time(); run(sc, cfg, "PV", field_cache=fc); print("PV first", round(time.time() - t0, 3))
t0 = time.time(); run(sc, cfg, "PV", field_cache=fc); print("PV cached", round(time.time() - t0, 3))
cProfile.run('run(sc, cfg, "C", emodel=em, field_cache=fc)', "/tmp/prof")
pstats.Stats("/tmp/prof").sort_stats("cumtime").print_stats(18)
