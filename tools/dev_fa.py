import pandas as pd
from hsutil import load_config, p
from eval.sweep import run_many
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
ids = idx[(idx.split == "val") & (idx.cls == "safe")].groupby("family").head(40).id.tolist()
df = run_many(ids, cfg, [("P", 0.5), ("B", 3.5), ("A", 3.0)], noisy=True)
g = df.groupby(["strategy", "family"]).agg(n=("id", "size"), fa_per_100=("n_eps", lambda s: 100 * s.sum() / len(s)), glitch=("ep_glitch", "sum")).round(1)
print(g.unstack(0).to_string())
gt = run_many(ids, cfg, [("P", 0.5)], noisy=False)
print("P on GT tracks, FA/100 by family:", gt.groupby("family").n_eps.apply(lambda s: round(100 * s.sum() / len(s), 1)).to_dict())
