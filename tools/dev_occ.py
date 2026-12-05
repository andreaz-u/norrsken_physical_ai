"""Plot possibly-occupied unseen space (verified-empty rule) for a few scenarios."""
import sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from hsutil import load_config, p
from sim.sampler import load_scenario
from zone.visibility_zone import VisibilityField
from viz.plan import setup, draw_static
cfg = load_config()
idx = pd.read_csv(p("data/scenarios/index.csv"))
ids = [int(idx[(idx.segment == "DOCK")].id.iloc[k]) for k in (0, 1)] + [int(idx[(idx.segment == "AISLE")].id.iloc[k]) for k in (0, 1)]
fig, axs = plt.subplots(1, 4, figsize=(26, 7))
for ax, sid in zip(axs, ids):
    sc = load_scenario(sid); sc["id"] = sid
    f = VisibilityField(sc, cfg)
    setup(ax, sc["segment"])
    g = f.grid
    img = np.zeros(f.walk.shape); img[f.unseen] = 1; img[f.occ0] = 2; img[f.sources] = 3
    ax.imshow(img, extent=(g.x0, g.x1, g.y0, g.y1), origin="lower", cmap="magma", vmin=0, vmax=3, alpha=0.8)
    draw_static(ax, sc["layout"], labels=False, alpha=0.6)
    ax.plot(sc["forklift"]["x"], sc["forklift"]["y"], "w-")
    ax.set_title(f"#{sid} {sc['segment']} unseen(1) occupied(2) cams={sc['base_cams']} h={sc['conditions']['cam_h']}", color="w")
fig.savefig(p("outputs/dev_occ.png"), dpi=80)
