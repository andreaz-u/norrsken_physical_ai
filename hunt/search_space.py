"""Hunter search space = the sampler's own parameter ranges (hunted scenarios never leave them)."""
from __future__ import annotations

import numpy as np

from sim.sampler import DANGER, SEARCH_SPACE, sample_params

HUNT_FAMILIES = DANGER


def random_params(rng, cfg, family=None):
    fam = family or str(rng.choice(HUNT_FAMILIES))
    return sample_params(rng, cfg, fam)


def mutate(prm: dict, rng, cfg, sigma: float = 0.12, p_family: float = 0.05) -> dict:
    """Gaussian mutation of the numeric parameters inside their ranges; occasionally flip categorical ones by
    re-sampling them from the sampler (family / route / light / load / clothing)."""
    if rng.random() < p_family:
        return random_params(rng, cfg)
    q = dict(prm)
    keys = list(SEARCH_SPACE)
    for k in rng.choice(keys, size=int(rng.integers(1, 5)), replace=False):
        lo, hi = SEARCH_SPACE[k]
        q[k] = float(np.clip(q[k] + rng.normal(0, sigma * (hi - lo)), lo, hi))
    if rng.random() < 0.1:
        fresh = sample_params(rng, cfg, q["family"])
        for k in ("route", "light", "loaded", "clothing", "layout_seed", "side"):
            if rng.random() < 0.3:
                q[k] = fresh[k]
    from sim import world
    if world.ROUTES[q["route"]]["dir"] < 0:                       # reversing: the sampler's reverse-speed range
        lo, hi = cfg["forklift"]["v_rev_mps"]
        q["v_cruise"] = float(np.clip(q["v_cruise"], lo, hi))
    if q["family"] == "S2":
        q["pace"] = "slow" if q["v_cruise"] < 2.0 else "fast"
    q["v_turn"] = min(q["v_turn"], q["v_cruise"])
    q["layout_seed"] = int(q["layout_seed"])
    return q
