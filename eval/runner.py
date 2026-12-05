"""Run one scenario through one strategy.

open loop  : the forklift follows its scripted (nominal) trajectory; we record when the system would alarm.
closed loop: the system's STOP / SLOW commands act on the forklift through a driver model (reaction time,
             compliance, alarm fatigue, optional speed limiter); the person keeps their path (conservative).

Noise realisation is seeded by (seed, scenario id) only, so every strategy sees the same perception noise.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from eval import tracks as T
from sim import world
from sim.kinematics import Path, footprint_local, signed_dist_rect
from zone.control import SEV, Controller
from zone.visibility_zone import VisibilityField

NEEDS_V = {"PV", "C", "Cp"}


def gt_person_tracks(sc, cfg, cams=None):
    frac = cfg["person"]["visible_frac"]
    cams = cams or sc["base_cams"]
    out = []
    for pp in sc["people"]:
        vf = np.max([np.asarray(pp["vis"][c]) for c in cams], 0)
        f = np.flatnonzero(vf >= frac)
        if len(f) == 0:
            continue
        # split at gaps (a person who disappears behind a stack becomes a new track when they reappear)
        cuts = np.flatnonzero(np.diff(f) > 1) + 1
        for seg in np.split(f, cuts):
            out.append(dict(tid=len(out), gt=pp["id"], f=seg, x=np.asarray(pp["x"])[seg], y=np.asarray(pp["y"])[seg],
                            conf=np.ones(len(seg))))
    lost = []
    for tr in out:
        if tr["f"][-1] < len(sc["t"]) - 1:
            lost.append((float(tr["x"][-1]), float(tr["y"][-1]), float(tr["f"][-1] / sc["hz"]), len(tr["f"]), 1.0))
    return out, lost


def prior_lost_events(sc, cfg, cams=None) -> list:
    frac = cfg["person"]["visible_frac"]
    cams = cams or sc["base_cams"]
    rng = np.random.default_rng([sc["id"], 4242])
    out = []
    for pp in sc["people"]:
        v0 = max(float(np.asarray(pp["vis"][c])[0]) for c in cams if c in pp["vis"])
        dt = float(rng.uniform(2.0, 60.0))
        if v0 < frac:
            out.append((float(pp["x"][0]), float(pp["y"][0]), -dt, 99, 1.0))
    return out


class _ExactFL:
    def __init__(self, loaded):
        self.loaded = loaded

    def estimate(self, hx, hy, hh, i, hv=None, hyr=None, hdir=None):
        return None


def episodes_from(modes: list[str], onsets: list[bool], causes: list[list], hz: float) -> list[dict]:
    eps, cur = [], None
    for i, (m, o) in enumerate(zip(modes, onsets)):
        if o:
            cur = dict(i0=i, i1=i, sev=SEV[m], causes=set())
            eps.append(cur)
        if cur is not None:
            if m == "FULL":
                cur = None
                continue
            cur["i1"] = i
            cur["sev"] = max(cur["sev"], SEV[m])
            for c in causes[i]:
                cur["causes"].add(c)
    for e in eps:
        e["t0"], e["t1"] = e["i0"] / hz, e["i1"] / hz
    return eps


def run(sc: dict, cfg: dict, strategy: str, param=None, seed: int = 0, closed: bool = False, driver: dict | None = None,
        ctrl: dict | None = None, cams: list[str] | None = None, emodel=None, noisy: bool = True,
        field_cache: dict | None = None, margin=None, record: bool = False, ext: dict | None = None) -> dict:
    hz = sc["hz"]
    n = len(sc["t"])
    fl = sc["forklift"]
    ctl_cfg = dict(cfg["control"], **(ctrl or {}))
    cams = cams or sc["base_cams"]
    rng = np.random.default_rng([seed, sc["id"], 77])
    obs_fl = None
    if ext is not None:
        # perception on a rendered clip: person tracks and forklift points measured in video
        trks, lost = ext["tracks"], ext["lost"]
        fnoise = None
        R0 = world.ROUTES[sc["route"]]
        lane_h = float(Path(R0["wps"], sc["params"]["radius"]).at(np.array([0.0]))[2][0]) + (0.0 if R0["dir"] > 0 else math.pi)
        obs_fl = T.ObservedForklift(ext["fl_obs"], ext["load_obs"], sc["hz"], lane_h, R0["dir"], ext.get("bias", (0.0, 0.0)))
    elif noisy:
        trks, lost = T.person_tracks(sc, cfg, rng, cams, fusion=ctl_cfg["fusion"])
        fnoise = T.ForkliftNoise(n, cfg, np.random.default_rng([seed, sc["id"], 78]), sc["conditions"]["light"], fl["loaded"], hz=sc["hz"])
    else:
        trks, lost = gt_person_tracks(sc, cfg, cams)
        fnoise = None
    # system history before the window: a person who is unseen when the window starts must have walked out of
    # view earlier (through seen floor, or through unseen space connected to an entrance, which the sources cover),
    # so the tracker lost them there 2-60 s ago (verified-empty rule must not treat their pocket as watched empty)
    lost = list(lost) + prior_lost_events(sc, cfg, cams)
    # re-identification by proximity: a lost track is cancelled when a new track appears where the person could
    # have walked to since (1 m + walking speed x elapsed time)
    starts = [(tr["f"][0] / hz, float(tr["x"][0]), float(tr["y"][0])) for tr in trks if len(tr["f"])]
    vw = cfg["zone"]["v_walk_max_mps"]
    lost = [tuple(e[:5]) + (min([t0 for t0, x0, y0 in starts
                                 if t0 > e[2] and math.hypot(x0 - e[0], y0 - e[1]) <= min(1.0 + vw * (t0 - e[2]), 8.0)],
                                default=np.inf),) for e in lost]
    field = None
    if strategy in NEEDS_V:
        key = (sc["id"], tuple(cams), bool(ctl_cfg["verified_empty"]))
        if field_cache is not None and key in field_cache:
            field = field_cache[key]
            field.update(-1e9, [])
        else:
            field = VisibilityField(sc, cfg, cams, verified_empty=ctl_cfg["verified_empty"])
            if field_cache is not None:
                field_cache[key] = field
    edges = world.occluder_edges(sc["layout"])

    def edges_fn(x, y):
        return np.min(np.hypot(np.asarray(x)[:, None] - edges[None, :, 0], np.asarray(y)[:, None] - edges[None, :, 1]), 1)

    ctl = Controller(cfg, strategy, sc, param=param, field=field, emodel=emodel, ctrl=ctrl, margin=margin,
                     edges_fn=edges_fn)

    # ---- forklift true state (open loop) or simulated (closed loop)
    R = world.ROUTES[sc["route"]]
    path = Path(R["wps"], sc["params"]["radius"]) if closed else None
    direction = fl["dir"]
    s_nom, v_nom = np.asarray(fl["s"]), np.asarray(fl["v"])
    stationary = v_nom.max() < 0.05
    a_true = np.asarray(fl["a_brake"])
    hx, hy, hh = list(fl["x"][:1]), list(fl["y"][:1]), list(fl["heading"][:1])
    s_cf, v_cf = float(s_nom[0]), float(v_nom[0])
    traj = dict(x=[], y=[], h=[], v=[], s=[])
    D = driver or {}
    latency = sc["params"]["latency"]
    a_acc = sc["params"]["a_acc"]
    pending = []       # (t_activate, mode, cap)
    active = ("FULL", np.inf)
    comply_draw = None
    modes, onsets, causes, caps, rec = [], [], [], [], []
    for i in range(n):
        t = i / hz
        if closed and i > 0:
            # apply commands whose delay has passed
            while pending and pending[0][0] <= t + 1e-9:
                _, m, c = pending.pop(0)
                active = (m, c)
            v_des = 0.0 if stationary else float(np.interp(s_cf + 0.3, s_nom, v_nom))
            m, c = active
            if m == "STOP":
                tgt, a_dn = 0.0, float(a_true[min(i, n - 1)])
            elif m == "SLOW":
                tgt, a_dn = min(v_des, c), cfg["driver"]["a_slow_mps2"]
            else:
                tgt, a_dn = v_des, 1.5
            dt = 1.0 / hz
            if v_cf > tgt:
                v_new = max(tgt, v_cf - a_dn * dt)
            else:
                v_new = min(tgt, v_cf + a_acc * dt)
            s_cf += 0.5 * (v_cf + v_new) * dt
            v_cf = v_new
            x, y, psi, _ = path.at(s_cf)
            h = float(psi if direction > 0 else psi + math.pi)
            hx.append(float(x)); hy.append(float(y)); hh.append(h)
        elif not closed and i > 0:
            hx.append(fl["x"][i]); hy.append(fl["y"][i]); hh.append(fl["heading"][i])
        v_true = v_cf if closed else float(v_nom[i])
        if closed:
            traj["x"].append(hx[-1]); traj["y"].append(hy[-1]); traj["h"].append(hh[-1]); traj["v"].append(v_true); traj["s"].append(s_cf)
        # ---- state estimate
        if obs_fl is not None:
            st = obs_fl.estimate(i)
            if not np.isfinite(st["x"]):
                st = dict(st, x=1e6, y=1e6, v=0.0)    # forklift not detected yet: no zone, so no alarm (no GT leak)
        elif fnoise is not None:
            st = fnoise.estimate(hx, hy, hh, i)
        else:
            yr = 0.0
            if i >= 2:
                yr = (np.unwrap(hh[-3:])[-1] - np.unwrap(hh[-3:])[0]) * hz / 2
            st = dict(x=hx[-1], y=hy[-1], heading=hh[-1], v=v_true, dir=direction, yaw_rate=yr if v_true > 0.12 else 0.0,
                      loaded=fl["loaded"])
        ta = T.tracks_at(trks, i, hz)
        # only a confirmed person (tracked >= 1 s, mean confidence >= 0.5) vanishing counts as "someone walked in"
        lost_now = [e[:3] for e in lost if e[2] <= t < e[5] and (not ctl_cfg.get("track_filter", True) or
                    (e[3] >= max(ctl_cfg["track_min_age_frames"], hz) and e[4] >= 0.5))]
        info = ctl.step(i, st, ta, t, lost_now)
        modes.append(info["mode"]); onsets.append(info["onset"]); caps.append(info["cap"])
        cz = []
        gt_of = {q["tid"]: q["gt"] for q in ta}
        for kind, tid in info["causes"]:
            cz.append((kind, gt_of.get(tid, -2) if tid >= 0 else -2))
        causes.append(cz)
        if record:
            rec.append(dict(st=st, zone=info["zone"], v_cap=info.get("v_cap"), v_eval=info.get("v_eval"),
                            probs=info["probs"], raw=info["raw"], tracks=ta, causes=list(info["causes"]),
                            mode=info["mode"], cap=info["cap"]))
        # ---- driver reacts to changes of the output command
        if closed:
            prev = modes[-2] if i > 0 else "FULL"
            prev_cap = caps[-2] if i > 0 else np.inf
            m, c = info["mode"], info["cap"]
            if m != prev or (m == "SLOW" and c < prev_cap - 1e-6):
                if m == "FULL":
                    pending.append((t + latency, "FULL", np.inf))
                    comply_draw = None
                else:
                    kind = D.get("kind", "ideal")
                    if kind == "ideal":
                        rt = D.get("rt", cfg["driver"]["ideal_reaction_s"])
                    else:
                        rts = D.get("rt_samples")
                        rt = float(rng.choice(rts)) if rts is not None else float(rng.uniform(*cfg["forklift"]["driver_reaction_s"]))
                        if D.get("rt") is not None:
                            rt = D["rt"]
                    if m == "SLOW":
                        if D.get("limiter"):
                            pending.append((t + latency, "SLOW", c))
                        else:
                            if comply_draw is None:
                                pc = D.get("p_comply", 1.0) if kind != "ideal" else 1.0
                                comply_draw = rng.random() < pc
                            if comply_draw:
                                pending.append((t + latency + rt, "SLOW", c))
                    else:
                        pending.append((t + latency + rt, "STOP", 0.0))
                pending.sort(key=lambda e: e[0])
    eps = episodes_from(modes, onsets, causes, hz)
    out = dict(id=sc["id"], strategy=strategy, param=param, modes=modes, caps=caps, episodes=eps, record=rec)
    lab = sc["labels"]
    if lab["t_event"] is not None:
        ie = int(round(lab["t_event"] * hz))
        lead = None
        for e in eps:
            if e["i0"] <= ie and (e["i1"] >= ie - 1 or e["i1"] == n - 1):
                lead = (ie - e["i0"]) / hz
        out["lead"] = lead
        out["required_lead"] = lab["required_lead"]
    if closed:
        rect = tuple(fl["rect"])
        X, Y, H, V = map(np.asarray, (traj["x"], traj["y"], traj["h"], traj["v"]))
        res = []
        for pp in sc["people"]:
            d = signed_dist_rect(np.asarray(pp["x"]), np.asarray(pp["y"]), X, Y, H, rect)
            conf = (d <= cfg["sim"]["conflict_m"]) & (V > cfg["sim"]["moving_min_mps"])
            res.append(dict(id=pp["id"], role=pp["role"], conflict=bool(conf.any()),
                            v_at=float(V[np.argmax(conf)]) if conf.any() else None, d_min=float(d.min())))
        out["closed"] = dict(people=res, s_end=float(traj["s"][-1]), s_nom_end=float(s_nom[-1]),
                             traj=traj if record else None)
        act = next((r for r in res if r["role"] == "actor"), None)
        if sc["cls"] == "danger" and act is not None:
            if not act["conflict"]:
                out["outcome"] = "prevented"
            else:
                v_ev = lab["v_event"] or 0.0
                out["outcome"] = "mitigated" if act["v_at"] <= 0.5 * v_ev else "not_prevented"
    out["slow_share"] = float(np.mean([m != "FULL" for m in modes]))
    out["stop_eps"] = sum(1 for e in eps if e["sev"] == 2)
    return out


def strategy_seed(strategy: str) -> int:
    return zlib.crc32(strategy.encode()) & 0xFFFF
