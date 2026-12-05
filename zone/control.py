"""STOP / SLOW / FULL decisions for a manned forklift, with the switchable false-alarm controls.

Strategies: A fence, B fixed moving zone, P physics zone, PV = P + visibility, PE = P + entry predictor,
C = P + V + E (Headstart), Cp = C with the retrained predictor (C+).

False-alarm controls (cfg["control"], each switchable for the ablation):
 1 two_tier   most risk triggers SLOW; STOP only for a person inside the zone (off: every alarm is a STOP)
 2 ttc_gate   "entering" alarms only if the person could reach the zone before the forklift could stop (+buffer)
 3 path_aware only the travel path counts (off: a bubble of the same length all around)
 4 shrink     stopped forklift: zone = footprint + margin
 5 debounce   >= 3 frames to start an alarm, 2 s clear to end; E uses enter/exit thresholds (hysteresis)
 6 track conf ignore tracks younger than 3 frames or below the confidence threshold, except near occluder edges
 7 fusion     one person seen by two cameras is one track (applied when tracks are built)
 8 verified empty (applied in the visibility field)
 9 operating point: same FA budget rule for every strategy (applied in eval/sweep.py)
"""
from __future__ import annotations

import numpy as np

from predict.features import track_features
from zone.fence import Fence
from zone.fixed import FixedZone
from zone.physics import PhysicsZone
from zone.visibility_zone import VisibilityZone

SEV = {"FULL": 0, "SLOW": 1, "STOP": 2}
STRATEGIES = ["A", "B", "P", "PV", "PE", "C", "Cp"]
LABEL = {"A": "A · fixed fence", "B": "B · fixed-size moving zone", "P": "P · physics zone",
         "PV": "P+V · + visibility", "PE": "P+E · + entry predictor", "C": "C · Headstart (P+V+E)",
         "Cp": "C+ · Headstart retrained"}


class Debouncer:
    def __init__(self, hz: float, min_frames: int, clear_s: float):
        self.min_frames = max(int(min_frames), 1)
        self.clear = int(round(clear_s * hz))
        self.run = 0
        self.quiet = 0
        self.active = False
        self.mode = "FULL"
        self.cap = np.inf
        self.pending = []

    def step(self, raw_mode: str, raw_cap: float) -> tuple[str, float, bool]:
        """Returns (output mode, cap, onset_now)."""
        onset = False
        if raw_mode != "FULL":
            self.run += 1
            self.quiet = 0
            self.pending.append((raw_mode, raw_cap))
            self.pending = self.pending[-self.min_frames:]
            if not self.active and self.run >= self.min_frames:
                self.active, onset = True, True
                self.mode = max((m for m, _ in self.pending), key=lambda m: SEV[m])
                self.cap = min(c for _, c in self.pending)
            elif self.active:
                self.mode, self.cap = raw_mode, raw_cap
        else:
            self.run = 0
            self.pending = []
            if self.active:
                self.quiet += 1
                if self.quiet > self.clear:
                    self.active, self.mode, self.cap = False, "FULL", np.inf
        return (self.mode if self.active else "FULL"), (self.cap if self.active else np.inf), onset


class Controller:
    def __init__(self, cfg: dict, strategy: str, sc: dict, param: float | None = None, field=None, emodel=None,
                 ctrl: dict | None = None, margin: float | None = None, edges_fn=None):
        self.cfg = cfg
        self.s = strategy
        self.ctrl = dict(cfg["control"], **(ctrl or {}))
        self.hz = sc["hz"]
        Z = cfg["zone"]
        self.slow = Z["slow_mps"]
        self.field = field
        self.emodel = emodel
        self.edges_fn = edges_fn
        if strategy == "A":
            self.fence = Fence(cfg, sc["segment"], stop_radius=param)
        elif strategy == "B":
            self.fixed = FixedZone(cfg, length=param)
        if strategy not in ("A", "B"):
            m = margin if margin is not None else (param if strategy in ("P", "PV") and param is not None else None)
            self.P = PhysicsZone(cfg, margin=m, path_aware=self.ctrl["path_aware"], shrink=self.ctrl["shrink_at_stop"])
            if strategy in ("PV", "C", "Cp"):
                self.V = VisibilityZone(cfg, self.P)
        self.thr = param if strategy in ("PE", "C", "Cp") and param is not None else cfg["predict"]["default_threshold"]
        self.entering = set()
        self.prev_d = {}
        k = self.hz / 10.0     # frame counts in the config are defined at 10 Hz
        self.min_age = max(1, int(round(self.ctrl["track_min_age_frames"] * k)))
        self.deb = Debouncer(self.hz, max(1, int(round(self.ctrl["debounce_frames"] * k))) if self.ctrl.get("debounce", True) else 1,
                             self.ctrl["clear_s"] if self.ctrl.get("debounce", True) else 0.0)

    def _trusted(self, trks):
        if not trks:
            return trks
        c = self.ctrl
        ed = self.edges_fn(np.array([t["x"] for t in trks]), np.array([t["y"] for t in trks])) if self.edges_fn else None
        out = []
        for j, t in enumerate(trks):
            if not c.get("track_filter", True):
                out.append(t)
                continue
            young = t["age"] < self.min_age or t["conf"] < c["track_min_conf"]
            near = ed is not None and ed[j] <= c["occluder_edge_m"]
            if not young or near:
                out.append(t)
        return out

    def step(self, i: int, st: dict, trks: list[dict], t: float, lost_events=None) -> dict:
        trks = self._trusted(trks)
        info = dict(zone=None, v_cap=None, causes=[], probs={})
        raw, cap = "FULL", np.inf
        px = np.array([q["x"] for q in trks])
        py = np.array([q["y"] for q in trks])
        if self.s == "A":
            m, code = self.fence.decide(st, px, py)
            raw = m
            cap = self.slow if m == "SLOW" else (0.0 if m == "STOP" else np.inf)
            info["causes"] = [("fence_stop" if c == 2 else "fence_slow", q["tid"]) for c, q in zip(code, trks) if c]
        elif self.s == "B":
            z = self.fixed.build(st)
            info["zone"] = z
            d = self.fixed.dist(z, px, py) if len(trks) else np.zeros(0)
            inside = d <= 0.25
            if inside.any():
                raw, cap = "STOP", 0.0
                info["causes"] = [("inside", q["tid"]) for q, f in zip(trks, inside) if f]
        else:
            z = self.P.build(st)
            info["zone"] = z
            d = self.P.dist(z, px, py) if len(trks) else np.zeros(0)
            inside = d <= 0.25
            if inside.any() and z["kind"] != "stopped":
                raw, cap = "STOP", 0.0
                info["causes"] += [("inside", q["tid"]) for q, f in zip(trks, inside) if f]
            elif inside.any() and z["kind"] == "stopped":
                # a person touching a stopped forklift: keep it stopped (no start), not an alarm by itself
                pass
            if hasattr(self, "V") and self.field is not None:
                if lost_events is not None:
                    self.field.update(t, lost_events)
                ve = self.V.evaluate(st, self.field)
                info["v_cap"] = ve["v_cap"]
                info["v_eval"] = ve
                if ve["slow"] and raw != "STOP":
                    raw = "SLOW"
                    cap = min(cap, ve["v_cap"])
                    info["causes"].append(("unseen", -1))
            if self.s in ("PE", "C", "Cp") and self.emodel is not None and len(trks) and z["kind"] != "stopped":
                ed = self.edges_fn(px, py) if self.edges_fn else np.full(len(trks), 5.0)
                X = track_features(z, st, trks, self.prev_d, ed, self.hz)
                p = self.emodel.predict(X)
                t_stop = self.P.t_stop(st["v"], bool(st["loaded"]))
                for j, q in enumerate(trks):
                    info["probs"][q["tid"]] = float(p[j])
                    thr = self.thr - (self.ctrl["hysteresis"] if q["tid"] in self.entering else 0.0)
                    hit = p[j] >= thr and not inside[j]
                    if hit and self.ctrl["ttc_gate"]:
                        closing = X[j, 2]
                        t_reach = d[j] / closing if closing > 0.05 else np.inf
                        hit = t_reach <= t_stop + self.ctrl["ttc_buffer_s"]
                    if hit:
                        self.entering.add(q["tid"])
                        if raw != "STOP":
                            raw = "SLOW"
                            cap = min(cap, self.slow)
                        info["causes"].append(("entering", q["tid"]))
                    else:
                        self.entering.discard(q["tid"])
        if not self.ctrl["two_tier"] and raw == "SLOW":
            raw, cap = "STOP", 0.0
        mode, ocap, onset = self.deb.step(raw, cap)
        info.update(raw=raw, mode=mode, cap=ocap, onset=onset)
        return info
