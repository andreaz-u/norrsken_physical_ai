"""Pick what to render.

    python tools/select_render_set.py clips  [--n 240] [--n-trailer 20]   -> data/render_set.json
    python tools/select_render_set.py stills [--n 2500] [--per-scenario 5] -> data/stills_set.json

clips: TEST split, balanced over families (S1-S7, N1-N6), then segments and lights (round-robin over
(segment, light) cells inside each family). Camera = the base camera where the actor is best seen around
t_event (cam_A / cam_X for AISLE, cam_D for DOCK; tools.render_queue.best_cam). Plus cam_T for ~20 S6 clips.

stills: TRAIN split only (disjoint from the test clips by construction). Scenario-level split for the detector:
~20 % of the stills scenarios are VALIDATION and are shot only from held-out cameras (cam_X, cam_DF); training
scenarios only from cam_A, cam_D, cam_2, cam_T. Lights random per shot (incl. dim), clothing random per scenario.
Frames are picked where the forklift or a person is in view of that camera (simulator visibility / projection).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim import kinematics as Kin  # noqa: E402
from tools.render_queue import best_cam, scen_path  # noqa: E402

LIGHTS = ["bright", "dim", "backlight"]
VAL_CAMS = ["cam_X", "cam_DF"]
TRAIN_CAMS = ["cam_A", "cam_D", "cam_2", "cam_T"]
CAM_WEIGHT = {"cam_A": 3.0, "cam_X": 3.0, "cam_D": 3.0, "cam_DF": 1.5, "cam_2": 1.0, "cam_T": 1.0}


MAX_ID = 12000          # the base pool; ids >= 12000 are later appended extras (not rendered)


def index():
    with open(ROOT / "data" / "scenarios" / "index.csv") as f:
        return [r for r in csv.DictReader(f) if int(r["id"]) < MAX_ID]


def pick_clips(n: int, n_trailer: int, seed: int, max_frames: int):
    rows = [r for r in index() if r["split"] == "test" and int(r["n_frames"]) <= max_frames]
    rng = np.random.default_rng(seed)
    fams = sorted({r["family"] for r in rows})
    per = n // len(fams)
    extra = n - per * len(fams)
    chosen = []
    for fi, fam in enumerate(fams):
        sub = [r for r in rows if r["family"] == fam]
        cells = sorted({(r["segment"], r["light"]) for r in sub})
        order = rng.permutation(len(cells))
        k = 0
        want = per + (1 if fi < extra else 0)
        got = []
        used = set()
        while len(got) < want and k < 50 * len(cells):
            seg, li = cells[order[k % len(cells)]]
            cand = [r for r in sub if r["segment"] == seg and r["light"] == li and r["id"] not in used]
            if cand:
                r = cand[int(rng.integers(0, len(cand)))]
                used.add(r["id"])
                got.append(r)
            k += 1
        chosen += got
    clips = []
    for r in chosen:
        sc = json.loads(scen_path(int(r["id"])).read_text())
        clips.append({"id": int(r["id"]), "cam": best_cam(sc), "family": r["family"], "segment": r["segment"],
                      "light": r["light"], "clothing": r["clothing"], "loaded": int(r["loaded"]),
                      "n_frames": int(r["n_frames"])})
    s6 = [c for c in clips if c["family"] == "S6"]
    more = [r for r in rows if r["family"] == "S6" and int(r["id"]) not in {c["id"] for c in clips}]
    trailer = [{"id": c["id"], "cam": "cam_T", "family": "S6", "segment": c["segment"], "light": c["light"],
                "clothing": c["clothing"], "loaded": c["loaded"], "n_frames": c["n_frames"]} for c in s6][:n_trailer]
    for r in more:
        if len(trailer) >= n_trailer:
            break
        trailer.append({"id": int(r["id"]), "cam": "cam_T", "family": "S6", "segment": r["segment"],
                        "light": r["light"], "clothing": r["clothing"], "loaded": int(r["loaded"]),
                        "n_frames": int(r["n_frames"])})
    allc = clips + trailer
    out = {"clips": allc, "n": len(allc), "n_base_cam": len(clips), "n_cam_T": len(trailer),
           "frames": int(sum(c["n_frames"] for c in allc)),
           "per_family": dict(Counter(c["family"] for c in clips)),
           "per_segment": dict(Counter(c["segment"] for c in clips)),
           "per_light": dict(Counter(c["light"] for c in clips)),
           "per_cam": dict(Counter(c["cam"] for c in allc)), "split": "test", "seed": seed}
    (ROOT / "data" / "render_set.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "clips"})


def _in_view(cam, P):
    K, R, C = Kin.cam_mats(cam)
    u, v, z = Kin.project(K, R, C, np.asarray(P, float))
    return (z > 0.5) & (u > 20) & (u < cam["width_px"] - 20) & (v > 20) & (v < cam["height_px"] - 10)


def pick_stills(n: int, per: int, seed: int, val_frac: float):
    test_ids = set()
    rs = ROOT / "data" / "render_set.json"
    if rs.exists():
        test_ids = {c["id"] for c in json.loads(rs.read_text())["clips"]}
    rows = [r for r in index() if r["split"] == "train" and int(r["id"]) not in test_ids]
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(rows)
    n_scen = int(np.ceil(n / per))
    entries = []
    n_shots = 0
    for r in rows:
        if len(entries) >= n_scen:
            break
        sc = json.loads(scen_path(int(r["id"])).read_text())
        is_val = rng.random() < val_frac
        cams = VAL_CAMS if is_val else TRAIN_CAMS
        fl = sc["forklift"]
        T = len(sc["t"])
        cands = []
        for c in cams:
            cam = sc["cameras"][c]
            fk = _in_view(cam, np.stack([fl["x"], fl["y"], np.full(T, 1.0)], 1))
            pv = np.zeros(T, bool)
            for p in sc["people"]:
                pv |= np.asarray(p["vis"].get(c, np.zeros(T)), float) >= 0.5
            score = fk.astype(int) + pv.astype(int)
            for i in np.flatnonzero(score > 0):
                cands.append((c, int(i), int(score[i])))
        if not cands:
            continue
        by_cam: dict = {}
        for c, i, sc_ in cands:
            by_cam.setdefault(c, []).append((i, sc_))
        cam_list = sorted(by_cam)
        shots = []
        used_f = set()
        cw = np.array([CAM_WEIGHT[c] for c in cam_list], float)
        for k in range(per):            # camera first (base cameras preferred), then frame
            c = cam_list[int(rng.choice(len(cam_list), p=cw / cw.sum()))]
            opts = [(i, s_) for i, s_ in by_cam[c] if (c, i) not in used_f]
            if not opts:
                continue
            w = np.array([s_ for _, s_ in opts], float) ** 2
            i = opts[int(rng.choice(len(opts), p=w / w.sum()))][0]
            used_f.add((c, i))
            shots.append({"cam": c, "frame": int(i), "light": str(rng.choice(LIGHTS, p=[0.4, 0.35, 0.25]))})
        entries.append({"id": int(r["id"]), "split_det": "val" if is_val else "train", "shots": shots,
                        "clothing": str(rng.choice(["hivis", "dark"], p=[0.55, 0.45])),
                        "family": r["family"], "segment": r["segment"]})
        n_shots += len(shots)
    out = {"entries": entries, "n_scenarios": len(entries), "n_stills": n_shots,
           "n_val_stills": sum(len(e["shots"]) for e in entries if e["split_det"] == "val"),
           "val_cams": VAL_CAMS, "train_cams": TRAIN_CAMS, "source_split": "train", "seed": seed,
           "per_light": dict(Counter(s["light"] for e in entries for s in e["shots"])),
           "per_cam": dict(Counter(s["cam"] for e in entries for s in e["shots"]))}
    (ROOT / "data" / "stills_set.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "entries"})


def pass1(n: int, n_trailer: int, seed: int):
    """Split data/render_set.json into a first pass of n base-camera clips (+ up to n_trailer cam_T clips) balanced
    over families and the 6 light x clothing conditions, preferring clips already rendered; the rest -> 'pass2'."""
    from tools.render_queue import clip_dir
    rs = ROOT / "data" / "render_set.json"
    d = json.loads(rs.read_text())
    allc = d.get("clips", []) + d.get("pass2", [])
    base = [c for c in allc if c["cam"] != "cam_T"]
    trailer = [c for c in allc if c["cam"] == "cam_T"]
    done = lambda c: (clip_dir(c["id"], "dataset", c["cam"]) / "meta.json").exists()  # noqa: E731
    rng = np.random.default_rng(seed + 2)
    fams = sorted({c["family"] for c in base})
    conds = sorted({(c["light"], c["clothing"]) for c in base})
    t_fam, t_cond = n / len(fams), n / len(conds)
    nf, nc = Counter(), Counter()
    pool = list(base)
    rng.shuffle(pool)
    chosen = []
    while len(chosen) < n and pool:
        def score(c):
            return (t_fam - nf[c["family"]]) / t_fam + (t_cond - nc[(c["light"], c["clothing"])]) / t_cond + \
                (0.5 if done(c) else 0.0)
        best = max(pool, key=score)
        pool.remove(best)
        chosen.append(best)
        nf[best["family"]] += 1
        nc[(best["light"], best["clothing"])] += 1
    ids1 = {c["id"] for c in chosen}
    tr1 = sorted(trailer, key=lambda c: (not done(c), c["id"] not in ids1))[:n_trailer]
    p1 = chosen + tr1
    k1 = {(c["id"], c["cam"]) for c in p1}
    p2 = [c for c in allc if (c["id"], c["cam"]) not in k1]
    d.update(clips=p1, pass2=p2, n=len(p1), n_base_cam=len(chosen), n_cam_T=len(tr1), n_pass2=len(p2),
             frames=int(sum(c["n_frames"] for c in p1)), per_family=dict(Counter(c["family"] for c in chosen)),
             per_condition={f"{a}/{b}": v for (a, b), v in sorted(Counter((c["light"], c["clothing"])
                                                                           for c in chosen).items())},
             per_segment=dict(Counter(c["segment"] for c in chosen)),
             per_light=dict(Counter(c["light"] for c in chosen)), per_cam=dict(Counter(c["cam"] for c in p1)),
             note="clips = first pass (rendered first); pass2 = rest of the 240 (+cam_T), only if the GPU is idle")
    rs.write_text(json.dumps(d, indent=1))
    print({k: v for k, v in d.items() if k not in ("clips", "pass2")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["clips", "stills", "pass1"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--n-trailer", type=int, default=20)
    ap.add_argument("--per-scenario", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261204)
    a = ap.parse_args()
    if a.what == "pass1":
        pass1(a.n or 120, 8, a.seed)
    elif a.what == "clips":
        pick_clips(a.n or 240, a.n_trailer, a.seed, a.max_frames)
    else:
        pick_stills(a.n or 2500, a.per_scenario, a.seed, a.val_frac)


if __name__ == "__main__":
    main()
