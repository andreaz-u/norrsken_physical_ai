"""Stage 4: detector + tracker + ground projection on the rendered TEST clips, scored against the object-index masks
and the scenario ground truth.

    python -m perception.run                -> data/tracks/<cam>/<id>.pkl, outputs/perception_report.{json,md}
Per clip: person tracks (ByteTrack) in floor metres, forklift ground point per frame, load-from-video flag per frame.
Quality: person dropout when geometrically visible, position error, ID switches, phantom tracks, forklift error,
load accuracy, by light x clothing.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from hsutil import ROOT, load_config, p, write_json
from perception.detector import Detector
from perception.tracker import PersonTracker
from sim.kinematics import ground_from_pixel, undistort_px

FL_PUSH_M = 1.2


def clip_dir(cam, sid) -> Path:
    return ROOT / "data" / "renders" / "dataset" / cam / f"{sid:05d}"


def to_ground(cam, boxes):
    if len(boxes) == 0:
        return np.zeros(0), np.zeros(0)
    K, R, C = np.asarray(cam["K"]), np.asarray(cam["R_world_to_cam"]), np.asarray(cam["pos"], float)
    u, v = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]
    uu, vv = undistort_px(K, cam.get("k1", 0.0) or 0.0, u, v)
    return ground_from_pixel(K, R, C, uu, vv)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def process(sid: int, cam_name: str, det: Detector, cfg: dict) -> dict:
    d = clip_dir(cam_name, sid)
    meta = json.loads((d / "meta.json").read_text())
    cam = json.loads((d / "camera.json").read_text())
    gt = json.loads((d / "gt.json").read_text())
    bx = json.loads((d / "boxes.json").read_text())["frames"]
    frames = sorted((d / "rgb").glob("*.jpg"))
    T = len(frames)
    hz = meta["fps"]
    dets = det.detect([str(f) for f in frames])
    trk = PersonTracker(fps=hz)
    tracks: dict[int, dict] = {}
    fl_obs = np.full((T, 2), np.nan)
    load_raw = np.zeros(T, bool)
    q = dict(present=0, hit=0, pos_err=[], fl_err=[], fl_present=0, fl_hit=0)
    match_hist: dict[int, list] = {}
    gt_track: dict[int, dict] = {}
    for i, dd in enumerate(dets):
        boxes, ids = trk.update(dd["person_xyxy"], dd["person_conf"])
        conf_of = {}
        if len(boxes):
            X, Y = to_ground(cam, boxes)
            # map ByteTrack boxes back to a detection confidence (best IoU)
            for b, tid in zip(boxes, ids):
                cs = [iou(b, db) for db in dd["person_xyxy"]]
                conf_of[int(tid)] = float(dd["person_conf"][int(np.argmax(cs))]) if cs else 0.3
            for b, tid, x, y in zip(boxes, ids, X, Y):
                if np.isfinite(x):
                    t = tracks.setdefault(int(tid), dict(f=[], x=[], y=[], conf=[], box=[]))
                    t["f"].append(i); t["x"].append(float(x)); t["y"].append(float(y)); t["conf"].append(conf_of[int(tid)])
                    t["box"].append(b.tolist())
        fb = dd["forklift_xyxy"]
        if len(fb):
            k = int(np.argmax((fb[:, 2] - fb[:, 0]) * (fb[:, 3] - fb[:, 1])))
            X, Y = to_ground(cam, fb[k:k + 1])
            if np.isfinite(X[0]):
                # the box bottom-centre is the forklift's near edge as seen from the camera: push the point 1.2 m
                # (ASSUMPTION, ~half the footprint depth; calibrated on renders) away from the camera along the floor
                u = np.array([X[0], Y[0]]) - np.asarray(cam["pos"][:2], float)
                u = u / (np.linalg.norm(u) + 1e-9)
                fl_obs[i] = (X[0] + FL_PUSH_M * u[0], Y[0] + FL_PUSH_M * u[1])
            for pb in dd["pallet_xyxy"]:
                a = max(0, min(pb[2], fb[k][2]) - max(pb[0], fb[k][0])) * max(0, min(pb[3], fb[k][3]) - max(pb[1], fb[k][1]))
                pa = (pb[2] - pb[0]) * (pb[3] - pb[1])
                if pa > 0 and a / pa > 0.5:
                    px, py = to_ground(cam, np.asarray([pb]))
                    if np.isfinite(px[0]) and np.isfinite(fl_obs[i, 0]) and np.hypot(px[0] - fl_obs[i, 0], py[0] - fl_obs[i, 1]) < 3.0:
                        load_raw[i] = True
        # quality vs mask boxes / GT
        g = gt["frames"][i]
        objs = bx[i]["objects"] if isinstance(bx[i], dict) else bx[i]
        for o in objs:
            if o["cls"] == "person" and o.get("px", 999) >= 60:
                pid = o["id"] - 100
                gp = next((pp for pp in g["people"] if pp["id"] == pid), None)
                if gp is None or gp["vis"].get(cam_name, 0) < cfg["person"]["visible_frac"]:
                    continue
                q["present"] += 1
                best, btid = 0.0, None
                for b, tid in zip(boxes, ids):
                    v = iou(o["bbox"], b)
                    if v > best:
                        best, btid = v, int(tid)
                if best >= 0.3:
                    q["hit"] += 1
                    match_hist.setdefault(pid, []).append((i, btid))
                    t = tracks.get(btid)
                    if t and t["f"] and t["f"][-1] == i:
                        q["pos_err"].append((t["x"][-1] - gp["x"], t["y"][-1] - gp["y"]))
                    gt_track.setdefault(btid, {}).setdefault(pid, 0)
                    gt_track[btid][pid] += 1
            if o["id"] == 1 and o.get("px", 999) >= 200:
                q["fl_present"] += 1
                if np.isfinite(fl_obs[i, 0]):
                    q["fl_hit"] += 1
                    q["fl_err"].append((fl_obs[i, 0] - g["forklift"]["x"], fl_obs[i, 1] - g["forklift"]["y"]))
    # load from video: majority over 5 frames
    load_obs = np.array([load_raw[max(0, i - 4):i + 1].mean() >= 0.5 for i in range(T)])
    loaded_true = bool(gt["loaded"])
    fl_seen = np.isfinite(fl_obs[:, 0])
    load_acc = float((load_obs[fl_seen] == loaded_true).mean()) if fl_seen.any() else None
    id_sw = 0
    for pid, h in match_hist.items():
        last = None
        for _, tid in h:
            if last is not None and tid != last:
                id_sw += 1
            last = tid
    ghosts = [tid for tid in tracks if tid not in gt_track]
    out_tracks = []
    for tid, t in sorted(tracks.items()):
        gid = max(gt_track[tid], key=gt_track[tid].get) if tid in gt_track else -1
        out_tracks.append(dict(tid=tid, gt=gid, f=np.asarray(t["f"]), x=np.asarray(t["x"]), y=np.asarray(t["y"]),
                               conf=np.asarray(t["conf"])))
    lost = [(float(t["x"][-1]), float(t["y"][-1]), float(t["f"][-1] / hz), len(t["f"]), float(np.mean(t["conf"])))
            for t in out_tracks if t["f"][-1] < T - 1]
    quality = dict(id=sid, cam=cam_name, light=meta["conditions"]["light"], clothing=meta["conditions"]["clothing"],
                   family=meta["family"], frames=T, present=q["present"], hit=q["hit"],
                   pos_err=np.asarray(q["pos_err"]).reshape(-1, 2), fl_present=q["fl_present"], fl_hit=q["fl_hit"],
                   fl_err=np.asarray(q["fl_err"]).reshape(-1, 2), id_switches=id_sw, n_ghost_tracks=len(ghosts),
                   ghost_frames=int(sum(len(tracks[g]["f"]) for g in ghosts)), load_acc=load_acc, loaded_true=loaded_true,
                   duration_s=T / hz, detector=det.name)
    return dict(tracks=out_tracks, lost=lost, fl_obs=fl_obs, load_obs=load_obs.astype(int), hz=hz,
                braking_from=(gt["render_stop"] or {}).get("i_brake"), quality=quality)


def rendered(cfg) -> list[tuple[int, str]]:
    rs = json.loads(p("data/render_set.json").read_text())["clips"]
    out = []
    for c in rs:
        d = clip_dir(c["cam"], int(c["id"]))
        if (d / "meta.json").exists() and (d / "boxes.json").exists() and (d / "gt.json").exists():
            out.append((int(c["id"]), c["cam"]))
    return out


def report(rows: list[dict]):
    import pandas as pd
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("pos_err", "fl_err")} for r in rows])
    pe = np.concatenate([r["pos_err"] for r in rows if len(r["pos_err"])]) if rows else np.zeros((0, 2))
    fe = np.concatenate([r["fl_err"] for r in rows if len(r["fl_err"])]) if rows else np.zeros((0, 2))
    out = dict(n_clips=int(len(df)), detector=rows[0]["detector"] if rows else None,
               person_recall_when_visible=float(df.hit.sum() / max(df.present.sum(), 1)),
               person_pos_err_median_m=float(np.median(np.hypot(*pe.T))) if len(pe) else None,
               person_pos_sigma_m=float(np.sqrt(np.mean((pe - np.median(pe, 0)) ** 2))) if len(pe) else None,
               id_switch_per_s=float(df.id_switches.sum() / df.duration_s.sum()),
               ghost_tracks_per_min=float(df.n_ghost_tracks.sum() / (df.duration_s.sum() / 60)),
               forklift_detect_rate=float(df.fl_hit.sum() / max(df.fl_present.sum(), 1)),
               forklift_err_median_m=float(np.median(np.hypot(*fe.T))) if len(fe) else None,
               forklift_bias_m=np.median(fe, 0).tolist() if len(fe) else None,
               forklift_sigma_m=float(np.sqrt(np.mean((fe - np.median(fe, 0)) ** 2))) if len(fe) else None,
               load_accuracy=float(df.load_acc.dropna().mean()) if df.load_acc.notna().any() else None)
    by = {}
    for (lt, cl), g in df.groupby(["light", "clothing"]):
        rr = [r for r in rows if r["light"] == lt and r["clothing"] == cl]
        pe_g = np.concatenate([r["pos_err"] for r in rr if len(r["pos_err"])]) if any(len(r["pos_err"]) for r in rr) else np.zeros((0, 2))
        by[f"{lt}|{cl}"] = dict(n=int(len(g)), recall=float(g.hit.sum() / max(g.present.sum(), 1)),
                                pos_sigma=float(np.sqrt(np.mean((pe_g - np.median(pe_g, 0)) ** 2))) if len(pe_g) > 5 else None,
                                id_switch_per_s=float(g.id_switches.sum() / g.duration_s.sum()),
                                ghost_per_min=float(g.n_ghost_tracks.sum() / (g.duration_s.sum() / 60)))
    out["by_condition"] = by
    write_json(p("outputs/perception_report.json"), out)
    md = ["# Perception on rendered test clips (SIMULATED)", "", f"Detector: {out['detector']}, clips: {out['n_clips']}", ""]
    md += [f"- {k}: {v}" for k, v in out.items() if k not in ("by_condition",)]
    md += ["", "| light | clothing | clips | person recall when visible | position sigma (m) | ID switches /s | phantom tracks /min |",
           "|---|---|---|---|---|---|---|"]
    for k, v in by.items():
        lt, cl = k.split("|")
        md.append(f"| {lt} | {cl} | {v['n']} | {v['recall']:.2f} | {v['pos_sigma'] if v['pos_sigma'] is None else round(v['pos_sigma'], 3)} | "
                  f"{v['id_switch_per_s']:.3f} | {v['ghost_per_min']:.2f} |")
    p("outputs/perception_report.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "by_condition"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    todo = rendered(cfg)
    if a.quick or a.limit:
        todo = todo[: (a.limit or 2)]
    det = Detector(a.weights)
    rows = []
    t0 = time.time()
    for sid, cam in todo:
        f = p(f"data/tracks/{cam}/{sid:05d}.pkl")
        if f.exists() and not a.force:
            r = pickle.loads(f.read_bytes())
        else:
            r = process(sid, cam, det, cfg)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(r))
        rows.append(r["quality"])
    print(f"{len(todo)} clips in {time.time() - t0:.0f} s")
    report(rows)


if __name__ == "__main__":
    main()
