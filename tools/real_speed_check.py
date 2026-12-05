"""R1 real-video speed check (no machines near people: a team member walks / jogs / pushes a trolley / cycles past
chalk marks every 5 m in an empty car park, phone fixed 3-5 m up).

    data/real/r1_XX.mp4 + r1_XX.homography.json (tools/click_homography.py)
    data/real/passes.csv: clip,pass,t_start_s,t_end_s,distance_m,mode   (stopwatch / frame-timed, tape-measured)
    python tools/real_speed_check.py           -> outputs/real_speed_check.json, data/real/r1_XX_overlay.mp4

Speed = Kalman-filtered ground track of the tracked subject (YOLO person/bicycle + ByteTrack, feet point through
the homography) between t_start and t_end, vs distance / time. The overlay shows the physics zone around the
moving subject as a stand-in machine, labelled "REAL".
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from hsutil import load_config, p, write_json


def track_clip(video: Path, H: np.ndarray):
    from ultralytics import YOLO
    from perception.ground import filter_series, homography_to_ground
    from perception.tracker import PersonTracker
    m = YOLO(str(p("assets/weights/yolo11m.pt")) if p("assets/weights/yolo11m.pt").exists() else "yolo11m.pt")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    trk = PersonTracker(fps)
    frames, tracks = [], {}
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        r = m.predict(fr, conf=0.25, classes=[0, 1], verbose=False)[0]
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        cf = b.conf.cpu().numpy() if len(b) else np.zeros(0)
        boxes, ids = trk.update(xyxy, cf)
        for bb, tid in zip(boxes, ids):
            X, Y = homography_to_ground(H, np.array([(bb[0] + bb[2]) / 2]), np.array([bb[3]]))
            tracks.setdefault(int(tid), []).append((i, float(X[0]), float(Y[0]), bb.tolist()))
        frames.append(fr)
        i += 1
    if not tracks:
        return fps, frames, None
    tid = max(tracks, key=lambda k: len(tracks[k]))       # the subject = longest track
    a = np.array([(f, x, y) for f, x, y, _ in tracks[tid]])
    xs, ys = filter_series(a[:, 1], a[:, 2], 1.0 / fps)
    return fps, frames, dict(f=a[:, 0].astype(int), x=xs, y=ys, boxes=[q[3] for q in tracks[tid]])


def main():
    cfg = load_config()
    rows = list(csv.DictReader(open(p("data/real/passes.csv"))))
    res = []
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(r)
    for clip, passes in by_clip.items():
        video = p(f"data/real/{clip}.mp4")
        H = np.asarray(json.loads(video.with_suffix(".homography.json").read_text())["H"])
        fps, frames, tr = track_clip(video, H)
        if tr is None:
            continue
        t = tr["f"] / fps
        v = np.hypot(np.gradient(tr["x"], t), np.gradient(tr["y"], t))
        for ps in passes:
            t0, t1 = float(ps["t_start_s"]), float(ps["t_end_s"])
            sel = (t >= t0) & (t <= t1)
            if sel.sum() < 3:
                continue
            v_true = float(ps["distance_m"]) / (t1 - t0)
            # distance travelled along the filtered track / time (robust to jitter)
            d = np.sum(np.hypot(np.diff(tr["x"][sel]), np.diff(tr["y"][sel])))
            v_est = float(d / (t[sel][-1] - t[sel][0]))
            res.append(dict(clip=clip, pass_=ps["pass"], mode=ps.get("mode", ""), v_true=v_true, v_est=v_est,
                            err_pct=100 * (v_est - v_true) / v_true))
        # overlay video: physics zone around the subject (stand-in machine), labelled REAL
        from zone.physics import PhysicsZone
        from sim.kinematics import rect_corners
        Pz = PhysicsZone(cfg)
        Hi = np.linalg.inv(H)
        out = cv2.VideoWriter(str(p(f"data/real/{clip}_overlay.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                              (frames[0].shape[1], frames[0].shape[0]))
        fi = {f: k for k, f in enumerate(tr["f"])}
        for i, fr in enumerate(frames):
            img = fr.copy()
            if i in fi and i > 2:
                k = fi[i]
                vx, vy = (tr["x"][k] - tr["x"][max(k - 3, 0)]), (tr["y"][k] - tr["y"][max(k - 3, 0)])
                sp = float(v[k])
                hd = float(np.arctan2(vy, vx))
                z = Pz.build(dict(x=tr["x"][k], y=tr["y"][k], heading=hd, v=sp, dir=1, yaw_rate=0.0, loaded=0))
                for j in range(len(z["xs"])):
                    c = rect_corners(z["xs"][j], z["ys"][j], z["hds"][j], (-0.3, 0.3, 0.35))
                    q = cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float32), Hi).reshape(-1, 2)
                    cv2.fillPoly(img, [q.astype(np.int32)], (58, 162, 242))
                img = cv2.addWeighted(img, 0.4, fr, 0.6, 0)
                cv2.putText(img, f"{sp * 3.6:.1f} km/h  stopping zone {z['length']:.1f} m", (24, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 239, 242), 2)
            cv2.rectangle(img, (20, 16), (120, 52), (174, 184, 69), -1)
            cv2.putText(img, "REAL", (32, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (34, 21, 13), 2)
            out.write(img)
        out.release()
    if not res:
        raise SystemExit("no passes matched")
    e = np.array([r["err_pct"] for r in res])
    write_json(p("outputs/real_speed_check.json"), dict(n_passes=len(res), speed_error_median_pct=float(np.median(np.abs(e))),
                                                        speed_error_mean_pct=float(np.mean(e)), passes=res))
    print(len(res), "passes, median |error|", float(np.median(np.abs(e))), "%")


if __name__ == "__main__":
    main()
