"""Resumable render queue (dataset / hero / cycles clips, detector stills) + CPU post-processing.

    # any scenario (incl. hero ids >= 90000), any preset, one camera:
    python tools/render_queue.py --ids 90001 --preset hero --cam cam_D [--zone-json zones.json]
    python tools/render_queue.py --ids 12 --preset dataset --cam cam_A --max-frames 20 --override light=dim --tag test
    python tools/render_queue.py --ids 12 --preset cycles --cam cam_D --t0 3.0 --t1 6.0
    # the dataset (resumable; several workers may share one set, atomic per-clip claims):
    python tools/render_queue.py --set data/render_set.json --preset dataset
    # detector stills (batches of stills per scenario build):
    python tools/render_queue.py stills --set data/stills_set.json

Clip output: data/renders/<preset>/<cam>/<id>/ (tagged tests: data/render_checks/<preset>/<cam>/<id>_<tag>/)
    rgb/000000.jpg ... (CCTV look applied), clip.mp4, mask/000000.png (uint16 ids: 0 bg, 1 forklift body,
    2 forks, 3 pallet/load on forks, 100+k person id k, 1000+j staging pallet unit j), boxes.json (per frame,
    per id, from masks), camera.json (K, R_world_to_cam, pos, k1 distortion), gt.json (per-frame ground truth
    from the scenario JSON incl. the render-only emergency stop), meta.json (timings, conditions, checks).
Progress: logs/render_progress.csv. GPU admission: tools/gpu_queue.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

cv2.setNumThreads(2)   # post-processing shares the CPUs with Blender and other jobs

from sim.blender.cctv_look import CCTVLook, max_k1_for_overscan  # noqa: E402
from sim.blender.render import distort_points, people_at, render_poses, frame_times  # noqa: E402
from sim import kinematics as Kin  # noqa: E402
from tools.gpu_queue import run_gpu_cmd  # noqa: E402

PROGRESS = ROOT / "logs" / "render_progress.csv"
CLAIMS = ROOT / "data" / "render_claims"
MASK_CODES = {40: "forklift", 80: "forks", 120: "load", 160: "person", 200: "pallet"}
YOLO_NAMES = ["forklift", "pallet", "person"]
GPU_KIND = {"dataset": "eevee_dataset", "stills": "stills", "hero": "eevee_hero", "cycles": "cycles"}


CLIP_README = {
    "label": "SIMULATED (Blender EEVEE/Cycles + CCTV post-process). Ground truth comes from the scenario JSON.",
    "rgb/NNNNNN.jpg": "frame i (CCTV look: slight barrel distortion k1, vignette, noise, JPEG); i = 0..frames-1",
    "clip.mp4": "same frames, H.264, fps from meta.json",
    "mask/NNNNNN.png": "uint16 id image, same distorted geometry as rgb: 0 background, 1 forklift body (incl. mast, "
                       "guard, driver), 2 forks + carriage, 3 pallet/load on the forks, 100+k person with scenario "
                       "people[].id = k, 1000+j staging/hide/trailer pallet unit j. Read with cv2.IMREAD_UNCHANGED",
    "boxes.json": "per frame: objects [{id, cls, bbox [x0,y0,x1,y1) px, px count}] from the mask; yolo [[cls, x0, y0, "
                  "x1, y1]] with classes 0 forklift (ids 1+2), 1 pallet (3 and >=1000), 2 person",
    "camera.json": "K (pinhole, scaled to this resolution), R_world_to_cam (OpenCV rows right/down/forward), pos, k1. "
                   "Rendered pixels are DISTORTED: undistort with sim.kinematics.undistort_px(K, k1, u, v) before "
                   "sim.kinematics.ground_from_pixel; project GT with project() then distort_px()",
    "gt.json": "per frame i: t (scenario time axis), forklift pose AS RENDERED (render_stop emergency brake applied; "
               "braking flag), forklift_nominal (scenario trajectory), people [{id, role, clothing, x, y, vis per cam, "
               "conflict_nominal}] + scenario labels / conditions / render_stop",
    "meta.json": "preset, cam, fps, frames, t_start/t_end, conditions, lighting, timings, projection_check "
                 "(person mask bottom vs projected GT feet, px)",
}


def rcfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "render.yaml").read_text())


def dcfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())


def scen_path(sid) -> Path:
    p = Path(str(sid))
    if p.suffix == ".json" and p.exists():
        return p
    return ROOT / "data" / "scenarios" / f"scenario_{int(sid):05d}.json"


def clip_dir(sid, preset, cam, tag=None) -> Path:
    base = ROOT / "data" / ("render_checks" if tag else "renders")
    return base / preset / cam / (f"{int(sid):05d}" + (f"_{tag}" if tag else ""))


# ----------------------------------------------------------------------------- masks

def decode_mask(bgr: np.ndarray) -> np.ndarray:
    """Workbench flat-colour mask (BGR uint8) -> uint16 id image."""
    r = bgr[..., 2].astype(np.int32)
    g = bgr[..., 1].astype(np.int32)
    ids = np.zeros(r.shape, np.uint16)
    for code, kind in MASK_CODES.items():
        m = np.abs(r - code) <= 6
        if kind == "forklift":
            ids[m] = 1
        elif kind == "forks":
            ids[m] = 2
        elif kind == "load":
            ids[m] = 3
        elif kind == "person":
            ids[m] = (100 + g[m]).astype(np.uint16)
        else:
            ids[m] = (1000 + g[m]).astype(np.uint16)
    return ids


def id_class(i: int) -> str:
    return {1: "forklift_body", 2: "forks", 3: "load"}.get(i, "person" if 100 <= i < 1000 else "staging_pallet")


def boxes_from_ids(ids: np.ndarray, min_px: int = 12) -> list:
    """Per-id bounding boxes in one pass over the non-zero pixels."""
    ys, xs = np.nonzero(ids)
    if len(ys) == 0:
        return []
    v = ids[ys, xs]
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    x0 = np.full(len(u), 1 << 30)
    y0 = np.full(len(u), 1 << 30)
    x1 = np.full(len(u), -1)
    y1 = np.full(len(u), -1)
    np.minimum.at(x0, inv, xs)
    np.minimum.at(y0, inv, ys)
    np.maximum.at(x1, inv, xs)
    np.maximum.at(y1, inv, ys)
    out = []
    for k in range(len(u)):
        if cnt[k] < min_px:
            continue
        out.append({"id": int(u[k]), "cls": id_class(int(u[k])), "bbox": [int(x0[k]), int(y0[k]), int(x1[k]) + 1,
                                                                          int(y1[k]) + 1], "px": int(cnt[k])})
    return out


def yolo_boxes(objs: list, W: int, H: int, min_px: int = 25, min_side: int = 4) -> list:
    """Class 0 forklift (body+forks), 1 pallet (load on forks + staging pallet units), 2 person."""
    res = []
    fk = [o for o in objs if o["id"] in (1, 2)]
    if fk and sum(o["px"] for o in fk) >= min_px:
        x0 = min(o["bbox"][0] for o in fk)
        y0 = min(o["bbox"][1] for o in fk)
        x1 = max(o["bbox"][2] for o in fk)
        y1 = max(o["bbox"][3] for o in fk)
        res.append((0, x0, y0, x1, y1))
    for o in objs:
        if o["px"] < min_px:
            continue
        b = o["bbox"]
        if b[2] - b[0] < min_side or b[3] - b[1] < min_side:
            continue
        if o["id"] == 3 or o["id"] >= 1000:
            res.append((1, *b))
        elif 100 <= o["id"] < 1000:
            res.append((2, *b))
    return res


# ----------------------------------------------------------------------------- camera / GT

def preset_cam(sc: dict, cam: str, W: int, H: int) -> dict:
    c = dict(sc["cameras"][cam])
    s = W / c["width_px"]
    K = (np.array(c["K"], float) * np.array([[s, 1, s], [1, s, s], [1, 1, 1]])).tolist()
    c.update(width_px=W, height_px=H, K=K)
    return c


def build_gt(sc: dict, times: np.ndarray, cam: str | None) -> dict:
    poses = render_poses(sc, times)
    t = np.asarray(sc["t"], float)
    fl = sc["forklift"]
    hd = np.unwrap(np.asarray(fl["heading"], float))
    nom = {k: np.interp(times, t, np.asarray(v, float)) for k, v in
           (("x", fl["x"]), ("y", fl["y"]), ("heading", hd), ("v", fl["v"]))}
    near = np.clip(np.searchsorted(t, times - 1e-9), 0, len(t) - 1)
    ppl = people_at(sc, times)
    src_by_id = {int(q["id"]): q for q in sc["people"]}
    frames = []
    for i, tt in enumerate(times):
        pp = []
        for p in ppl:
            src = src_by_id[p["id"]]
            vis = src.get("vis", {})
            pp.append({"id": p["id"], "role": p["role"], "clothing": p["clothing"],
                       "x": None if not np.isfinite(p["x"][i]) else round(float(p["x"][i]), 3),
                       "y": None if not np.isfinite(p["y"][i]) else round(float(p["y"][i]), 3),
                       "vis": {c: float(v[near[i]]) for c, v in vis.items()},
                       "conflict_nominal": int(src["conflict"][near[i]]) if "conflict" in src else None})
        frames.append({"i": i, "t": round(float(tt), 4),
                       "forklift": {"x": round(float(poses["x"][i]), 4), "y": round(float(poses["y"][i]), 4),
                                    "heading": round(float(poses["heading"][i]), 5),
                                    "v": round(float(poses["v"][i]), 4), "braking": bool(poses["braking"][i])},
                       "forklift_nominal": {k: round(float(v[i]), 4) for k, v in nom.items()},
                       "people": pp})
    return {"scenario_id": sc.get("id"), "family": sc.get("family"), "cls": sc.get("cls"),
            "segment": sc.get("segment"), "route": sc.get("route"), "conditions": sc.get("conditions"),
            "labels": sc.get("labels"), "render_stop": sc.get("render_stop"), "t_offset": sc.get("t_offset"),
            "forklift_rect": fl.get("rect"), "forklift_dir": fl.get("dir"), "loaded": fl.get("loaded"),
            "load_h": (sc.get("params") or {}).get("load_h"), "cam": cam,
            "note": "forklift = pose as rendered (render_stop emergency brake applied); forklift_nominal = "
                    "scenario trajectory; people from the scenario JSON (unchanged); vis = simulator visibility "
                    "fraction at the nearest 10 Hz sample", "frames": frames}


def projection_check(frames_ids: list, gt: dict, K, R, C, k1, W, H, cam: str, min_vis=0.99) -> dict:
    """Person mask bbox bottom-centre vs projected GT feet (person centre on the floor, distorted with k1)."""
    du, dv = [], []
    for i, ids in frames_ids:
        fr = gt["frames"][i]
        for p in fr["people"]:
            if p["x"] is None or p["vis"].get(cam, 0) < min_vis:
                continue
            m = ids == 100 + p["id"]
            if m.sum() < 60:
                continue
            ys, xs = np.nonzero(m)
            if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2:
                continue
            u, v, z = Kin.project(K, R, C, np.array([p["x"], p["y"], 0.0]))
            u, v = distort_points(u, v, K, k1)
            du.append(float(u - (xs.min() + xs.max() + 1) / 2))
            dv.append(float(v - (ys.max() + 1)))
    if not du:
        return {"n": 0}
    return {"n": len(du), "median_abs_du_px": round(float(np.median(np.abs(du))), 2),
            "median_abs_dv_px": round(float(np.median(np.abs(dv))), 2), "mean_dv_px": round(float(np.mean(dv)), 2),
            "median_err_px": round(float(np.median(np.hypot(du, dv))), 2)}


# ----------------------------------------------------------------------------- job building

def _job(sc_path: Path, out: Path, preset_name: str, shots: list, mode: str, times, seed: int,
         clothing_override=None, zone_json=None) -> Path:
    R = rcfg()
    preset = dict(R["presets"][preset_name])
    job = {"scenario": str(sc_path), "out": str(out), "preset": preset, "mode": mode, "shots": shots,
           "times": [float(x) for x in times], "overscan": R["overscan"], "seed": seed,
           "forklift_cfg": dcfg()["forklift"], "clothing_override": clothing_override,
           "zone_json": str(zone_json) if zone_json else None}
    (out / "raw").mkdir(parents=True, exist_ok=True)
    if zone_json:   # rasterise the zone outside Blender (inside, image I/O on the heavy scene is ~20 s/frame)
        from sim.blender.projection import prepare_zone_images
        job["zone_prep"] = prepare_zone_images(zone_json, json.loads(Path(sc_path).read_text()), times,
                                               out / "raw" / "zone")
    p = out / "raw" / "job.json"
    p.write_text(json.dumps(job))
    return p


def _blender(job_path: Path, out: Path, kind: str, name: str, use_slot=True) -> dict:
    cmd = ["blender", "-b", "-noaudio", "-P", str(ROOT / "sim/blender/render.py"), "--", str(job_path)]
    log = out / "render.log"
    t0 = time.time()
    vram = rcfg()["vram_mib"].get(kind.replace("eevee_", ""), 3000)
    if use_slot:
        rc = run_gpu_cmd(cmd, GPU_KIND.get(kind, kind), vram, log, name=name, priority=kind in ("hero", "cycles"))
    else:
        with open(log, "w") as lg:
            rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, cwd=ROOT, stdin=subprocess.DEVNULL).returncode
    bo = out / "raw" / "blender_out.json"
    if rc != 0 or not bo.exists():
        tail = log.read_text(errors="ignore").splitlines()[-30:]
        raise RuntimeError(f"blender failed ({name}) rc={rc}:\n" + "\n".join(tail))
    d = json.loads(bo.read_text())
    d["wall_s"] = time.time() - t0
    return d


def render_clip(sid, preset_name="dataset", cam="cam_A", overrides=None, max_frames=None, t0=None, t1=None,
                tag=None, zone_json=None, keep_raw=False, post_pool=None, use_slot=True, out_dir=None):
    R = rcfg()
    preset = R["presets"][preset_name]
    sp = scen_path(sid)
    sc = json.loads(sp.read_text())
    sid_i = int(sc.get("id", sid if str(sid).isdigit() else 0))
    if cam == "auto":
        cam = best_cam(sc)
    out = Path(out_dir) if out_dir else clip_dir(sid_i, preset_name, cam, tag)
    if out.exists():
        shutil.rmtree(out)
    (out / "raw").mkdir(parents=True)
    W, H = preset["width"], preset["height"]
    if preset_name == "cycles" and t1 is None and t0 is None:
        # short shot around the key moment (cycles is slow): max_seconds ending ~1 s after the event / brake
        key = (sc.get("labels") or {}).get("t_event")
        if sc.get("render_stop"):
            key = sc["t"][sc["render_stop"]["i_brake"]]
        key = key if key is not None else sc["t"][len(sc["t"]) // 2]
        t1 = min(sc["t"][-1], key + 1.5)
        t0 = max(sc["t"][0], t1 - preset.get("max_seconds", 4.0))
    times = frame_times(sc, preset["fps"], max_frames, t0, t1)
    cond = dict(sc["conditions"])
    cond.update(overrides or {})
    camd = preset_cam(sc, cam, W, H)
    seed = zlib.crc32(f"{sid_i}-{cam}".encode())
    rng = np.random.default_rng(seed)
    k1 = float(rng.uniform(*R["k1_range"]))
    k1 = max(k1, max_k1_for_overscan(camd["K"], (W, H), R["overscan"]))
    shots = [{"name": "c", "cam": camd, "light": cond["light"]}]
    cl_over = (overrides or {}).get("clothing")
    jp = _job(sp, out, preset_name, shots, "clip", times, sid_i, cl_over, zone_json)
    bo = _blender(jp, out, preset_name, f"{preset_name}_{cam}_{sid_i}" + (f"_{tag}" if tag else ""), use_slot)

    def finish():
        t_post0 = time.time()
        q = int(rng.integers(preset["jpeg_quality"][0], preset["jpeg_quality"][1] + 1))
        so = bo["shots"][0]
        look = CCTVLook(camd["K"], k1, (W, H), tuple(so["render_size"]), cond["light"], R["cctv"], seed, q)
        for d in ("rgb", "mask"):
            (out / d).mkdir(exist_ok=True)
        gt = build_gt(sc, times, cam)
        boxes = []
        check_ids = []
        n = len(so["frames"])
        for i, f in enumerate(so["frames"]):
            bgr = cv2.imread(str(out / "raw" / f"c_rgb_{f:04d}.png"), cv2.IMREAD_COLOR)
            rgb = look.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), i)
            (out / "rgb" / f"{i:06d}.jpg").write_bytes(look.encode_jpeg(rgb))
            mk = cv2.imread(str(out / "raw" / f"c_mask_{f:04d}.png"), cv2.IMREAD_COLOR)
            ids = look.warp_nearest(decode_mask(mk))
            cv2.imwrite(str(out / "mask" / f"{i:06d}.png"), ids)
            objs = boxes_from_ids(ids)
            boxes.append({"i": i, "t": round(float(times[i]), 4), "objects": objs,
                          "yolo": [list(map(int, b)) for b in yolo_boxes(objs, W, H)]})
            if i % 2 == 0:
                check_ids.append((i, ids))
        K, Rm, C = np.array(camd["K"]), np.array(camd["R_world_to_cam"]), np.array(camd["pos"], float)
        pc = projection_check(check_ids, gt, K, Rm, C, k1, W, H, cam)
        camera = {"cam": cam, "K": camd["K"], "R_world_to_cam": camd["R_world_to_cam"], "pos": camd["pos"],
                  "target": camd.get("target"), "focal_mm": camd["focal_mm"], "width_px": W, "height_px": H,
                  "sensor_width_mm": camd["sensor_width_mm"], "k1": k1,
                  "distortion_model": "x_d = x_u*(1+k1*r_u^2), focal-normalised, principal point = image centre; "
                                      "K is the undistorted pinhole (scaled to this resolution)",
                  "overscan": R["overscan"], "render_size": so["render_size"]}
        (out / "camera.json").write_text(json.dumps(camera, indent=1))
        (out / "gt.json").write_text(json.dumps(gt, separators=(",", ":")))
        (out / "boxes.json").write_text(json.dumps({"yolo_names": YOLO_NAMES, "frames": boxes},
                                                   separators=(",", ":")))
        t_post = time.time() - t_post0
        if preset.get("write_mp4", True) and n > 1:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(preset["fps"]), "-i",
                            str(out / "rgb" / "%06d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                            "-preset", "veryfast", str(out / "clip.mp4")], check=True)
        meta = {"scenario_id": sid_i, "scenario_file": str(sp), "preset": preset_name, "cam": cam,
                "fps": preset["fps"], "width": W, "height": H, "frames": n, "t_start": float(times[0]),
                "t_end": float(times[-1]), "conditions": cond, "overrides": overrides or None, "jpeg_quality": q,
                "family": sc.get("family"), "cls": sc.get("cls"), "segment": sc.get("segment"),
                "split": sc.get("split"), "render_stop": sc.get("render_stop"),
                "lighting": so["lighting"], "workers": bo["workers"], "forklift_colour": bo["forklift_colour"],
                "projection_check": pc, "projection": bo.get("projection"),
                "timing": {"build_s": round(bo["build_s"], 2), "rgb_s": round(so["rgb_s"], 2),
                           "rgb_s_per_frame": round(so["rgb_s_per_frame"], 4), "mask_s": round(bo["mask_s"], 2),
                           "blender_wall_s": round(bo["wall_s"], 2), "post_s": round(t_post, 2)},
                "engine": bo["engine"], "blender": bo["blender"],
                "mask_ids": "0 bg, 1 forklift body, 2 forks+carriage, 3 pallet/load on forks, 100+k person k, "
                            "1000+j staging pallet unit j",
                "mask_note": "masks = Workbench pass at the frame time without motion blur; RGB has motion blur",
                "label": "SIMULATED"}
        (out / "README.json").write_text(json.dumps(CLIP_README, indent=1))
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
        if not keep_raw:
            shutil.rmtree(out / "raw", ignore_errors=True)
        _progress(sid_i, preset_name, cam, tag, n, meta["timing"], pc)
        return out

    if post_pool is not None:
        return post_pool.submit(finish)
    return finish()


def best_cam(sc: dict) -> str:
    """Base camera where the actor is best seen around the key moment (cam_A/cam_X AISLE, cam_D DOCK)."""
    base = [c for c in sc.get("base_cams", []) if c in ("cam_A", "cam_X", "cam_D")]
    if sc.get("segment") == "AISLE":
        cands = [c for c in base if c in ("cam_A", "cam_X")] or ["cam_A", "cam_X"]
    else:
        cands = [c for c in base if c == "cam_D"] or ["cam_D"]
    if len(cands) == 1:
        return cands[0]
    t = np.asarray(sc["t"], float)
    key = (sc.get("labels") or {}).get("t_event")
    key = key if key is not None else t[len(t) // 2]
    w = np.abs(t - key) <= 2.0
    act = [p for p in sc["people"] if p.get("role") == "actor"] or sc["people"]
    score = {}
    for c in cands:
        if not act:
            score[c] = 0.0
            continue
        score[c] = float(np.mean([np.mean(np.asarray(p["vis"].get(c, [0]), float)[w]) for p in act]))
    return max(cands, key=lambda c: score[c])


def _progress(sid, preset, cam, tag, n, timing, pc):
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    new = not PROGRESS.exists()
    with open(PROGRESS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "scenario", "preset", "cam", "tag", "frames", "build_s", "rgb_s", "s_per_frame",
                        "mask_s", "blender_wall_s", "post_s", "proj_n", "proj_median_err_px"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), sid, preset, cam, tag or "", n, timing["build_s"],
                    timing["rgb_s"], timing["rgb_s_per_frame"], timing["mask_s"], timing["blender_wall_s"],
                    timing["post_s"], pc.get("n", 0), pc.get("median_err_px", "")])


# ----------------------------------------------------------------------------- detector stills

def render_stills(entry: dict, use_slot=True, post_pool=None):
    """One scenario build, several stills: entry = {id, shots: [{cam, frame, light}], clothing}."""
    R = rcfg()
    preset = R["presets"]["stills"]
    sid = int(entry["id"])
    sp = scen_path(sid)
    sc = json.loads(sp.read_text())
    out = ROOT / "data" / "renders" / "stills" / f"{sid:05d}"
    if out.exists():
        shutil.rmtree(out)
    (out / "raw").mkdir(parents=True)
    W, H = preset["width"], preset["height"]
    shots = []
    for k, s in enumerate(entry["shots"]):
        shots.append({"name": f"s{k}", "cam": preset_cam(sc, s["cam"], W, H), "light": s["light"],
                      "frame": int(s["frame"]), "cam_name": s["cam"]})
    # group shots by light (fewer light rebuilds)
    order = sorted(range(len(shots)), key=lambda k: shots[k]["light"])
    shots = [shots[k] for k in order]
    seed = zlib.crc32(f"stills-{sid}".encode())
    jp = _job(sp, out, "stills", shots, "stills", sc["t"], seed, entry.get("clothing"))
    bo = _blender(jp, out, "stills", f"stills_{sid}", use_slot)

    def finish():
        rng = np.random.default_rng(seed)
        (out / "rgb").mkdir(exist_ok=True)
        (out / "mask").mkdir(exist_ok=True)
        recs = []
        for sh, so in zip(shots, bo["shots"]):
            f = so["frames"][0]
            k1 = float(rng.uniform(*R["k1_range"]))
            k1 = max(k1, max_k1_for_overscan(sh["cam"]["K"], (W, H), R["overscan"]))
            q = int(rng.integers(preset["jpeg_quality"][0], preset["jpeg_quality"][1] + 1))
            look = CCTVLook(sh["cam"]["K"], k1, (W, H), tuple(so["render_size"]), sh["light"], R["cctv"],
                            seed + f, q)
            bgr = cv2.imread(str(out / "raw" / f"{sh['name']}_rgb_{f:04d}.png"), cv2.IMREAD_COLOR)
            mk = cv2.imread(str(out / "raw" / f"{sh['name']}_mask_{f:04d}.png"), cv2.IMREAD_COLOR)
            if bgr is None or mk is None:
                continue
            rgb = look.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), f)
            stem = f"{sid:05d}_{sh['cam_name']}_{f - 1:03d}_{sh['light']}"
            (out / "rgb" / f"{stem}.jpg").write_bytes(look.encode_jpeg(rgb))
            ids = look.warp_nearest(decode_mask(mk))
            cv2.imwrite(str(out / "mask" / f"{stem}.png"), ids)
            objs = boxes_from_ids(ids)
            recs.append({"stem": stem, "cam": sh["cam_name"], "frame": f - 1, "light": sh["light"], "k1": k1,
                         "objects": objs, "yolo": [list(map(int, b)) for b in yolo_boxes(objs, W, H)],
                         "rgb_s": so["rgb_s"]})
        meta = {"scenario_id": sid, "split": sc.get("split"), "family": sc.get("family"),
                "segment": sc.get("segment"), "clothing": entry.get("clothing"), "stills": recs,
                "timing": {"build_s": bo["build_s"], "mask_s": bo["mask_s"], "blender_wall_s": bo["wall_s"],
                           "rgb_s_per_still": float(np.mean([s["rgb_s"] for s in bo["shots"]]))},
                "label": "SIMULATED"}
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
        shutil.rmtree(out / "raw", ignore_errors=True)
        _progress(sid, "stills", "multi", None, len(recs),
                  {"build_s": round(bo["build_s"], 2), "rgb_s": round(sum(s["rgb_s"] for s in bo["shots"]), 2),
                   "rgb_s_per_frame": round(meta["timing"]["rgb_s_per_still"], 4), "mask_s": round(bo["mask_s"], 2),
                   "blender_wall_s": round(bo["wall_s"], 2), "post_s": 0}, {})
        return out

    if post_pool is not None:
        return post_pool.submit(finish)
    return finish()


# ----------------------------------------------------------------------------- queue runner

def _claim(key: str, done: Path) -> bool:
    if done.exists():
        return False
    CLAIMS.mkdir(parents=True, exist_ok=True)
    f = CLAIMS / f"{key}.claim"
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:   # stale claim from a dead worker -> take it over
            pid = int(f.read_text().strip() or 0)
            os.kill(pid, 0)
            return False
        except (ValueError, ProcessLookupError):
            f.write_text(str(os.getpid()))
            return True
        except PermissionError:
            return False


def run_jobs(jobs: list, post_workers=2, reverse=False):
    """jobs: dicts {kind: clip|stills, ...}. Resumable (meta.json = done), atomic claims for several workers.
    CPU post-processing of clip k overlaps the GPU render of clip k+1."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = jobs[::-1] if reverse else jobs
    t0 = time.time()
    pending = []
    done = 0

    def target(j):
        if j["kind"] == "stills":
            return ROOT / "data" / "renders" / "stills" / f"{int(j['id']):05d}" / "meta.json"
        return clip_dir(j["id"], j["preset"], j["cam"], j.get("tag")) / "meta.json"

    todo = [j for j in jobs if not target(j).exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

    def fail(key, e):
        print(f"FAILED {key}: {e}", flush=True)
        (ROOT / "logs").mkdir(exist_ok=True)
        with open(ROOT / "logs" / "render_failures.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {key} {str(e)[-2000:]}\n")

    def reap(block_until):
        nonlocal done
        while len(pending) >= block_until:
            key, fut = pending.pop(0)
            try:
                fut.result()
                done += 1
                print(f"[{time.time() - t0:7.0f}s] done {key} ({done}/{len(todo)})", flush=True)
            except Exception as e:  # noqa: BLE001
                fail(key, e)

    with ThreadPoolExecutor(post_workers) as pool:
        for j in todo:
            key = f"{j['kind']}_{j.get('preset', 'stills')}_{j.get('cam', 'multi')}_{j['id']}_{j.get('tag') or ''}"
            if not _claim(key, target(j)):
                continue
            try:
                if j["kind"] == "stills":
                    fut = render_stills(j, post_pool=pool)
                else:
                    fut = render_clip(j["id"], j["preset"], j["cam"], j.get("overrides"), tag=j.get("tag"),
                                      post_pool=pool)
                pending.append((key, fut))
            except Exception as e:  # noqa: BLE001
                fail(key, e)
            reap(post_workers)
        reap(1)


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "stills":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--set", default="data/stills_set.json")
        ap.add_argument("--limit", type=int)
        ap.add_argument("--reverse", action="store_true")
        a = ap.parse_args(argv)
        entries = json.loads((ROOT / a.set).read_text())["entries"]
        jobs = [dict(e, kind="stills") for e in entries][: a.limit]
        run_jobs(jobs, reverse=a.reverse)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--set")
    ap.add_argument("--subset", default="clips", help="key of the set file: clips (first pass) or pass2")
    ap.add_argument("--preset", default="dataset")
    ap.add_argument("--cam", default="auto", help="camera name or 'auto' (best base camera)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--override", default="", help="e.g. light=dim,clothing=dark")
    ap.add_argument("--tag")
    ap.add_argument("--zone-json")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--no-gpu-slot", action="store_true", help="(benchmark) bypass the GPU scheduler")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args(argv)
    ov = dict(kv.split("=") for kv in a.override.split(",") if kv) or None
    if a.set:
        d = json.loads((ROOT / a.set).read_text())
        jobs = [{"kind": "clip", "id": int(c["id"]), "cam": c["cam"], "preset": a.preset} for c in d[a.subset]]
        run_jobs(jobs[: a.limit], reverse=a.reverse)
        return
    ids = [x for x in a.ids.split(",") if x]
    for sid in ids:
        try:
            d = render_clip(sid, a.preset, a.cam, ov, a.max_frames, a.t0, a.t1, a.tag, a.zone_json, a.keep_raw,
                            use_slot=not a.no_gpu_slot)
            m = json.loads((d / "meta.json").read_text())
            print(json.dumps({"dir": str(d), "timing": m["timing"], "projection_check": m["projection_check"]}))
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {sid}: {e}", flush=True)
            if not a.keep_going:
                raise


if __name__ == "__main__":
    main()
