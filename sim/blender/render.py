"""Render one scenario: a clip (dataset / hero / cycles) or a batch of stills (detector training).

Inside Blender (called by tools/render_queue.py, never by hand):
    blender -b -noaudio -P sim/blender/render.py -- <job.json>
writes <out>/raw/<shot>_rgb_####.png (clean RGB), <shot>_mask_####.png (Workbench flat object colours, Raw view)
and <out>/raw/blender_out.json.

Outside Blender this module provides the trajectory helpers used for both animation and ground truth:
`render_poses` (forklift poses incl. the render-only emergency stop from `render_stop`), `people_at`,
`frame_times`, `distort_points`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


# ============================================================================= helpers (no bpy)

def frame_times(sc: dict, fps: float, max_frames: int | None = None, t0: float | None = None,
                t1: float | None = None) -> np.ndarray:
    t = np.asarray(sc["t"], float)
    a = t[0] if t0 is None else max(t[0], t0)
    b = t[-1] if t1 is None else min(t[-1], t1)
    n = int(math.floor((b - a) * fps + 1e-6)) + 1
    times = a + np.arange(n) / fps
    return times[:max_frames] if max_frames else times


def _interp(t, ts, v):
    return np.interp(ts, t, np.asarray(v, float))


def _route_path(sc):
    from sim import world
    from sim.kinematics import Path
    r = world.ROUTES.get(sc.get("route"))
    rad = (sc.get("params") or {}).get("radius")
    if r is None or rad is None:
        return None
    return Path(r["wps"], rad)


def render_poses(sc: dict, times) -> dict:
    """Forklift front-axle pose at `times` as RENDERED: the stored trajectory, except that for danger
    scenarios with `render_stop` the forklift emergency-brakes from frame i_brake at a (m/s^2) along its path
    (s = s_b + v0 tau - a tau^2 / 2, capped at standstill) so the render never shows contact."""
    times = np.asarray(times, float)
    t = np.asarray(sc["t"], float)
    fl = sc["forklift"]
    hd_st = np.unwrap(np.asarray(fl["heading"], float))
    d = int(fl["dir"]) if np.ndim(fl["dir"]) == 0 else int(np.asarray(fl["dir"])[0])
    x = _interp(t, times, fl["x"])
    y = _interp(t, times, fl["y"])
    hd = _interp(t, times, hd_st)
    v = _interp(t, times, fl["v"])
    s = _interp(t, times, fl["s"]) if "s" in fl else None
    braking = np.zeros(len(times), bool)
    path = _route_path(sc)
    rs = sc.get("render_stop")
    if rs:
        ib = int(rs["i_brake"])
        tb = float(t[ib])
        a = float(rs["a"])
        v0 = float(fl["v"][ib])
        m = times >= tb - 1e-9
        tau = np.minimum(times[m] - tb, v0 / a if a > 0 else 0.0)
        ds = v0 * tau - 0.5 * a * tau ** 2
        braking[m] = True
        v = v.copy()
        v[m] = np.maximum(v0 - a * (times[m] - tb), 0.0)
        if path is not None and s is not None:
            sb = float(fl["s"][ib])
            px, py, psi, _ = path.at(sb + ds)
            h = psi if d > 0 else psi + math.pi
            h = h + 2 * math.pi * np.round((hd_st[ib] - h[0]) / (2 * math.pi)) if len(h) else h
            x, y, hd = x.copy(), y.copy(), hd.copy()
            x[m], y[m], hd[m] = px, py, h
            s = s.copy()
            s[m] = sb + ds
        else:   # generic: decelerate along the stored polyline
            X, Y = np.asarray(fl["x"], float), np.asarray(fl["y"], float)
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
            sq = cum[ib] + ds
            x, y, hd = x.copy(), y.copy(), hd.copy()
            x[m], y[m] = np.interp(sq, cum, X), np.interp(sq, cum, Y)
            hd[m] = np.interp(sq, cum, hd_st)
    # curvature of the travel path (for rear-wheel steering)
    if path is not None and s is not None:
        kap = path.at(s)[3]
    else:
        dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        kap = np.gradient(hd) / np.maximum(np.gradient(dist), 1e-3) * d
        kap[np.gradient(dist) < 1e-3] = 0.0
    return dict(x=x, y=y, heading=hd, v=v, dir=np.full(len(times), d), kappa=kap,
                s=s if s is not None else np.zeros(len(times)), braking=braking)


def people_at(sc: dict, times) -> list:
    t = np.asarray(sc["t"], float)
    out = []
    for p in sc["people"]:
        X = np.array([np.nan if v is None else v for v in p["x"]], float)
        Y = np.array([np.nan if v is None else v for v in p["y"]], float)
        ok = np.isfinite(X)
        if not ok.any():
            continue
        x = np.interp(times, t[ok], X[ok])
        y = np.interp(times, t[ok], Y[ok])
        near = np.clip(np.searchsorted(t, times - 1e-9), 0, len(t) - 1)
        x[~ok[near]] = np.nan
        y[~ok[near]] = np.nan
        out.append(dict(id=int(p["id"]), role=p.get("role"), clothing=p.get("clothing", "hivis"), x=x, y=y))
    return out


def distort_points(u, v, K, k1):
    """Forward radial model x_d = x_u (1 + k1 r_u^2), focal-normalised, principal point at the image centre."""
    f, cx, cy = K[0][0], K[0][2], K[1][2]
    x, y = (np.asarray(u) - cx) / f, (np.asarray(v) - cy) / f
    r2 = x * x + y * y
    return x * (1 + k1 * r2) * f + cx, y * (1 + k1 * r2) * f + cy


def undistort_points(u, v, K, k1, iters=10):
    f, cx, cy = K[0][0], K[0][2], K[1][2]
    xd, yd = (np.asarray(u, float) - cx) / f, (np.asarray(v, float) - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        x, y = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    return x * f + cx, y * f + cy


# ============================================================================= Blender side

def _clear_scene():
    import bpy
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def _camera(cam: dict, overscan: float):
    import bpy
    from mathutils import Matrix

    W, H = cam["width_px"], cam["height_px"]
    Wo = int(round(W * overscan / 2)) * 2
    Ho = int(round(H * overscan / 2)) * 2
    ob = bpy.data.objects.get("cctv")
    if ob is None:
        cd = bpy.data.cameras.new("cctv")
        ob = bpy.data.objects.new("cctv", cd)
        bpy.context.scene.collection.objects.link(ob)
    cd = ob.data
    cd.sensor_fit = "HORIZONTAL"
    fx = cam["K"][0][0]
    # focal from K (exact even if focal_mm / sensor were rounded): lens/sensor = fx / W
    cd.sensor_width = cam["sensor_width_mm"] * Wo / W
    cd.lens = fx / W * cam["sensor_width_mm"]
    cd.clip_start = 0.05
    cd.clip_end = 300
    R = np.array(cam["R_world_to_cam"])
    Mrot = R.T @ np.diag([1.0, -1.0, -1.0])
    mw = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            mw[i][j] = Mrot[i, j]
        mw[i][3] = cam["pos"][i]
    ob.matrix_world = mw
    bpy.context.scene.camera = ob
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = Wo, Ho
    sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
    return ob, (Wo, Ho)


def _engine(preset: dict):
    import bpy
    sc = bpy.context.scene
    sc.render.fps = int(preset["fps"])
    sc.render.use_motion_blur = bool(preset.get("motion_blur", False))
    sc.render.motion_blur_shutter = float(preset.get("shutter", 0.5))
    sc.render.dither_intensity = 1.0
    if preset["engine"] == "CYCLES":
        sc.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = preset.get("device", "CUDA")
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == prefs.compute_device_type
        sc.cycles.device = "GPU"
        sc.cycles.samples = int(preset["samples"])
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = float(preset.get("adaptive_threshold", 0.05))
        sc.cycles.use_denoising = True
        sc.cycles.denoiser = preset.get("denoiser", "OPENIMAGEDENOISE")
        sc.cycles.max_bounces = 4
        sc.cycles.light_sampling_threshold = 0.01
        sc.render.use_persistent_data = True
    else:
        sc.render.engine = "BLENDER_EEVEE"
        ee = sc.eevee
        ee.taa_render_samples = int(preset.get("taa_samples", 8))
        for k, v in (("use_raytracing", bool(preset.get("raytracing", False))),
                     ("use_fast_gi", bool(preset.get("fast_gi", True))),
                     ("volumetric_samples", int(preset.get("volumetric_samples", 16))),
                     ("volumetric_tile_size", "8"), ("volumetric_end", 80.0), ("use_shadows", True),
                     ("shadow_ray_count", 1), ("shadow_step_count", 4), ("use_volumetric_shadows", False),
                     ("motion_blur_steps", 1), ("fast_gi_resolution", "2"), ("shadow_resolution_scale", 0.5),
                     ("clamp_surface_indirect", 3.0), ("fast_gi_ray_count", 2)):
            if hasattr(ee, k):
                try:
                    setattr(ee, k, v)
                except Exception as e:  # noqa: BLE001
                    print("eevee setting", k, e)
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"


def _mask_setup():
    import bpy
    sc = bpy.context.scene
    for ob in bpy.data.objects:
        if "mask" not in ob.keys():
            ob.color = (0.0, 0.0, 0.0, 1.0)
        if ob.name == "haze":
            ob.hide_render = True
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "FLAT"
    sh.color_type = "OBJECT"
    sh.show_shadows = False
    sh.show_cavity = False
    sh.show_object_outline = False
    sh.show_specular_highlight = False
    sc.display.render_aa = "OFF"
    sc.render.use_motion_blur = False
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Raw"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    if sc.world:
        sc.world.color = (0, 0, 0)


def blender_main(job_path: str):
    import bpy

    from sim.blender import build_world, forklift, lighting, people

    job = json.loads(Path(job_path).read_text())
    sc = json.loads(Path(job["scenario"]).read_text())
    preset = job["preset"]
    out_raw = Path(job["out"]) / "raw"
    out_raw.mkdir(parents=True, exist_ok=True)
    seed = int(job.get("seed", sc.get("id", 0)))
    rng = np.random.default_rng([seed, 99])
    rng_l = np.random.default_rng([seed, 77])
    t0 = time.time()
    _clear_scene()
    scn = bpy.context.scene
    # ---- animation time base
    if job["mode"] == "clip":
        times = np.asarray(job["times"], float)
    else:
        times = np.asarray(sc["t"], float)
    n = len(times)
    scn.frame_start, scn.frame_end = 1, n
    fps = float(preset["fps"])
    open_side = any(sh.get("light") == "backlight" for sh in job["shots"])
    static = build_world.build_static(sc, rng, open_side_door=open_side)
    fixtures = lighting.build_fixtures()
    # ---- forklift
    F = job["forklift_cfg"]
    loaded = bool(sc["forklift"]["loaded"])
    FL = forklift.build_forklift(F, loaded, float(sc["params"].get("load_h", 1.2)), rng, static["rack_mats"])
    poses = render_poses(sc, times)
    forklift.animate_forklift(FL, poses, fps)
    # ---- people
    ppl = people_at(sc, times)
    fx0, fy0 = float(poses["x"][0]), float(poses["y"][0])
    workers = []
    for p in ppl:
        clothing = job.get("clothing_override") or p["clothing"]
        var = 1000 + (seed * 7 + p["id"] * 3) % people.N_VARIANTS
        Wk = people.build_worker(var, clothing, np.random.default_rng([seed, p["id"], 5]), pid=p["id"])
        x, y = p["x"].copy(), p["y"].copy()
        present = np.isfinite(x)
        x[~present] = np.nanmean(x) if present.any() else 0.0
        y[~present] = np.nanmean(y) if present.any() else 0.0
        idle = math.atan2(y[0] - fy0, x[0] - fx0)       # standing workers have their back to the forklift
        people.animate_worker(Wk, x, y, fps, idle_heading=idle, phase0=float(rng.uniform(0, 6.28)))
        if not present.all():
            for k in range(n):
                for ob in Wk["objs"]:
                    ob.hide_render = not bool(present[k])
                    ob.keyframe_insert("hide_render", frame=k + 1)
        workers.append({"id": p["id"], "variant": var, "clothing": clothing, "spec": Wk["spec"]})
    # ---- optional zone projection (hero concept shot)
    proj = None
    if job.get("zone_json"):
        from sim.blender import projection
        proj = projection.add_zone_projection(job["zone_json"], sc, times, preset["engine"], out_raw,
                                              prep=job.get("zone_prep"))
    _engine(preset)
    t_build = time.time() - t0
    # ---- RGB
    shots_out = []
    cur_light = None
    for sh in job["shots"]:
        cam = sh["cam"]
        _, (Wo, Ho) = _camera(cam, job["overscan"])
        if sh["light"] != cur_light:
            linfo = lighting.apply(sh["light"], fixtures, static, np.random.default_rng([seed, 31, len(shots_out)]),
                                   haze=float(preset.get("haze", 0.0)))
            if preset["engine"] == "CYCLES":
                # Cycles has real indirect light: no fake roof bounce, darker exposure than the EEVEE calibration
                roof = static["shell"]["mats"]["roof"]
                [n for n in roof.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0].inputs[
                    "Emission Strength"].default_value = 0.0
                scn.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.2
                scn.view_settings.exposure += float(preset.get("exposure_offset", -1.2))
                linfo["exposure"] = scn.view_settings.exposure
            cur_light = sh["light"]
        t1 = time.time()
        if job["mode"] == "clip":
            scn.render.filepath = str(out_raw / f"{sh['name']}_rgb_")
            bpy.ops.render.render(animation=True)
            frames = list(range(1, n + 1))
        else:
            frames = [int(sh["frame"]) + 1]
            scn.frame_set(frames[0])
            scn.render.filepath = str(out_raw / f"{sh['name']}_rgb_{frames[0]:04d}.png")
            bpy.ops.render.render(write_still=True)
        dt = time.time() - t1
        shots_out.append({"name": sh["name"], "frames": frames, "render_size": [Wo, Ho], "rgb_s": dt,
                          "rgb_s_per_frame": dt / len(frames), "lighting": linfo})
    # ---- masks (Workbench, same cameras/frames)
    t2 = time.time()
    _mask_setup()
    for sh, so in zip(job["shots"], shots_out):
        _camera(sh["cam"], job["overscan"])
        if job["mode"] == "clip":
            scn.render.filepath = str(out_raw / f"{sh['name']}_mask_")
            bpy.ops.render.render(animation=True)
        else:
            scn.frame_set(so["frames"][0])
            scn.render.filepath = str(out_raw / f"{sh['name']}_mask_{so['frames'][0]:04d}.png")
            bpy.ops.render.render(write_still=True)
    t_mask = time.time() - t2
    out = {"frames": n, "times": times.tolist(), "shots": shots_out, "build_s": t_build, "mask_s": t_mask,
           "blender": bpy.app.version_string, "engine": preset["engine"], "workers": workers,
           "forklift_colour": FL["colour"], "projection": proj,
           "open_side_door": open_side}
    (out_raw / "blender_out.json").write_text(json.dumps(out, default=float))
    tot = sum(s["rgb_s"] for s in shots_out)
    nf = sum(len(s["frames"]) for s in shots_out)
    print(f"RENDER_DONE shots={len(shots_out)} frames={nf} build={t_build:.1f}s rgb={tot:.1f}s "
          f"({tot / max(nf, 1):.3f}s/f) mask={t_mask:.1f}s")


if __name__ == "__main__" and "--" in sys.argv:
    blender_main(sys.argv[sys.argv.index("--") + 1])
