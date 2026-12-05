"""Hero shots for the demo video: pick scenarios from the results, re-simulate them at 25 fps, run the strategy in
CLOSED LOOP (ideal driver) and write a render scenario whose forklift follows what the system actually made it do.

    python -m viz.hero --make        -> data/scenarios/scenario_9xxxx.json + data/hero/manifest.json
    (render: python tools/render_queue.py --ids <ids> --preset hero --cam <cam>)
    python -m viz.hero --overlays    -> data/hero/<shot>/overlay/%05d.png (1920x1080 RGBA) + preview mp4

Selections are made from outputs/outcomes_test.parquet (ideal driver) and outputs/eval_test_noisy.parquet;
every choice and its reason is written into the manifest.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess

import numpy as np
import pandas as pd

from eval.runner import run
from hsutil import load_config, p, write_json
from sim import world
from sim.kinematics import Path
from sim.sampler import Reject, build, load_scenario, to_jsonable

HERO_HZ = 25
BASE_ID = 90000


def _cfg25(cfg):
    c = copy.deepcopy(cfg)
    c["sim"]["hz"] = HERO_HZ
    return c


def emodel(strat):
    from predict.train import load_entry
    return load_entry("entry_Cp" if strat == "Cp" else "entry_E") if strat in ("PE", "C", "Cp") else None


def closed_scenario(sc25: dict, cfg25: dict, strat: str, param, margin, hid: int) -> tuple[dict, dict]:
    """Closed-loop run at 25 Hz; returns (render scenario, run result)."""
    r = run(sc25, cfg25, strat, param=param, noisy=True, closed=True, record=True,
            driver=dict(kind="ideal", rt=cfg25["driver"]["ideal_reaction_s"]), emodel=emodel(strat), margin=margin)
    tr = r["closed"]["traj"]
    out = copy.deepcopy(sc25)
    fl = out["forklift"]
    hz = sc25["hz"]
    h = np.unwrap(np.asarray(tr["h"]))
    fl.update(x=np.round(tr["x"], 3).tolist(), y=np.round(tr["y"], 3).tolist(), heading=np.round(h, 4).tolist(),
              v=np.round(tr["v"], 3).tolist(), s=np.round(tr["s"], 3).tolist(),
              yaw_rate=np.round(np.gradient(h) * hz, 4).tolist())
    out["id"] = hid
    out["hero"] = dict(strategy=strat, source_id=sc25["source_id"], outcome=r.get("outcome"), closed_loop=True)
    # the system's own stop replaces the scripted emergency stop; keep the safety ending only if not prevented
    if r.get("outcome") == "prevented" or sc25["cls"] == "safe":
        out["render_stop"] = None
    else:
        # recompute the never-contact ending on the closed-loop trajectory
        from sim.sampler import _render_ending
        R = world.ROUTES[sc25["route"]]
        path = Path(R["wps"], sc25["params"]["radius"])
        t = np.asarray(sc25["t"])
        mot = dict(s=np.asarray(tr["s"]), v=np.asarray(tr["v"]))
        ppl = [dict(x=np.asarray(q["x"]), y=np.asarray(q["y"])) for q in sc25["people"]]
        out["render_stop"] = _render_ending(sc25["params"], cfg25, path, mot, tuple(fl["rect"]), ppl, fl["dir"], t,
                                            np.ones(len(t), bool), sc25["labels"]["t_event"])
    return out, r


def resim(sid: int, cfg25, overrides: dict | None = None) -> dict:
    sc = load_scenario(sid)
    prm = dict(sc["params"], **(overrides or {}))
    sc25 = build(prm, cfg25)
    sc25["source_id"] = sid
    sc25["id"] = sid
    sc25["split"] = sc["split"]
    return sc25


def best_cam(sc, t=None):
    act = next((pp for pp in sc["people"] if pp["role"] == "actor"), None)
    if act is None:
        return sc["base_cams"][0]
    i0 = 0 if t is None else int(t * sc["hz"])
    sl = slice(max(i0 - 2 * sc["hz"], 0), i0 + sc["hz"]) if t is not None else slice(None)
    return max(sc["base_cams"], key=lambda c: float(np.mean(np.asarray(pp_vis(act, c))[sl])))


def pp_vis(pp, c):
    return pp["vis"][c]


def early_outcomes(cfg, per_family=60):
    """Closed-loop (ideal driver) outcomes for B / P / C / A on candidate test scenarios, when the full Stage 7 run
    is not finished yet. Same runner, same operating points."""
    from eval.sweep import run_many
    op = json.loads(p("outputs/operating_points.json").read_text())
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    sel = []
    for fam in ("S1", "S3", "S4", "S5", "S7", "N6"):
        g = idx[(idx.split == "test") & (idx.family == fam) & (idx.id < 12000)]
        g = pd.concat([g[g.light == "bright"], g[g.light != "bright"]]).head(per_family)
        sel += g.id.tolist()
    combos = [(s, op["points"][s]["param"]) for s in ("A", "B", "P", "C") if s in op["points"]]
    df = run_many(sel, cfg, combos, noisy=True, closed=True, driver=dict(kind="ideal", rt=cfg["driver"]["ideal_reaction_s"]),
                  margin=op["margin_for_E"])
    df["driver"] = "ideal"
    df.to_parquet(p("data/hero/early_outcomes.parquet"))
    return df


def pick(cfg):
    if p("outputs/outcomes_test.parquet").exists():
        oc = pd.read_parquet(p("outputs/outcomes_test.parquet"))
    else:
        p("data/hero").mkdir(parents=True, exist_ok=True)
        oc = pd.read_parquet(p("data/hero/early_outcomes.parquet")) if p("data/hero/early_outcomes.parquet").exists() else early_outcomes(cfg)
    oc = oc[oc.driver == "ideal"]
    ev = oc.rename(columns={})  # lead from the closed-loop run's alarm onset (same open-loop alarm up to the reaction)
    if p("outputs/eval_test_noisy.parquet").exists():
        ev = pd.read_parquet(p("outputs/eval_test_noisy.parquet"))
    idx = pd.read_csv(p("data/scenarios/index.csv"))
    piv = oc.pivot_table(index="id", columns="strategy", values="outcome", aggfunc="first")
    lead = ev.pivot_table(index="id", columns="strategy", values="lead", aggfunc="first", dropna=False)

    class _L:                                   # safe lookup: missing lead -> 0
        def __init__(self, df):
            self.df = df

        @property
        def loc(self):
            df = self.df

            class _R:
                def __getitem__(self, i):
                    return df.loc[i] if i in df.index else pd.Series(dtype=float)
            return _R()
    lead = _L(lead)
    meta = idx.set_index("id")
    picks = {}

    def choose(fam, cond, key, reason, light="bright"):
        c = [i for i in piv.index if meta.loc[i, "family"] == fam and cond(i)]
        c_l = [i for i in c if meta.loc[i, "light"] == light] or c
        if not c_l:
            return None
        best = max(c_l, key=key)
        picks[reason[0]] = dict(id=int(best), why=reason[1])
        return best

    nz = lambda v: 0.0 if v is None or v != v else float(v)
    gain = lambda i: nz(lead.loc[i].get("C")) - nz(lead.loc[i].get("B"))
    choose("S5", lambda i: piv.loc[i].get("C") == "prevented" and piv.loc[i].get("B") != "prevented", gain,
           ("s5_pair", "S5 reversing out with a load, step-out from behind a stack: C prevented, B (fixed zone) not; largest lead gain"))
    choose("S7", lambda i: piv.loc[i].get("C") == "prevented" and piv.loc[i].get("P") != "prevented",
           lambda i: nz(meta.loc[i, "hidden_s"]),
           ("hidden", "S7 hidden worker: C (with V) prevented, P alone not; longest hidden time"))
    choose("S1", lambda i: piv.loc[i].get("C") == "prevented", lambda i: nz(lead.loc[i].get("C")),
           ("blind_corner", "S1 blind corner at a rack end: C prevented; earliest warning"))
    choose("S3", lambda i: piv.loc[i].get("C") == "prevented" and meta.loc[i, "loaded"] == 1, lambda i: nz(lead.loc[i].get("C")),
           ("tail", "S3 tail swing on a turn, loaded: C prevented"))
    choose("S4", lambda i: piv.loc[i].get("C") == "prevented", lambda i: meta.loc[i, "speed"],
           ("s4_pair", "S4 same pass empty vs loaded (re-simulated with load flipped): fastest prevented pass"))
    fails = [i for i in piv.index if meta.loc[i, "cls"] == "danger" and piv.loc[i].get("C") == "not_prevented"]
    if fails:
        f = max(fails, key=lambda i: nz(meta.loc[i, "hidden_s"]))
        picks["failure"] = dict(id=int(f), why="clearest failure: C not prevented, longest time hidden from every camera")
    n1 = [i for i in meta.index[(meta.family == "N1") & (meta.split == "test") & (meta.light == "bright")]]
    if n1:
        picks["n1_stop"] = dict(id=int(n1[0]), why="N1 forklift stopped, worker walks past: zone shrinks, no alarm")
    n6 = ev[(ev.family == "N6") & (ev.strategy == "C") & (ev.n_eps == 0)].id.values
    n6a = set(ev[(ev.family == "N6") & (ev.strategy == "A") & (ev.n_eps > 0)].id.values)
    n6 = [i for i in n6 if i in n6a and meta.loc[i, "light"] == "bright"]
    if n6:
        picks["n6_fence"] = dict(id=int(n6[0]), why="N6 worker far from the path inside the fenced area: fence slows, Headstart doesn't")
    return picks


def make():
    cfg = load_config()
    cfg25 = _cfg25(cfg)
    op = json.loads(p("outputs/operating_points.json").read_text())
    mE = op["margin_for_E"]
    P = lambda s: op["points"][s]["param"]
    picks = pick(cfg)
    shots = []
    k = 0

    def emit(name, sc25, strat, note, cam=None):
        nonlocal k
        hid = BASE_ID + k
        k += 1
        rs, r = closed_scenario(sc25, cfg25, strat, P(strat), mE, hid)
        cam = cam or best_cam(rs, rs["labels"]["t_event"])
        (p("data/scenarios") / f"scenario_{hid:05d}.json").write_text(json.dumps(to_jsonable(rs), separators=(",", ":")))
        shots.append(dict(shot=name, id=hid, source_id=int(sc25["source_id"]), strategy=strat, cam=cam,
                          outcome=r.get("outcome"), family=sc25["family"], note=note, n_frames=len(rs["t"]),
                          t_event=rs["labels"]["t_event"]))
        print(name, hid, strat, r.get("outcome"), cam, flush=True)

    for name, info in picks.items():
        sid = info["id"]
        try:
            sc25 = resim(sid, cfg25)
        except Reject as e:
            print("resim failed", name, sid, e)
            continue
        if name == "s5_pair":
            emit("s5_fixed", sc25, "B", info["why"])
            emit("s5_headstart", sc25, "C", info["why"], cam=shots[-1]["cam"])
        elif name == "s4_pair":
            for ld in (0, 1):
                try:
                    s2 = resim(sid, cfg25, dict(loaded=bool(ld)))
                    emit(f"s4_{'loaded' if ld else 'empty'}", s2, "C", info["why"])
                except Reject as e:
                    print("s4 variant failed", ld, e)
        elif name == "n6_fence":
            emit("n6_fence", sc25, "A", info["why"])
            emit("n6_headstart", sc25, "C", info["why"], cam=shots[-1]["cam"])
        elif name == "hidden":
            emit("hidden_PV", sc25, "C", info["why"])
        else:
            emit(name, sc25, "C", info["why"])
    # CONCEPT: the same loaded S4 pass with the zone projected onto the floor (polygons from the C run)
    src = next((sh for sh in shots if sh["shot"] == "s4_loaded"), None) or next((sh for sh in shots if sh["strategy"] == "C"), None)
    if src is not None:
        zj = export_zone_polygons(src["id"], cfg25, op)
        shots.append(dict(src, shot="projection", projection=True, zone_json=str(zj.relative_to(p("."))),
                          note="CONCEPT: zone projected onto the floor (not part of the measured system)"))
    write_json(p("data/hero/manifest.json"), dict(hz=HERO_HZ, picks=picks, shots=shots))
    print(json.dumps(shots, indent=1))


def export_zone_polygons(hid: int, cfg25, op) -> "Path":
    """Per-frame floor polygons of Headstart's zone along the rendered trajectory -> JSON for the projector."""
    from zone.physics import zone_polygon
    sc = load_scenario(hid)
    sc["id"] = hid
    r = run(sc, cfg25, "C", param=op["points"]["C"]["param"], noisy=True, record=True, emodel=emodel("C"),
            margin=op["margin_for_E"])
    frames = []
    for rec in r["record"]:
        z = rec["zone"]
        if z is None or z.get("kind") not in ("moving", "stopped"):
            frames.append([])
            continue
        poly = zone_polygon(z)
        geoms = getattr(poly, "geoms", [poly])
        frames.append([[[round(x, 3), round(y, 3)] for x, y in g.exterior.coords] for g in geoms if not g.is_empty])
    out = p(f"data/hero/zone_polygons_{hid}.json")
    write_json(out, dict(id=hid, hz=sc["hz"], note="world metres, floor z=0; Headstart (C) zone per frame", frames=frames))
    return out


def overlays(only=None, w=1920, h=1080, quick=False):
    from PIL import Image
    from viz.overlay import Overlay, compose_frame
    from zone.fixed import FixedZone
    cfg = load_config()
    cfg25 = _cfg25(cfg)
    op = json.loads(p("outputs/operating_points.json").read_text())
    man = json.loads(p("data/hero/manifest.json").read_text())
    for sh in man["shots"]:
        if only and sh["shot"] not in only:
            continue
        sc = load_scenario(sh["id"])
        sc["id"] = sh["id"]
        strat = sh["strategy"]
        # open-loop replay of the closed-loop trajectory = exactly what the system computed along the rendered path
        r = run(sc, cfg25, strat, param=op["points"][strat]["param"], noisy=True, record=True, emodel=emodel(strat),
                margin=op["margin_for_E"])
        cam = sc["cameras"][sh["cam"]]
        k1 = None
        meta_f = (p(sh["render_dir"]) if sh.get("render_dir") else (p(f"data/render_checks/hero/{sh['cam']}/{sh['id']:05d}_projection") if sh.get("projection") else p(f"data/renders/hero/{sh['cam']}/{sh['id']:05d}"))) / "meta.json"
        dist = None
        cam_f = meta_f.parent / "camera.json"
        if cam_f.exists():
            m = json.loads(cam_f.read_text())
            k1 = m.get("k1")
            if k1:
                K = np.asarray(cam["K"], float)
                sx = (w * 2) / cam["width_px"]
                fx, cx, cy = K[0, 0] * sx, K[0, 2] * sx, K[1, 2] * sx

                def dist(u, v, k1=k1, fx=fx, cx=cx, cy=cy):
                    x, y = (u - cx) / fx, (v - cy) / fx
                    r2 = x * x + y * y
                    return cx + fx * x * (1 + k1 * r2), cy + fx * y * (1 + k1 * r2)
        ov = Overlay(cam, (w, h), distort=dist, label="CONCEPT" if sh.get("projection") else "SIMULATED")
        out = p(f"data/hero/{sh['shot']}/overlay")
        out.mkdir(parents=True, exist_ok=True)
        fence = world.FENCES[sc["segment"]] if strat == "A" else None
        n = len(sc["t"]) if not quick else min(len(sc["t"]), 30)
        end_i, shown = None, None
        if sc["cls"] == "danger" and sc["labels"]["t_event"] is not None:
            ie = int(round(sc["labels"]["t_event"] * sc["hz"]))
            end_i = min(ie + int(0.6 * sc["hz"]), n - 1)
            # badge from the RENDERED trajectory: did the forklift (moving) come within the conflict distance?
            from sim.kinematics import signed_dist_rect
            fl = sc["forklift"]
            act = next(q for q in sc["people"] if q["role"] == "actor")
            d = signed_dist_rect(np.asarray(act["x"]), np.asarray(act["y"]), np.asarray(fl["x"]), np.asarray(fl["y"]),
                                 np.asarray(fl["heading"]), tuple(fl["rect"]))
            conf = (d <= cfg25["sim"]["conflict_m"]) & (np.asarray(fl["v"]) > cfg25["sim"]["moving_min_mps"])
            shown = "NOT PREVENTED" if conf.any() else "PREVENTED"
        for i in range(n):
            rec = r["record"][i]
            fz = FixedZone(cfg25).build(rec["st"]) if strat == "B" else None
            badge = None
            if end_i is not None and i >= end_i:
                badge = shown
            img = compose_frame(ov, sc, i, rec, rec["mode"], rec["cap"], rec["causes"], sc["t"][i], fence=fence,
                                fixed_zone=fz, end_badge=badge, cfg=cfg25, show_zone=strat not in ("A", "B"),
                                hud_extra={"A": "A · FIXED FENCE", "B": "B · FIXED-SIZE ZONE"}.get(strat, "HEADSTART"))
            img.save(out / f"{i:05d}.png", compress_level=1)
        print("overlay", sh["shot"], n, "frames", flush=True)
        # preview: composite over the render if it exists
        rdir = (p(sh["render_dir"]) if sh.get("render_dir") else (p(f"data/render_checks/hero/{sh['cam']}/{sh['id']:05d}_projection") if sh.get("projection") else p(f"data/renders/hero/{sh['cam']}/{sh['id']:05d}")))
        rgb = sorted((rdir / "rgb").glob("*.jpg")) if (rdir / "rgb").exists() else []
        if rgb:
            prev = p(f"data/hero/{sh['shot']}/preview.mp4")
            subprocess.run(
                f"ffmpeg -y -loglevel error -framerate {HERO_HZ} -pattern_type glob -i '{rdir}/rgb/*.jpg' "
                f"-framerate {HERO_HZ} -i '{out}/%05d.png' -filter_complex "
                f"\"[0:v]scale={w}:{h}:flags=lanczos[b];[b][1:v]overlay=0:0:shortest=1,format=yuv420p\" "
                f"-c:v libx264 -preset veryfast -crf 20 -movflags +faststart '{prev}'", shell=True, check=False)





def replay(shot_name="s5_headstart", w=960, h=540):
    """Pages replay: one rendered hero shot with three overlays (fixed fence / physics zone / Headstart), each computed
    open-loop on the trajectory that was rendered (the Headstart closed-loop run)."""
    from PIL import Image
    from viz.overlay import Overlay, compose_frame
    cfg25 = _cfg25(load_config())
    op = json.loads(p("outputs/operating_points.json").read_text())
    man = json.loads(p("data/hero/manifest.json").read_text())
    sh = next((s for s in man["shots"] if s["shot"] == shot_name), None) or man["shots"][0]
    sc = load_scenario(sh["id"])
    sc["id"] = sh["id"]
    rdir = (p(sh["render_dir"]) if sh.get("render_dir") else p(f"data/renders/hero/{sh['cam']}/{sh['id']:05d}")) / "rgb"
    jpgs = sorted(rdir.glob("*.jpg"))
    if not jpgs:
        print("no render for", sh)
        return
    variants = [("fixed fence", "A"), ("physics zone", "P"), ("Headstart", "C")]
    n = min(len(jpgs), len(sc["t"]))
    step = 2                          # 12.5 fps is enough for a scrubber
    idx = list(range(0, n, step))
    for name, s in variants:
        r = run(sc, cfg25, s, param=op["points"][s]["param"], noisy=True, record=True, emodel=emodel(s),
                margin=op["margin_for_E"] if s == "C" else None)
        ov = Overlay(sc["cameras"][sh["cam"]], (w, h), label="SIMULATED")
        d = p(f"docs/media/replay/{name}")
        d.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(idx):
            rec = r["record"][i]
            bg = Image.open(jpgs[i]).convert("RGBA").resize((w, h))
            bg.alpha_composite(compose_frame(ov, sc, i, rec, rec["mode"], rec["cap"], rec["causes"], sc["t"][i],
                                             fence=world.FENCES[sc["segment"]] if s == "A" else None, cfg=cfg25,
                                             show_zone=s != "A", hud_extra={"A": "A · FIXED FENCE", "P": "P · PHYSICS ZONE"}.get(s, "HEADSTART")))
            bg.convert("RGB").save(d / f"{k:05d}.jpg", quality=84)
    write_json(p("docs/media/replay/variants.json"), dict(n=len(idx), variants=[v for v, _ in variants], shot=sh))
    print("replay", len(idx), "frames x", len(variants))



def stills():
    """Title still (deck), CONCEPT cab displays (SLOW / STOP), README GIF — composited from hero renders + overlays."""
    from PIL import Image
    from viz.cab import cab_display
    man = json.loads(p("data/hero/manifest.json").read_text())
    shots = {s["shot"]: s for s in man["shots"]}

    def frame(name, t_rel=-1.0, i=None):
        sh = shots.get(name)
        if not sh:
            return None, None
        rdir = p(sh["render_dir"]) if sh.get("render_dir") else p(f"data/renders/hero/{sh['cam']}/{sh['id']:05d}")
        rgb = sorted((rdir / "rgb").glob("*.jpg"))
        ov = sorted(p(f"data/hero/{name}/overlay").glob("*.png"))
        if not rgb or not ov:
            return None, None
        if i is None:
            te = sh.get("t_event") or (len(rgb) / HERO_HZ / 2)
            i = int((te + t_rel) * HERO_HZ)
        i = max(0, min(i, len(rgb) - 1, len(ov) - 1))
        im = Image.open(rgb[i]).convert("RGBA").resize((1920, 1080), Image.LANCZOS)
        im.alpha_composite(Image.open(ov[i]).convert("RGBA"))
        return im.convert("RGB"), sh
    p("deck/visuals").mkdir(parents=True, exist_ok=True)
    for name in ("s4_loaded", "tail", "s5_headstart", "hidden_PV"):
        im, sh = frame(name, -1.2)
        if im is not None:
            im.save(p("deck/visuals/hero_still.png"))
            break
    # pick frames where the system's own output was SLOW / STOP (recomputed on the rendered trajectory)
    cfg25 = _cfg25(load_config())
    op = json.loads(p("outputs/operating_points.json").read_text())
    for mode, name in (("SLOW", "hidden_PV"), ("STOP", "s5_headstart")):
        sh = shots.get(name)
        if not sh:
            continue
        sc = load_scenario(sh["id"])
        sc["id"] = sh["id"]
        r = run(sc, cfg25, sh["strategy"], param=op["points"][sh["strategy"]]["param"], noisy=True, record=True,
                emodel=emodel(sh["strategy"]), margin=op["margin_for_E"])
        idx_m = [i for i, rec in enumerate(r["record"]) if rec["mode"] == mode]
        if not idx_m:
            continue
        i = idx_m[min(len(idx_m) - 1, int(0.4 * HERO_HZ))]
        im, _ = frame(name, i=i)
        if im is not None:
            st = r["record"][i]["st"]
            cab_display(im, mode, speed_kmh=st["v"] * 3.6,
                        cap_kmh=(r["record"][i]["cap"] * 3.6 if mode == "SLOW" and np.isfinite(r["record"][i]["cap"]) else None)
                        ).save(p(f"outputs/cab_{mode.lower()}.png"))
    # README GIF: 10 s of the loaded pass (or the first hero shot), 640 px, 10 fps
    for name in ("s4_loaded", "s5_headstart", "tail"):
        sh = shots.get(name)
        if not sh:
            continue
        frames = []
        te = sh.get("t_event") or 6.0
        i0 = max(0, int((te - 8.0) * HERO_HZ))
        for i in range(i0, i0 + 10 * HERO_HZ, HERO_HZ // 10):
            im, _ = frame(name, i=i)
            if im is None:
                break
            frames.append(im.resize((640, 360), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=128))
        if len(frames) > 10:
            p("docs/media").mkdir(parents=True, exist_ok=True)
            frames[0].save(p("docs/media/readme_zone.gif"), save_all=True, append_images=frames[1:], duration=100, loop=0,
                           optimize=True)
            break
    print("stills done")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    if a.make:
        make()
    if a.overlays:
        overlays(a.only.split(",") if a.only else None, quick=a.quick)
    if a.replay:
        replay()
    if a.stills:
        stills()
