"""CHECKPOINT 2 visuals.

    python tools/contact_sheet.py            -> outputs/contact_sheet.png (12 variants), outputs/realism_compare.png

12 variants from both segments: AISLE (cam_A, cam_X) and DOCK (cam_D), lights bright/dim/backlight, hivis/dark
clothing, loaded/empty forklift. Each tile is a single dataset-preset frame (CCTV look applied) at a moment where
the actor and the forklift are in view of that camera (simulator visibility). realism_compare puts three of our
stills next to real warehouse / dock CCTV stills from refs/ (labelled placeholders if refs/ is empty).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.render_queue import render_clip, scen_path  # noqa: E402
from tools.select_render_set import _in_view  # noqa: E402

FONT = ROOT / "assets" / "fonts" / "Inter-SemiBold.ttf"
FONT_R = ROOT / "assets" / "fonts" / "Inter-Regular.ttf"
NAVY = (13, 21, 34)

VARIANTS = [  # (segment, cam, light, clothing, loaded)
    ("AISLE", "cam_A", "bright", "hivis", 1), ("AISLE", "cam_A", "dim", "dark", 0),
    ("AISLE", "cam_A", "backlight", "hivis", 0), ("AISLE", "cam_X", "bright", "dark", 1),
    ("AISLE", "cam_X", "dim", "hivis", 1), ("AISLE", "cam_X", "backlight", "dark", 0),
    ("DOCK", "cam_D", "bright", "hivis", 0), ("DOCK", "cam_D", "bright", "dark", 1),
    ("DOCK", "cam_D", "dim", "hivis", 1), ("DOCK", "cam_D", "dim", "dark", 0),
    ("DOCK", "cam_D", "backlight", "hivis", 1), ("DOCK", "cam_D", "backlight", "dark", 0),
]


def font(p, s):
    try:
        return ImageFont.truetype(str(p), s)
    except Exception:
        return ImageFont.load_default()


def pick(seg, cam, loaded, used, rows):
    for r in rows:
        if r["segment"] != seg or int(r["loaded"]) != loaded or int(r["id"]) in used:
            continue
        sc = json.loads(scen_path(int(r["id"])).read_text())
        act = [p for p in sc["people"] if p["role"] == "actor"]
        if not act:
            continue
        T = len(sc["t"])
        fl = sc["forklift"]
        fk = _in_view(sc["cameras"][cam], np.stack([fl["x"], fl["y"], np.full(T, 1.0)], 1))
        vis = np.asarray(act[0]["vis"].get(cam, np.zeros(T)), float) >= 0.99
        ok = np.flatnonzero(fk & vis & (np.asarray(fl["v"]) > 0.3))
        if len(ok) >= 3:
            used.add(int(r["id"]))
            return int(r["id"]), float(sc["t"][ok[len(ok) // 2]])
    return None, None


def label(img, txt, sub=""):
    d = ImageDraw.Draw(img, "RGBA")
    f = font(FONT, 20)
    w = d.textlength(txt, font=f) + 20
    d.rounded_rectangle([8, 8, 8 + w, 40], 6, fill=(*NAVY, 210))
    d.text((18, 12), txt, font=f, fill=(238, 242, 247))
    if sub:
        f2 = font(FONT_R, 15)
        w2 = d.textlength(sub, font=f2) + 14
        d.rounded_rectangle([8, img.height - 30, 8 + w2, img.height - 6], 5, fill=(*NAVY, 190))
        d.text((15, img.height - 28), sub, font=f2, fill=(220, 226, 235))
    return img


def sheet(tiles, cols, title, subtitle, out, tile_w=640):
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tile_w, int(tile_w * 9 / 16)
    pad, top = 10, 92
    W = cols * tw + (cols + 1) * pad
    H = top + rows * th + (rows + 1) * pad + 34
    can = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(can)
    d.text((pad + 4, 16), title, font=font(FONT, 32), fill=(238, 242, 247))
    d.text((pad + 4, 58), subtitle, font=font(FONT_R, 17), fill=(160, 176, 198))
    for k, im in enumerate(tiles):
        r, c = divmod(k, cols)
        can.paste(im.resize((tw, th), Image.LANCZOS), (pad + c * (tw + pad), top + pad + r * (th + pad)))
    d.text((pad + 4, H - 30), "SIMULATED - Blender 5.2 EEVEE renders + CCTV post-process. Ground truth comes from "
           "the scenario JSON, never from these images.", font=font(FONT_R, 16), fill=(160, 176, 198))
    out.parent.mkdir(parents=True, exist_ok=True)
    can.save(out)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dataset")
    a = ap.parse_args()
    with open(ROOT / "data" / "scenarios" / "index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["cls"] == "danger"] + \
               [r for r in csv.DictReader(open(ROOT / "data" / "scenarios" / "index.csv")) if r["cls"] == "safe"]
    used: set = set()
    tiles, info = [], []
    for k, (seg, cam, light, cloth, loaded) in enumerate(VARIANTS):
        sid, t = pick(seg, cam, loaded, used, rows)
        if sid is None:
            continue
        d = render_clip(sid, a.preset, cam, {"light": light, "clothing": cloth}, t0=t, t1=t, tag=f"cs{k:02d}")
        m = json.loads((d / "meta.json").read_text())
        im = Image.open(d / "rgb" / "000000.jpg").convert("RGB")
        tiles.append(label(im, f"{seg} · {cam} · {light}",
                           f"#{sid} {m['family']} · {cloth} · {'loaded' if loaded else 'empty'} · t={t:.1f}s"))
        info.append({"variant": k, "scenario": sid, "t": t, "cam": cam, "light": light, "clothing": cloth,
                     "loaded": loaded, "dir": str(d.relative_to(ROOT)), "timing": m["timing"]})
    sheet(tiles, 4, "Headstart - simulated warehouse CCTV (12 variants)",
          "AISLE cameras cam_A / cam_X and DOCK camera cam_D · lights bright / dim (night shift) / backlight "
          "(dock-door daylight) · hi-vis or dark workwear · loaded or empty forklift",
          ROOT / "outputs" / "contact_sheet.png", tile_w=560)
    (ROOT / "outputs" / "contact_sheet.json").write_text(json.dumps(info, indent=1))
    # realism comparison
    want = [("cam_A", "bright"), ("cam_D", "dim"), ("cam_X", "backlight")]
    ours = []
    for cam, light in want:
        k = next((i for i, x in enumerate(info) if x["cam"] == cam and x["light"] == light), None)
        if k is not None:
            ours.append(tiles[k].copy())
    refs = sorted(p for p in (ROOT / "refs").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:3]
    ref_tiles = []
    for i in range(3):
        if i < len(refs):
            ref_tiles.append(label(Image.open(refs[i]).convert("RGB").resize((960, 540)), f"REAL reference {i + 1}",
                                   refs[i].name))
        else:
            ph = Image.new("RGB", (960, 540), (30, 42, 62))
            dd = ImageDraw.Draw(ph)
            f = font(FONT, 34)
            msg = "team adds reference still"
            dd.text(((960 - dd.textlength(msg, font=f)) / 2, 245), msg, font=f, fill=(170, 186, 206))
            ref_tiles.append(label(ph, f"REAL reference {i + 1} (placeholder)",
                                   "drop a real warehouse / dock CCTV still into refs/ and re-run"))
    sheet(ours + ref_tiles, 3, "Realism check - simulated vs real CCTV",
          "Top: our renders (SIMULATED). Bottom: real warehouse / dock CCTV stills from refs/ (never used for "
          "training).", ROOT / "outputs" / "realism_compare.png")


if __name__ == "__main__":
    main()
