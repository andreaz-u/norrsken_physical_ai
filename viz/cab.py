"""CONCEPT cab display: what the forklift operator sees on a small screen in the cab — the overlay view, the
FULL / SLOW / STOP badge and the amber / red alert light (with the beep pattern written under it).

    python -m viz.cab --frame <overlay_composite.jpg> --mode SLOW --out outputs/cab_slow.png
"""
from __future__ import annotations

import argparse

from PIL import Image, ImageDraw, ImageFilter

from viz.style import C, hex_rgb, pil_font

MODE_COL = {"FULL": C["teal"], "SLOW": C["amber"], "STOP": C["red"]}
MODE_TXT = {"FULL": ("FULL SPEED", "path clear"), "SLOW": ("SLOW", "someone entering or a blind spot ahead"),
            "STOP": ("STOP", "someone in the zone")}
BEEP = {"FULL": "silent", "SLOW": "amber light · short beep", "STOP": "red light · continuous beep"}


def cab_display(frame: Image.Image | None, mode: str, size=(1920, 1080), speed_kmh: float | None = None,
                cap_kmh: float | None = None, label: str = "CONCEPT · cab display (simulated view)") -> Image.Image:
    W, H = size
    img = Image.new("RGB", size, hex_rgb(C["ink"]))
    d = ImageDraw.Draw(img)
    # device body
    bx0, by0, bx1, by1 = int(W * 0.07), int(H * 0.12), int(W * 0.93), int(H * 0.86)
    sh = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([bx0 + 10, by0 + 18, bx1 + 10, by1 + 18], radius=46, fill=(0, 0, 0, 150))
    img.paste(sh.filter(ImageFilter.GaussianBlur(18)), (0, 0), sh.filter(ImageFilter.GaussianBlur(18)))
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=46, fill=(22, 26, 32), outline=(60, 66, 78), width=4)
    # screen
    sx0, sy0 = bx0 + 36, by0 + 36
    sx1, sy1 = bx1 - int(W * 0.24), by1 - 36
    d.rounded_rectangle([sx0, sy0, sx1, sy1], radius=16, fill=(5, 8, 12))
    if frame is not None:
        f = frame.convert("RGB")
        sw, shh = sx1 - sx0 - 8, sy1 - sy0 - 8
        r = min(sw / f.width, shh / f.height)
        f = f.resize((int(f.width * r), int(f.height * r)), Image.LANCZOS)
        img.paste(f, (sx0 + 4 + (sw - f.width) // 2, sy0 + 4 + (shh - f.height) // 2))
    # side panel: alert light + badge
    px0, px1 = sx1 + 30, bx1 - 30
    col = MODE_COL[mode]
    cx, cy, rad = (px0 + px1) // 2, sy0 + 120, 78
    if mode != "FULL":
        glow = Image.new("RGBA", size, (0, 0, 0, 0))
        ImageDraw.Draw(glow).ellipse([cx - rad * 2, cy - rad * 2, cx + rad * 2, cy + rad * 2], fill=hex_rgb(col, 140))
        glow = glow.filter(ImageFilter.GaussianBlur(40))
        img.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=hex_rgb(col) if mode != "FULL" else (40, 46, 56),
              outline=(80, 88, 100), width=6)
    d.text((cx, cy + rad + 30), BEEP[mode], font=pil_font("inter_med", 26), fill=hex_rgb(C["muted"]), anchor="mt")
    t1, t2 = MODE_TXT[mode]
    by = cy + rad + 110
    d.rounded_rectangle([px0, by, px1, by + 150], radius=18, fill=hex_rgb(col))
    d.text(((px0 + px1) // 2, by + 75), t1, font=pil_font("oswald", 84 if len(t1) < 6 else 58), fill=hex_rgb(C["ink"]), anchor="mm")
    d.text(((px0 + px1) // 2, by + 180), t2, font=pil_font("inter_semi", 26), fill=hex_rgb(C["paper"]), anchor="mt")
    if speed_kmh is not None:
        s = f"{speed_kmh:.0f} km/h" + (f" → {cap_kmh:.0f}" if cap_kmh is not None and mode == "SLOW" else "")
        d.text(((px0 + px1) // 2, by + 250), s, font=pil_font("mono_bold", 44), fill=hex_rgb(C["paper"]), anchor="mt")
    # labels
    d.text((W // 2, int(H * 0.05)), "HEADSTART · operator display", font=pil_font("oswald_med", 44), fill=hex_rgb(C["paper"]), anchor="mm")
    d.rounded_rectangle([W // 2 - 330, int(H * 0.905), W // 2 + 330, int(H * 0.955)], radius=10, fill=hex_rgb(C["amber"]))
    d.text((W // 2, int(H * 0.93)), label, font=pil_font("inter_bold", 24), fill=hex_rgb(C["ink"]), anchor="mm")
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default=None)
    ap.add_argument("--mode", default="SLOW")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fr = Image.open(a.frame) if a.frame else None
    cab_display(fr, a.mode, speed_kmh=a.speed, cap_kmh=a.cap).save(a.out)
