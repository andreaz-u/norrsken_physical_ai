"""Operator overlay ("read at a glance"): the live zone on the floor, unseen part hatched, people chips, forklift
chip, FULL / SLOW / STOP badge, HUD with camera name, ticking timestamp and the SIMULATED / REAL badge.

Drawn at 2x supersampling with PIL and returned as an RGBA image at the output size, so it can be composited over
the clean render (or used as a transparent PNG sequence in the Blender timeline).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from sim.kinematics import project, rect_corners
from viz.style import C, hex_rgb, pil_font

T0 = datetime(2026, 12, 4, 2, 14, 7)
MODE_COL = {"FULL": C["teal"], "SLOW": C["amber"], "STOP": C["red"]}


def lerp(c1, c2, t):
    a, b = hex_rgb(c1), hex_rgb(c2)
    return tuple(int(round(a[k] + (b[k] - a[k]) * t)) for k in range(3))


class Overlay:
    def __init__(self, cam: dict, out_wh=(1920, 1080), ss: int = 2, distort=None, label: str = "SIMULATED",
                 cam_label: str | None = None):
        self.W, self.H = out_wh
        self.ss = ss
        sx = self.W / cam["width_px"]
        K = np.asarray(cam["K"], float).copy()
        K[0] *= sx * ss
        K[1] *= sx * ss
        self.K, self.R, self.Cc = K, np.asarray(cam["R_world_to_cam"], float), np.asarray(cam["pos"], float)
        self.distort = distort          # optional f(u, v) -> (u, v) in supersampled pixels
        self.label = label
        self.cam_label = cam_label or cam.get("name", "cam").replace("cam_", "CAM-").upper()

    # ------------------------------------------------------------------ geometry
    def px(self, X, Y, Z=0.0):
        X, Y = np.atleast_1d(np.asarray(X, float)), np.atleast_1d(np.asarray(Y, float))
        P = np.stack([X, Y, np.broadcast_to(np.asarray(Z, float), X.shape)], -1)
        u, v, z = project(self.K, self.R, self.Cc, P)
        if self.distort is not None:
            u, v = self.distort(u, v)
        return u, v, z

    def poly(self, pts, dens=6):
        """World floor polygon (N,2) -> pixel polygon (densified so lens distortion bends edges)."""
        pts = np.asarray(pts, float)
        seg = []
        for a, b in zip(pts, np.roll(pts, -1, 0)):
            for t in np.linspace(0, 1, dens, endpoint=False):
                seg.append(a + (b - a) * t)
        seg = np.asarray(seg)
        u, v, z = self.px(seg[:, 0], seg[:, 1])
        if (z < 0.3).any():
            return None
        return list(zip(u.tolist(), v.tolist()))

    # ------------------------------------------------------------------ pieces
    def _zone_layers(self, zone, loaded_extra=0.0, hatched_from=None):
        S = (self.W * self.ss, self.H * self.ss)
        col = Image.new("RGB", S, (0, 0, 0))
        mask = Image.new("L", S, 0)
        hmask = Image.new("L", S, 0)
        dc, dm, dh = ImageDraw.Draw(col), ImageDraw.Draw(mask), ImageDraw.Draw(hmask)
        xs, ys, hds, d = zone["xs"], zone["ys"], zone["hds"], zone["d"]
        L = max(float(d[-1]), 1e-6)
        order = range(len(xs) - 1, -1, -1)
        for k in order:
            c = rect_corners(xs[k], ys[k], hds[k], zone["rect"])
            pg = self.poly(c)
            if pg is None:
                continue
            t = float(d[k] / L) if L > 0 else 0.0
            dc.polygon(pg, fill=lerp(C["red"], C["amber"], min(t * 1.15, 1.0)))
            dm.polygon(pg, fill=255)
            if hatched_from is not None and d[k] >= hatched_from:
                dh.polygon(pg, fill=255)
        return col, mask, hmask

    def zone(self, base: Image.Image, zone: dict, alpha=0.42, hatched_from=None, label_tip=None, loaded_extra=None,
             ticks=True):
        col, mask, hmask = self._zone_layers(zone, hatched_from=hatched_from)
        soft = mask.filter(ImageFilter.GaussianBlur(3 * self.ss))
        a = soft.point(lambda v: int(v * alpha))
        layer = Image.merge("RGBA", (*col.split(), a))
        base.alpha_composite(layer)
        # edge line
        edge = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))
        el = Image.new("RGBA", base.size, hex_rgb(C["amber"], 0))
        el.putalpha(edge.point(lambda v: 200 if v > 40 else 0))
        base.alpha_composite(el)
        if hatched_from is not None:
            self._hatch(base, hmask)
        dr = ImageDraw.Draw(base)
        xs, ys, hds, d = zone["xs"], zone["ys"], zone["hds"], zone["d"]
        rect = zone["rect"]
        lead_x = rect[1] if zone.get("dir", 1) > 0 else rect[0]
        if ticks and len(d) > 4:
            for m in range(1, int(d[-1]) + 1):
                k = int(np.argmin(np.abs(d - m)))
                c = math.cos(hds[k]); s = math.sin(hds[k])
                cx, cy = xs[k] + c * lead_x, ys[k] + s * lead_x
                hw = rect[2] * 0.45
                a1 = (cx - s * hw, cy + c * hw)
                a2 = (cx + s * hw, cy - c * hw)
                u, v, z = self.px([a1[0], a2[0]], [a1[1], a2[1]])
                if (z > 0.3).all():
                    dr.line([(u[0], v[0]), (u[1], v[1])], fill=hex_rgb(C["paper"], 150), width=2 * self.ss)
        if label_tip:
            k = len(xs) - 1
            c, s = math.cos(hds[k]), math.sin(hds[k])
            u, v, z = self.px(xs[k] + c * lead_x, ys[k] + s * lead_x)
            if z[0] > 0.3:
                self.chip(base, u[0], v[0] - 18 * self.ss, label_tip, C["ink"], C["paper"], size=15, anchor="mb", alpha=215)
        return base

    def _hatch(self, base, hmask):
        S = base.size
        h = Image.new("L", S, 0)
        dh = ImageDraw.Draw(h)
        step = 14 * self.ss
        for x0 in range(-S[1], S[0], step):
            dh.line([(x0, S[1]), (x0 + S[1], 0)], fill=255, width=3 * self.ss)
        from PIL import ImageChops
        m = ImageChops.multiply(h, hmask)
        g = Image.new("RGBA", S, hex_rgb("#C9D1DC", 0))
        g.putalpha(m.point(lambda v: int(v * 0.85)))
        # darken the unseen part a little so the hatching reads
        dk = Image.new("RGBA", S, (40, 48, 60, 0))
        dk.putalpha(hmask.point(lambda v: int(v * 0.35)))
        base.alpha_composite(dk)
        base.alpha_composite(g)

    def dashed_poly(self, base, pts_world, color, width=3, dash=14, label=None, alpha=230):
        pg = self.poly(pts_world, dens=24)
        if pg is None:
            return
        dr = ImageDraw.Draw(base)
        pg = pg + [pg[0]]
        acc = 0.0
        on = True
        for (x1, y1), (x2, y2) in zip(pg[:-1], pg[1:]):
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1e-6:
                continue
            t = 0.0
            while t < L:
                seg = min(dash * self.ss - acc, L - t)
                if on:
                    a = (x1 + (x2 - x1) * t / L, y1 + (y2 - y1) * t / L)
                    b = (x1 + (x2 - x1) * (t + seg) / L, y1 + (y2 - y1) * (t + seg) / L)
                    dr.line([a, b], fill=hex_rgb(color, alpha), width=width * self.ss)
                t += seg
                acc += seg
                if acc >= dash * self.ss - 1e-6:
                    acc, on = 0.0, not on
        if label:
            xs = [q[0] for q in pg]; ys = [q[1] for q in pg]
            self.chip(base, min(xs) + 10 * self.ss, min(ys) + 6 * self.ss, label, C["ink"], color, size=13, anchor="la", alpha=200)

    def chip(self, base, x, y, text, bg, fg, size=16, anchor="mb", alpha=230, font="inter_semi", pad=(10, 5), border=None):
        dr = ImageDraw.Draw(base)
        f = pil_font(font, size * self.ss)
        bb = dr.textbbox((0, 0), text, font=f)
        w, h = bb[2] - bb[0] + 2 * pad[0] * self.ss, bb[3] - bb[1] + 2 * pad[1] * self.ss
        if anchor == "mb":
            x0, y0 = x - w / 2, y - h
        elif anchor == "mt":
            x0, y0 = x - w / 2, y
        elif anchor == "la":
            x0, y0 = x, y
        elif anchor == "ra":
            x0, y0 = x - w, y
        else:
            x0, y0 = x, y
        dr.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=6 * self.ss, fill=hex_rgb(bg, alpha),
                             outline=hex_rgb(border, 255) if border else None, width=2 * self.ss if border else 0)
        dr.text((x0 + pad[0] * self.ss - bb[0], y0 + pad[1] * self.ss - bb[1]), text, font=f, fill=hex_rgb(fg, 255))
        return (x0, y0, x0 + w, y0 + h)

    def person(self, base, x, y, status, why=None, future=None, height=1.75):
        col = {"IN ZONE": C["red"], "ENTERING": C["amber"], "SAFE": C["paper"]}[status]
        u, v, z = self.px([x, x], [y, y], [0.0, height])
        if (z < 0.3).any():
            return
        uf, vf, ut, vt = u[0], v[0], u[1], v[1]
        hgt = max(vf - vt, 8 * self.ss)
        w = hgt * 0.36
        glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
        dg = ImageDraw.Draw(glow)
        dg.rounded_rectangle([uf - w / 2, vt - 4 * self.ss, uf + w / 2, vf + 3 * self.ss], radius=w / 2,
                             outline=hex_rgb(col, 255), width=(4 if status != "SAFE" else 2) * self.ss)
        if status != "SAFE":
            glow = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(5 * self.ss)), glow)
        base.alpha_composite(glow)
        # feet ring on the floor
        ring = [(x + 0.4 * math.cos(a), y + 0.4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        pg = self.poly(ring, dens=1)
        if pg:
            ImageDraw.Draw(base).polygon(pg, outline=hex_rgb(col, 220), width=2 * self.ss)
        if future is not None and status == "ENTERING":
            dr = ImageDraw.Draw(base)
            for k, (fx, fy) in enumerate(future):
                fu, fv, fz = self.px(fx, fy)
                if fz[0] > 0.3:
                    r = (5 - k * 0.6) * self.ss
                    dr.ellipse([fu[0] - r, fv[0] - r, fu[0] + r, fv[0] + r], fill=hex_rgb(C["amber"], 220 - 30 * k))
        if status != "SAFE":
            bb = self.chip(base, uf, vt - 10 * self.ss, status, col, C["ink"], size=17, font="inter_bold")
            if why:
                self.chip(base, uf, bb[1] - 4 * self.ss, why, C["ink"], col, size=13, alpha=215)

    def forklift_chip(self, base, st, x, y):
        u, v, z = self.px(x, y, 2.5)
        if z[0] < 0.3:
            return
        kmh = st["v"] * 3.6
        txt = f"{kmh:4.1f} km/h · {'FWD' if st['dir'] > 0 else 'REV'} · {'LOADED' if st['loaded'] else 'EMPTY'}"
        self.chip(base, u[0], v[0], txt, C["ink"], C["paper"], size=15, font="mono", alpha=215)

    def mode_badge(self, base, mode, cap=None, cause=None):
        ss = self.ss
        x1, y0 = self.W * ss - 28 * ss, 26 * ss
        f = pil_font("oswald", 54 * ss)
        dr = ImageDraw.Draw(base)
        txt = mode
        bb = dr.textbbox((0, 0), txt, font=f)
        w = max(bb[2] - bb[0] + 48 * ss, 230 * ss)
        h = bb[3] - bb[1] + 30 * ss
        x0 = x1 - w
        col = MODE_COL[mode]
        dr.rounded_rectangle([x0, y0, x1, y0 + h], radius=12 * ss, fill=hex_rgb(col, 240))
        dr.text((x0 + (w - (bb[2] - bb[0])) / 2 - bb[0], y0 + 15 * ss - bb[1]), txt, font=f, fill=hex_rgb(C["ink"]))
        sub = {"FULL": "path clear", "SLOW": "slow down", "STOP": "stop"}[mode]
        if mode == "SLOW" and cap is not None and np.isfinite(cap):
            sub = f"slow to {cap * 3.6:.0f} km/h"
        if cause:
            sub += f" · {cause}"
        self.chip(base, x1, y0 + h + 8 * ss, sub, C["ink"], col, size=16, anchor="ra", alpha=220)

    def hud(self, base, t, extra=None):
        ss = self.ss
        ts = (T0 + timedelta(seconds=float(t))).strftime("%Y-%m-%d %H:%M:%S.") + f"{int((t % 1) * 10)}"
        bb = self.chip(base, 24 * ss, 24 * ss, f"{self.cam_label}  {ts}", C["ink"], C["paper"], size=16, anchor="la",
                       font="mono", alpha=200)
        col = C["amber"] if self.label.startswith("SIM") else (C["teal"] if self.label == "REAL" else C["muted"])
        bb2 = self.chip(base, 24 * ss, bb[3] + 8 * ss, self.label, col, C["ink"], size=15, anchor="la", font="inter_bold")
        if extra:
            self.chip(base, 24 * ss, bb2[3] + 8 * ss, extra, C["ink"], C["muted"], size=14, anchor="la", alpha=190)

    def end_badge(self, base, text, good=True):
        ss = self.ss
        col = C["teal"] if good else C["red"]
        f = pil_font("oswald", 64 * ss)
        dr = ImageDraw.Draw(base)
        bb = dr.textbbox((0, 0), text, font=f)
        w, h = bb[2] - bb[0] + 60 * ss, bb[3] - bb[1] + 36 * ss
        x0, y0 = (self.W * ss - w) / 2, self.H * ss * 0.40
        dr.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=14 * ss, fill=hex_rgb(C["ink"], 225),
                             outline=hex_rgb(col), width=4 * ss)
        dr.text((x0 + 30 * ss - bb[0], y0 + 18 * ss - bb[1]), text, font=f, fill=hex_rgb(col))

    def new(self):
        return Image.new("RGBA", (self.W * self.ss, self.H * self.ss), (0, 0, 0, 0))

    def finish(self, img):
        return img.resize((self.W, self.H), Image.LANCZOS)


def status_of(rec: dict, causes: list) -> dict:
    """tid -> status from the controller's causes at this frame."""
    out = {}
    for kind, tid in causes:
        if kind in ("inside", "fence_stop"):
            out[tid] = "IN ZONE"
        elif kind in ("entering", "fence_slow") and out.get(tid) != "IN ZONE":
            out[tid] = "ENTERING"
    return out


def compose_frame(ov: Overlay, sc: dict, i: int, rec: dict, mode: str, cap: float, causes: list, t: float,
                  fence=None, fixed_zone=None, why: dict | None = None, end_badge=None, show_zone=True,
                  hud_extra=None, cfg=None) -> Image.Image:
    img = ov.new()
    st = rec["st"]
    z = rec.get("zone")
    if fence:
        for r in fence:
            ov.dashed_poly(img, [(r["xmin"], r["ymin"]), (r["xmax"], r["ymin"]), (r["xmax"], r["ymax"]), (r["xmin"], r["ymax"])],
                           C["teal"], label="FIXED FENCE")
    if fixed_zone is not None:
        c = rect_corners(fixed_zone["xs"][0], fixed_zone["ys"][0], fixed_zone["hds"][0], fixed_zone["rect"])
        ov.dashed_poly(img, c, C["teal"], label="FIXED ZONE")
    if show_zone and z is not None and z.get("kind") in ("moving", "stopped", "fixed"):
        ve = rec.get("v_eval") or {}
        hf = ve.get("hatched_from") if ve.get("slow") or ve.get("unseen_in_zone") else None
        tip = None
        if z.get("kind") == "moving" and cfg is not None:
            from zone.physics import PhysicsZone
            Pz = PhysicsZone(cfg)
            sd = Pz.length(st["v"], bool(st["loaded"])) - Pz.margin
            tip = f"stopping distance {sd:.1f} m"
            if st["loaded"]:
                extra = Pz.length(st["v"], True) - Pz.length(st["v"], False)
                tip += f" · LOADED +{extra:.1f} m"
        zz = dict(z, dir=st["dir"])
        ov.zone(img, zz, hatched_from=hf, label_tip=tip)
        if hf is not None and mode == "SLOW":
            k = int(np.argmin(np.abs(z["d"] - hf)))
            u, v, zc = ov.px(z["xs"][k], z["ys"][k])
            if zc[0] > 0.3:
                ov.chip(img, u[0], v[0] + 26 * ov.ss, "CAN'T SEE · SLOWING", "#3A4458", C["paper"], size=15,
                        font="inter_bold", anchor="mt")
    stat = status_of(rec, causes)
    for q in rec.get("tracks", []):
        s = stat.get(q["tid"], "SAFE")
        fut = [(q["x"] + q["vx"] * k * 0.5, q["y"] + q["vy"] * k * 0.5) for k in range(1, 5)]
        ov.person(img, q["x"], q["y"], s, why=(why or {}).get(q["tid"]), future=fut)
    ov.forklift_chip(img, st, st["x"], st["y"])
    cause_txt = None
    kinds = {k for k, _ in causes}
    if mode != "FULL":
        cause_txt = ("person in zone" if "inside" in kinds or "fence_stop" in kinds else
                     ("person entering" if "entering" in kinds else ("can't see ahead" if "unseen" in kinds else
                                                                      ("person in fenced area" if "fence_slow" in kinds else None))))
    ov.mode_badge(img, mode, cap, cause_txt)
    ov.hud(img, t, hud_extra)
    if end_badge:
        ov.end_badge(img, end_badge, good=end_badge == "PREVENTED")
    return ov.finish(img)
