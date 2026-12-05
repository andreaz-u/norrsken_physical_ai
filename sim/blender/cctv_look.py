"""CCTV look, applied to every rendered frame as a deterministic post-process (OpenCV/numpy).

Deviation from the spec's "compositor node group": doing this in post keeps the lens model exact and shared
with perception (x_d = x_u (1 + k1 r_u^2), focal-normalised; see perception.ground.undistort_points) and
lets masks/depth be warped with the identical map. Order: bloom -> grade -> barrel distortion + lateral
chromatic aberration -> vignette -> softness -> sensor noise (stronger in the dark) -> JPEG blockiness. No timestamp is drawn (viz adds it later).
"""
from __future__ import annotations

import cv2
import numpy as np


def lens_maps(K, k1: float, out_wh, src_wh, ca_px: float = 0.0):
    """Remap tables from the output (distorted) frame into the overscanned pinhole render."""
    W, H = out_wh
    Wo, Ho = src_wh
    f, cx, cy = K[0][0], K[0][2], K[1][2]
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xd, yd = (u - cx) / f, (v - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        x = xd / (1 + k1 * r2)
        y = yd / (1 + k1 * r2)
    ox, oy = (Wo - W) / 2, (Ho - H) / 2

    def mk(scale):
        return ((x * scale) * f + cx + ox).astype(np.float32), ((y * scale) * f + cy + oy).astype(np.float32)

    ca = ca_px / (W / 2)
    return {"g": mk(1.0), "r": mk(1.0 + ca), "b": mk(1.0 - ca)}


def max_k1_for_overscan(K, out_wh, overscan: float) -> float:
    """Most negative k1 whose undistorted corner still lies inside the overscanned render."""
    W, H = out_wh
    f = K[0][0]
    xd, yd = (W / 2) / f, (H / 2) / f
    lim_x, lim_y = (W * overscan / 2) / f * 0.995, (H * overscan / 2) / f * 0.995
    for k1 in np.linspace(-0.2, 0.0, 401):
        x, y = xd, yd
        for _ in range(30):
            r2 = x * x + y * y
            x, y = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
        if x <= lim_x and y <= lim_y and 1 + k1 * (x * x + y * y) > 0.3:
            return float(k1)
    return 0.0


class CCTVLook:
    def __init__(self, K, k1, out_wh, src_wh, light: str, cfg: dict, seed: int, jpeg_q: int):
        rng = np.random.default_rng(seed)
        self.out_wh, self.light = out_wh, light
        self.ca = float(rng.uniform(*cfg["chroma_aberration_px"]))
        self.maps = lens_maps(K, k1, out_wh, src_wh, self.ca)
        W, H = out_wh
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rn2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (W / 2)) ** 2
        vig = float(rng.uniform(*cfg["vignette"]))
        self.vignette = np.clip(1.0 - vig * rn2 / rn2.max() * 1.6, 0.35, 1.0)[..., None]
        self.noise = cfg["noise_sigma"][light] / 255.0
        self.blur = cfg["blur_sigma_px"] * W / 960
        self.bloom_k = cfg["bloom"][light]
        self.sat = cfg["saturation"][light]
        self.jpeg_q = int(jpeg_q)
        self.seed = seed
        # per-light grade: (gain r,g,b), black lift
        self.gain = {"bright": (0.98, 1.0, 1.02), "dim": (1.03, 1.0, 0.95), "backlight": (0.97, 1.0, 1.04)}[light]
        self.lift = {"bright": 0.015, "dim": 0.025, "backlight": 0.02}[light]

    def apply(self, rgb_u8: np.ndarray, frame_idx: int) -> np.ndarray:
        img = rgb_u8.astype(np.float32) / 255.0
        W, H = self.out_wh
        # bloom (highlights only)
        if self.bloom_k > 0:
            hi = np.clip(img - 0.75, 0, None)
            s = 6.0 * img.shape[1] / 1056
            h0, w0 = hi.shape[:2]
            small = cv2.resize(hi, (w0 // 4, h0 // 4), interpolation=cv2.INTER_AREA)   # blur at 1/4 res (cheap)
            bl = cv2.GaussianBlur(small, (0, 0), s / 4) + 0.5 * cv2.GaussianBlur(small, (0, 0), s)
            img = img + self.bloom_k * cv2.resize(bl, (w0, h0), interpolation=cv2.INTER_LINEAR)
        # grade: saturation, gain, lift
        lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        img = lum[..., None] + (img - lum[..., None]) * self.sat
        img = img * np.array(self.gain, np.float32)
        img = self.lift + img * (1 - self.lift)
        # lens: barrel distortion + lateral CA (per-channel remap)
        ch = []
        for c, key in ((0, "r"), (1, "g"), (2, "b")):
            mx, my = self.maps[key]
            ch.append(cv2.remap(img[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        img = np.stack(ch, -1)
        img *= self.vignette
        if self.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        # sensor noise, stronger in the dark
        # noise bank (generated once per clip; per frame a random bank entry + random roll = fresh-looking grain)
        if not hasattr(self, "_bank"):
            br = np.random.default_rng([self.seed, 12345])
            self._bank = [(br.standard_normal((H, W, 1)).astype(np.float32),
                           br.standard_normal((H, W, 3)).astype(np.float32) * 0.35) for _ in range(4)]
        rng = np.random.default_rng([self.seed, frame_idx])
        lum = img.mean(-1, keepdims=True)
        sigma = self.noise * (0.6 + 1.6 * np.clip(1 - lum * 2.5, 0, 1))
        bl, bc = self._bank[int(rng.integers(0, 4))]
        dy, dx = int(rng.integers(0, H)), int(rng.integers(0, W))
        n_l = np.roll(bl, (dy, dx), (0, 1))
        n_c = np.roll(bc, (dy, dx), (0, 1))
        img = img + sigma * (n_l + n_c)
        out = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
        return out

    def encode_jpeg(self, rgb_u8: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
        return buf.tobytes()

    def warp_nearest(self, a: np.ndarray) -> np.ndarray:
        mx, my = self.maps["g"]
        return cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
