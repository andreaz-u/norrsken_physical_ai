"""Headstart visual style: palette, fonts, helpers (matplotlib + PIL)."""
from __future__ import annotations

from pathlib import Path

C = dict(ink="#0D1522", ink2="#14213A", panel="#101B2E", line="#2A3D60", paper="#F2EFE6", muted="#AEBBCC",
         amber="#F2A23A", teal="#45B8AE", red="#E86A5A", grey="#7D8799")

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "assets" / "fonts"
FONT_FILES = {
    "inter": "Inter-Regular.ttf", "inter_med": "Inter-Medium.ttf", "inter_semi": "Inter-SemiBold.ttf",
    "inter_bold": "Inter-Bold.ttf", "mono": "JetBrainsMono-Regular.ttf", "mono_bold": "JetBrainsMono-Bold.ttf",
    "oswald": "Oswald-VF.ttf", "oswald_med": "Oswald-VF.ttf",
}


def hex_rgb(h: str, a: int | None = None):
    h = h.lstrip("#")
    t = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return t if a is None else t + (a,)


def font_path(name: str) -> str | None:
    f = FONT_DIR / FONT_FILES.get(name, name)
    return str(f) if f.exists() else None


_FONT_CACHE: dict = {}


def pil_font(name: str, size: int):
    from PIL import ImageFont
    key = (name, size)
    if key not in _FONT_CACHE:
        fp = font_path(name) or font_path("inter")
        f = ImageFont.truetype(fp, size) if fp else ImageFont.load_default()
        if name.startswith("oswald") and fp and fp.endswith("VF.ttf"):
            try:
                f.set_variation_by_name("Bold" if name == "oswald" else "Medium")
            except Exception:
                pass
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def fonts():
    """Register Inter / JetBrains Mono / Oswald with matplotlib and set dark defaults."""
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    for f in FONT_DIR.glob("*.ttf"):
        try:
            fm.fontManager.addfont(str(f))
        except Exception:
            pass
    mpl.rcParams.update({
        "font.family": "Inter" if font_path("inter") else "DejaVu Sans",
        "axes.facecolor": C["ink"], "figure.facecolor": C["ink"], "savefig.facecolor": C["ink"],
        "axes.edgecolor": C["line"], "axes.labelcolor": C["muted"], "xtick.color": C["muted"],
        "ytick.color": C["muted"], "text.color": C["paper"], "axes.titlecolor": C["paper"],
        "grid.color": C["line"], "grid.alpha": 0.5, "legend.frameon": False, "hatch.color": "#AEBBCC",
        "hatch.linewidth": 0.6,
    })
