"""Download CC0 / OFL assets into ~/headstart_assets and link them into assets/.

Poly Haven (CC0): HDRIs and 2K PBR materials. Fonts (OFL): Inter, JetBrains Mono.
Every asset is also listed in ASSETS.md.

    python tools/fetch_assets.py            # idempotent
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("HEADSTART_ASSETS", Path.home() / "headstart_assets"))

HDRIS = {  # preset -> Poly Haven slug
    "day": "abandoned_slipway",
    "dusk": "industrial_sunset_02",
    "night": "modern_buildings_night",
}
TEXTURES = {  # role -> Poly Haven slug
    "asphalt": "asphalt_02",
    "concrete": "concrete_floor_worn_001",
    "painted_metal": "painted_metal_shutter",
    "wall_metal": "corrugated_iron_02",
    "rubber": "rubber_tiles",
    "plywood": "plywood",
    "metal_plate": "metal_plate",
}
TEX_MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough", "AO": "ao"}
FONTS = {
    "inter": "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip",
    "jetbrains": "https://github.com/JetBrains/JetBrainsMono/releases/download/v2.304/JetBrainsMono-2.304.zip",
}
UA = {"User-Agent": "headstart-asset-fetch/1.0"}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def save(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = get(url)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dst)
    print(f"  {dst.relative_to(STORE)}  {len(data)/1e6:.1f} MB")


def fetch_hdris() -> None:
    for preset, slug in HDRIS.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{slug}"))
        url = files["hdri"]["2k"]["hdr"]["url"]
        save(url, STORE / "hdri" / f"{preset}_{slug}_2k.hdr")


def fetch_textures() -> None:
    for role, slug in TEXTURES.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{slug}"))
        for key, short in TEX_MAPS.items():
            if key not in files:
                continue
            entry = files[key]["2k"]
            fmt = "jpg" if "jpg" in entry else next(iter(entry))
            save(entry[fmt]["url"], STORE / "textures" / role / f"{slug}_{short}_2k.{fmt}")


def fetch_fonts() -> None:
    dst = ROOT / "assets" / "fonts"
    dst.mkdir(parents=True, exist_ok=True)
    wanted = {
        "inter": ["Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf", "Inter-Bold.ttf"],
        "jetbrains": ["JetBrainsMono-Regular.ttf", "JetBrainsMono-Medium.ttf", "JetBrainsMono-Bold.ttf"],
    }
    for name, url in FONTS.items():
        if all((dst / f).exists() for f in wanted[name]):
            continue
        z = zipfile.ZipFile(io.BytesIO(get(url)))
        for member in z.namelist():
            base = member.rsplit("/", 1)[-1]
            if base in wanted[name] and "ttf" in member.lower():
                (dst / base).write_bytes(z.read(member))
                print(f"  fonts/{base}")
        for lic in [m for m in z.namelist() if m.rsplit("/", 1)[-1] in ("LICENSE.txt", "OFL.txt")]:
            (dst / f"{name.upper()}_OFL.txt").write_bytes(z.read(lic))


def link_into_repo() -> None:
    for sub in ("hdri", "textures", "models"):
        (STORE / sub).mkdir(parents=True, exist_ok=True)
        link = ROOT / "assets" / sub
        if not link.exists():
            link.symlink_to(STORE / sub)


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    print("HDRIs");    fetch_hdris()
    print("Textures"); fetch_textures()
    print("Fonts");    fetch_fonts()
    link_into_repo()
    print("done", STORE)
    sys.exit(0)
