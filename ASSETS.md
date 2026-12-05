# Assets

Every third-party asset used by Headstart (forklift Moving Zone), with licence and usage. Stored on the GPU server
in `~/headstart_assets` (symlinked into `assets/`). No new downloads were needed for the warehouse scene.

| Asset | Source URL | Licence | Usage |
|---|---|---|---|
| Texture `concrete_floor_worn_001` (2K) | https://polyhaven.com/a/concrete_floor_worn_001 | CC0 | Warehouse floor slab, wall plinth |
| Texture `corrugated_iron_02` (2K) | https://polyhaven.com/a/corrugated_iron_02 | CC0 | Wall cladding / sandwich panels |
| Texture `painted_metal_shutter` (2K) | https://polyhaven.com/a/painted_metal_shutter | CC0 | Sectional dock doors |
| Texture `plywood` (2K) | https://polyhaven.com/a/plywood | CC0 | Pallets, trailer interior walls |
| Texture `metal_plate` (2K) | https://polyhaven.com/a/metal_plate | CC0 | Dock leveller |
| Texture `rubber_tiles` (2K) | https://polyhaven.com/a/rubber_tiles | CC0 | Dock seals |
| Texture `asphalt_02` (2K) | https://polyhaven.com/a/asphalt_02 | CC0 | Yard outside the open dock doors |
| HDRIs `abandoned_slipway`, `industrial_sunset_02`, `modern_buildings_night` (2K) | https://polyhaven.com | CC0 | Present in the asset store (truck project); not used by the warehouse renders (indoor lighting is lamps + emissive backdrop) |
| Font Inter 4.1 | https://github.com/rsms/inter | SIL OFL 1.1 | Contact-sheet labels |
| MPFB 2 (Blender extension, build 20261010) | https://extensions.blender.org/add-ons/mpfb/ | GPL-3.0 (tool); generated characters CC0 | 8 worker body variants (base mesh, rig) |
| Ultralytics YOLO11 weights (`yolo11m.pt`, `yolo11x.pt`) | https://github.com/ultralytics/assets | AGPL-3.0 | Base for the fine-tuned detector `models/headstart_fl.pt`; GPU benchmark |

Procedurally modelled in this repo (no third-party asset): counterbalance forklift (body, mast, forks, overhead
guard, counterweight, beacon, blue spots, seated driver), pallet racking (uprights, beams, bracing, end protectors,
flue mesh), pallets and goods (cartons, stretch wrap, crates, sacks), dock door / leveller / seals / trailer,
walls, roof girders, LED high-bay fixtures, floor markings (decal atlas generated per scenario), clothing
(jacket, trousers, hi-vis vest, hard hat, beanie), haze volume, zone projector.

Added by the lead (analysis, video, deck):

| Asset | Source URL | Licence | Usage |
|---|---|---|---|
| Font JetBrains Mono 2.304 | https://github.com/JetBrains/JetBrainsMono | SIL OFL 1.1 | HUD, numbers in overlays |
| Font Oswald (variable) | https://github.com/google/fonts/tree/main/ofl/oswald | SIL OFL 1.1 | Titles in overlays, charts, deck, video cards |
| Piper TTS 1.9 + voice `en_US-ljspeech-high` | https://huggingface.co/rhasspy/piper-voices (dataset: https://keithito.com/LJ-Speech-Dataset/) | Piper MIT; LJSpeech dataset public domain | Synthetic voiceover fallback only (credited "Voice: synthetic"); replaced by the team's recording when present |
| Room tone in the video | generated in `video/vo.py` (filtered noise + 100 Hz hum) | own work | Very quiet ambience under the voiceover |
| HSE statistic "nearly a quarter of deaths involving vehicles at work occur while reversing" | https://www.hse.gov.uk/workplacetransport/information/reversing.htm | quoted with source | Problem slide |
