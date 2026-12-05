"""Stage 15: package the submission.

    python tools/package.py      -> submission/ (video, still, captions, deck, results, charts, atlas, danger map,
                                    hero clips, README), LINKS.md, FORM_ANSWERS.md, GOOGLE_SLIDES_STEPS.md, MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsutil import p, write_json

DECK = "Team4_PhysicalAI_Track2"


def links() -> dict:
    f = p("submission/links.json")
    return json.loads(f.read_text()) if f.exists() else {}


def main():
    sub = p("submission")
    sub.mkdir(exist_ok=True)
    L = links()
    N = json.loads(p("outputs/numbers.json").read_text()) if p("outputs/numbers.json").exists() else {"sentences": {}}
    copies = {
        "deck/submission/Team4_PhysicalAI_Track2.pptx": f"{DECK}.pptx",
        "outputs/results.json": "results/results.json", "outputs/outcomes.json": "results/outcomes.json",
        "outputs/operating_points.json": "results/operating_points.json", "outputs/numbers.json": "results/numbers.json",
        "outputs/fill_deck.md": "results/fill_deck.md", "outputs/perception_report.md": "results/perception_report.md",
        "outputs/danger_map.json": "results/danger_map.json", "outputs/interventions.json": "results/interventions.json",
        "README.md": "README.md",
    }
    for c in ("outcome_chart", "productivity_chart", "tradeoff", "v_result", "zone_length", "hunter_chart", "fa_by_cause",
              "danger_map", "reasons_summary", "sampler_check", "contact_sheet", "realism_compare", "atlas"):
        for ext in ("png", "svg"):
            copies[f"outputs/{c}.{ext}"] = f"charts/{c}.{ext}"
    for f in sorted(p("data/hero").glob("*/preview.mp4")):
        copies[str(f.relative_to(p(".")))] = f"hero_clips/{f.parent.name}.mp4"
    done, missing = [], []
    for src, dst in copies.items():
        s, d = p(src), sub / dst
        if s.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(s, d)
            done.append(dst)
        else:
            missing.append(src)
    repo = L.get("repo", "[PENDING: repository URL]")
    deck_url = L.get("deck", "[PENDING: Google Slides URL]")
    video_url = L.get("video", "[PENDING: Drive video URL]")
    (sub / "LINKS.md").write_text(f"""# Links

- Deck (Google Slides, "{DECK}"): {deck_url}
- Demo video (Drive, anyone with the link can view): {video_url}
- Code (public, AGPL-3.0): {repo}
""")
    (sub / "FORM_ANSWERS.md").write_text(f"""# Submission form: paste-ready answers

- **Team name:** Team 4
- **Challenge:** Physical AI, Danger Zone (Alternative B: The Moving Zone)
- **Track:** Physical AI, challenge 2
- **Deck link:** {deck_url}
- **Video:** file `submission/demo_video.mp4` (also embedded on slide 4); link: {video_url}
- **Code link:** {repo} (no hosted prototype; the demo video shows the system running)
- **One-sentence description:** Headstart draws a live danger zone around a forklift from the building's fixed cameras, sized by its real stopping distance (speed, direction, tail swing, load), flags people about to step in and slows the forklift where the cameras can't see; in simulation, {N.get('sentences', {}).get('headline', '[PENDING]')[0].lower() + N.get('sentences', {}).get('headline', '[PENDING]')[1:]}
""")
    (sub / "GOOGLE_SLIDES_STEPS.md").write_text(f"""# Getting the deck into Google Slides

Done automatically when the Google Drive + Slides connectors are available (Route 2): the PPTX is uploaded and
converted to Google Slides, renamed "{DECK}", the video is uploaded to Drive and inserted on slide 4 over the
poster placeholder, and both are shared "Anyone with the link: Viewer". The links are in LINKS.md.

Manual fallback (Route 1), if any step above failed:

1. Upload `submission/{DECK}.pptx` to Google Drive → Open with Google Slides (it converts). Rename it exactly `{DECK}`.
2. Upload `submission/demo_video.mp4` to Drive. Share → General access → **Anyone with the link: Viewer**.
3. In the deck, slide 4: Insert › Video › Google Drive → pick `demo_video.mp4`. Place it over the poster image
   (position in `deck/submission/placeholder.json`), then delete the poster and the play icon.
4. Share the deck: **Anyone with the link: Viewer**.
5. Open the deck in a private window and check the video plays on slide 4.
""")
    man = dict(files={d: hashlib.sha1((sub / d).read_bytes()).hexdigest()[:12] for d in done}, missing=missing,
               video=(sub / "demo_video.mp4").exists())
    write_json(sub / "MANIFEST.json", man)
    print(f"{len(done)} files packaged; missing: {missing}")


if __name__ == "__main__":
    main()
