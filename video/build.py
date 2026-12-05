"""Stage 12: the 45-60 s demo video.

    python -m video.vo --script && python -m video.vo --process     # VO (recorded or synthetic)
    python -m video.build                                           # -> video/demo_edit.blend, submission/demo_video.mp4

1. a per-line shot plan (data/video/timeline.json): picture length under each line = the real VO line length
   (+0.35 s air), hero frames pre-scaled to 1080p (channel 1), overlay PNGs (channel 2), captions (3), badges (4),
   VO (5) and a very quiet synthesised room tone (6), a marker at each line start
2. Blender builds the VSE timeline (video/build_vse.py) and renders H.264 + AAC; ffmpeg fallback if Blender fails
3. checks: 45-60 s, < 100 MB, loudness; exports demo_video_still.png and demo_video_captions.srt
If the cut runs over 60 s: line 4 is dropped first, then line 5's picture is shortened.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hsutil import p, write_json
from video.vo import ambience, lines
from viz.style import C, hex_rgb, pil_font

FPS, W, H = 25, 1920, 1080
AIR = 0.35


def caption_png(text: str, out: Path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = pil_font("inter_semi", 46)
    wrapped = textwrap.wrap(text, 62)[:2]
    lh = 60
    bh = lh * len(wrapped) + 36
    y0 = H - bh - 46
    tw = max(d.textlength(s, font=f) for s in wrapped)
    x0 = (W - tw) / 2 - 34
    d.rounded_rectangle([x0, y0, W - x0, y0 + bh], radius=14, fill=hex_rgb(C["ink"], 204), outline=hex_rgb(C["line"], 230), width=2)
    for k, s in enumerate(wrapped):
        d.text((W / 2, y0 + 18 + k * lh), s, font=f, fill=hex_rgb(C["paper"]), anchor="mt")
    img.save(out)


def caption_chunks(text: str) -> list[str]:
    """Split a VO line into caption chunks of at most 2 lines x 62 characters."""
    words, chunks, cur = text.split(), [], ""
    for w in words:
        if len(textwrap.wrap(cur + " " + w, 62)) > 2:
            chunks.append(cur.strip())
            cur = w
        else:
            cur += " " + w
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def badge_png(text: str, out: Path, color: str):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = pil_font("inter_bold", 30)
    tw = d.textlength(text, font=f)
    d.rounded_rectangle([W - tw - 80, 30, W - 30, 84], radius=10, fill=hex_rgb(color, 235))
    d.text((W - 55 - tw / 2, 57), text, font=f, fill=hex_rgb(C["ink"]), anchor="mm")
    img.save(out)


def card_png(out: Path, title: str, sub: str | None = None, image: Path | None = None, foot: str | None = None):
    img = Image.new("RGB", (W, H), hex_rgb(C["ink"]))
    d = ImageDraw.Draw(img)
    if image is not None and image.exists():
        im = Image.open(image).convert("RGB")
        r = min((W - 200) / im.width, (H - 420) / im.height)          # leave the bottom band for captions
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
        img.paste(im, ((W - im.width) // 2, 140 + (H - 420 - im.height) // 2))
        d.text((W // 2, 70), title, font=pil_font("oswald", 56), fill=hex_rgb(C["paper"]), anchor="mm")
    else:
        d.text((W // 2, H // 2 - 60), title, font=pil_font("oswald", 120), fill=hex_rgb(C["paper"]), anchor="mm")
        if sub:
            d.text((W // 2, H // 2 + 60), sub, font=pil_font("inter_med", 46), fill=hex_rgb(C["amber"]), anchor="mm")
    if foot:
        d.text((W // 2, H - 300 if image is None else H - 60), foot, font=pil_font("inter", 28), fill=hex_rgb(C["muted"]), anchor="mm")
    img.save(out)


def hero_frames(shot: dict) -> tuple[list[Path], list[Path]]:
    rdir = (p(shot["render_dir"]) if shot.get("render_dir") else (p(f"data/render_checks/hero/{shot['cam']}/{shot['id']:05d}_projection") if shot.get("projection") else p(f"data/renders/hero/{shot['cam']}/{shot['id']:05d}")))
    rgb = sorted((rdir / "rgb").glob("*.jpg")) or sorted((rdir / "rgb").glob("*.png")) or sorted(rdir.glob("*.jpg"))
    ov = sorted(p(f"data/hero/{shot['shot']}/overlay").glob("*.png"))
    n = min(len(rgb), len(ov)) if ov else len(rgb)
    return rgb[:n], ov[:n]


def scale_frames(srcs: list[Path], dst: Path, side_by_side: list[list[Path]] | None = None, labels=None) -> list[Path]:
    """Pre-scale render frames to 1080p (or compose two side by side)."""
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for k, s in enumerate(srcs):
        f = dst / f"{k:05d}.jpg"
        if not f.exists():
            Image.open(s).convert("RGB").resize((W, H), Image.LANCZOS).save(f, quality=92)
        out.append(f)
    return out


def side_by_side(left: tuple, right: tuple, dst: Path, labels=("FIXED-SIZE ZONE", "HEADSTART")) -> list[Path]:
    """Compose render+overlay of two shots into one 1080p frame sequence (left | right), each 960x540 centred."""
    dst.mkdir(parents=True, exist_ok=True)
    n = min(len(left[0]), len(right[0]))
    out = []
    for k in range(n):
        f = dst / f"{k:05d}.png"
        if not f.exists():
            can = Image.new("RGBA", (W, H), hex_rgb(C["ink"], 255))
            for j, (rg, ov) in enumerate((left, right)):
                im = Image.open(rg[k]).convert("RGBA").resize((W, H), Image.LANCZOS)
                if ov:
                    im.alpha_composite(Image.open(ov[min(k, len(ov) - 1)]).convert("RGBA"))
                im = im.resize((W // 2 - 12, H // 2 - 7), Image.LANCZOS)
                can.alpha_composite(im, (j * (W // 2 + 12), H // 4))
                d = ImageDraw.Draw(can)
                d.text((j * (W // 2 + 12) + (W // 2 - 12) // 2, H // 4 - 40), labels[j], font=pil_font("oswald", 48),
                       fill=hex_rgb(C["teal"] if j == 0 else C["amber"]), anchor="mm")
            can.save(f)
        out.append(f)
    return out


def pick_window(files: list, need: int, t_event: float | None, hz=FPS) -> list:
    """`need` frames ending ~1.3 s after the event (or the clip end); hold the last frame if short."""
    if not files:
        return []
    end = len(files) if t_event is None else min(len(files), int((t_event + 1.3) * hz))
    start = max(0, end - need)
    sel = files[start:end]
    return sel + [sel[-1]] * (need - len(sel))


def build_timeline(quick=False):
    man = json.loads(p("data/hero/manifest.json").read_text()) if p("data/hero/manifest.json").exists() else {"shots": []}
    shots = {s["shot"]: s for s in man["shots"]}
    vo = json.loads(p("video/vo/processed/durations.json").read_text())
    L = {l["id"]: l for l in lines()}
    D = {l["id"]: l["dur_s"] for l in vo["lines"]}
    work = p("data/video")
    if work.exists():
        shutil.rmtree(work)
    (work / "cap").mkdir(parents=True)
    (work / "card").mkdir()
    badges = {}
    for name, col in (("SIMULATED", C["amber"]), ("REAL", C["teal"]), ("CONCEPT", C["paper"])):
        f = work / f"badge_{name}.png"
        badge_png(name, f, col)
        badges[name] = f
    ids = [1, 2, 3, 4, 5, 6, 7]
    total = sum(D[i] + AIR for i in ids) + 0.6
    if total > 60.0:
        ids.remove(4)
    strips, markers, srt = [], [], []
    t = 0.3
    for i in ids:
        dur = D[i] + AIR
        n_line = int(round(dur * FPS))
        f0 = int(round(t * FPS))
        markers.append(dict(frame=f0, name=f"VO {i}"))
        strips.append(dict(kind="sound", channel=5, file=str(p(f"video/vo/processed/vo_{i:02d}.wav")), start=f0))
        segs = plan_line(i, n_line, shots, work)
        fs = f0
        for sg in segs:
            if sg["frames"]:
                strips.append(dict(kind="images", channel=1, files=[str(x) for x in sg["frames"]], start=fs))
            if sg.get("overlay"):
                strips.append(dict(kind="images", channel=2, files=[str(x) for x in sg["overlay"]], start=fs, alpha=True))
            if sg.get("badge"):
                strips.append(dict(kind="images", channel=4, files=[str(badges[sg["badge"]])] * sg["n"], start=fs, alpha=True))
            fs += sg["n"]
        # captions: chunks over the line's duration
        ch = caption_chunks(L[i]["text"])
        per = n_line / len(ch)
        for k, c in enumerate(ch):
            cf = work / "cap" / f"cap_{i}_{k}.png"
            caption_png(c, cf)
            a, b = f0 + int(k * per), f0 + int((k + 1) * per)
            strips.append(dict(kind="images", channel=3, files=[str(cf)] * (b - a), start=a, alpha=True))
            srt.append((a / FPS, b / FPS, c))
        t += dur
    end = int(round((t + 0.3) * FPS))
    amb = work / "ambience.wav"
    ambience(end / FPS, amb)
    strips.append(dict(kind="sound", channel=6, file=str(amb), start=0, volume=1.0))
    tl = dict(fps=FPS, w=W, h=H, frame_end=end, strips=strips, markers=markers,
              out=str(p("submission/demo_video_blender.mp4")), blend=str(p("video/demo_edit.blend")),
              synthetic_voice=vo["synthetic"])
    write_json(work / "timeline.json", tl)
    with open(p("submission/demo_video_captions.srt"), "w") as fh:
        for k, (a, b, c) in enumerate(srt, 1):
            fmt = lambda s: f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d},{int(round((s % 1) * 1000)):03d}"
            fh.write(f"{k}\n{fmt(a)} --> {fmt(b)}\n{c}\n\n")
    return tl


def plan_line(i, n, shots, work) -> list[dict]:
    """Segments (frames, overlay, badge, n) that fill n frames for VO line i."""
    def hero(name, k):
        s = shots.get(name)
        if not s:
            return None
        rgb, ov = hero_frames(s)
        if not rgb:
            return None
        sel = pick_window(list(range(len(rgb))), k, s.get("t_event"))
        fr = scale_frames([rgb[j] for j in sorted(set(sel))], work / "hero" / name)
        m = {j: q for q, j in zip(fr, sorted(set(sel)))}
        return dict(frames=[m[j] for j in sel], overlay=[ov[min(j, len(ov) - 1)] for j in sel] if ov else None, n=k)

    def card(name, k, title, sub=None, image=None, badge="SIMULATED", foot=None):
        f = work / "card" / f"{name}.png"
        card_png(f, title, sub, image, foot)
        return dict(frames=[f] * k, n=k, badge=badge)

    def split(parts):
        out, used = [], 0
        for k, (fn, frac) in enumerate(parts):
            kk = n - used if k == len(parts) - 1 else int(n * frac)
            sg = fn(kk)
            if sg is None:
                sg = card(f"pending_{i}_{k}", kk, "[PENDING: hero shot]", badge="SIMULATED")
            out.append(sg)
            used += kk
        return out

    if i == 1:
        return split([(lambda k: hero("n6_fence", k), 1.0)])
    if i == 2:
        return split([(lambda k: hero("s4_empty", k), 0.3), (lambda k: hero("s4_loaded", k), 0.35), (lambda k: hero("tail", k), 0.35)])
    if i == 3:
        return split([(lambda k: hero("hidden_PV", k), 0.6), (lambda k: hero("blind_corner", k), 0.4)])
    if i == 4:
        def sbs(k):
            if "s5_fixed" not in shots or "s5_headstart" not in shots:
                return None
            a, b = hero_frames(shots["s5_fixed"]), hero_frames(shots["s5_headstart"])
            if not a[0] or not b[0]:
                return None
            fr = side_by_side(a, b, work / "sbs")
            return dict(frames=pick_window(fr, k, shots["s5_headstart"].get("t_event")), n=k, badge="SIMULATED")
        return split([(sbs, 1.0)])
    if i == 5:
        return split([(lambda k: card("outcome", k, "What happens in every near miss (ideal driver)", image=p("outputs/outcome_chart_ideal.png")), 0.55),
                      (lambda k: card("prod", k, "Time spent slowed when nobody is at risk", image=p("outputs/productivity_chart.png")), 0.45)])
    if i == 6:
        parts = [(lambda k: card("hunter", k, "Blind-spot hunter", image=p("outputs/hunter_chart.png")), 0.35),
                 (lambda k: card("map", k, "Where no warning can come in time", image=p("outputs/danger_map.png")), 0.35)]
        real = p("data/real/r1_01_overlay.mp4")
        if real.exists():
            def r1(k):
                d = work / "r1"
                d.mkdir(exist_ok=True)
                subprocess.run(f"ffmpeg -y -loglevel error -i {real} -vf scale={W}:{H} -frames:v {k} {d}/%05d.jpg", shell=True)
                fr = sorted(d.glob("*.jpg"))
                return dict(frames=pick_window(fr, k, None), n=k, badge="REAL") if fr else None
            parts.append((r1, 0.15))
        if "projection" in shots:
            parts.append((lambda k: dict(hero("projection", k) or {}, badge="CONCEPT") if hero("projection", k) else None, 0.15))
        tot = sum(f for _, f in parts)
        return split([(fn, f / tot) for fn, f in parts])
    if i == 7:
        lk = json.loads(p("submission/links.json").read_text()) if p("submission/links.json").exists() else {}
        foot = "Team 4 · Norrsken Fixathon Gothenburg 2026 · Physical AI · simulated results"
        if lk.get("repo"):
            foot += " · " + lk["repo"].replace("https://", "")
        voice = json.loads(p("video/vo/processed/durations.json").read_text()).get("synthetic") if p("video/vo/processed/durations.json").exists() else False
        if voice:
            foot += " · Voice: synthetic"
        return split([(lambda k: card("end", k, "HEADSTART", "A danger zone that moves with the machine.", badge=None, foot=foot), 1.0)])
    return []


def blender_render(tl) -> bool:
    r = subprocess.run(["blender", "-b", "-noaudio" if False else "-b", "-P", str(p("video/build_vse.py")), "--",
                        str(p("data/video/timeline.json"))], capture_output=True, text=True)
    ok = Path(tl["out"]).exists() and r.returncode == 0
    (p("logs")).mkdir(exist_ok=True)
    p("logs/video_blender.log").write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
    return ok


def ffmpeg_render(tl) -> Path:
    """Fallback: same timeline, composed frame by frame with PIL, encoded by ffmpeg."""
    frames_dir = p("data/video/flat")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    by_frame = {}
    for s in tl["strips"]:
        if s["kind"] != "images":
            continue
        for k, f in enumerate(s["files"]):
            by_frame.setdefault(s["start"] + k, []).append((s["channel"], f))
    cache = {}
    for fr in range(tl["frame_end"]):
        layers = sorted(by_frame.get(fr, []))
        can = Image.new("RGBA", (W, H), hex_rgb(C["ink"], 255))
        for _, f in layers:
            if f not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[f] = Image.open(f).convert("RGBA").resize((W, H)) if Image.open(f).size != (W, H) else Image.open(f).convert("RGBA")
            can.alpha_composite(cache[f])
        can.convert("RGB").save(frames_dir / f"{fr:05d}.jpg", quality=92)
    sounds = [s for s in tl["strips"] if s["kind"] == "sound"]
    inputs = " ".join(f"-i {s['file']}" for s in sounds)
    delays = ";".join(f"[{k + 1}:a]adelay={int(s['start'] / FPS * 1000)}|{int(s['start'] / FPS * 1000)}[a{k}]" for k, s in enumerate(sounds))
    mix = "".join(f"[a{k}]" for k in range(len(sounds))) + f"amix=inputs={len(sounds)}:normalize=0[aout]"
    out = p("submission/demo_video_ffmpeg.mp4")
    subprocess.run(f"ffmpeg -y -loglevel error -framerate {FPS} -i {frames_dir}/%05d.jpg {inputs} -filter_complex "
                   f"\"{delays};{mix}\" -map 0:v -map [aout] -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p "
                   f"-c:a aac -b:a 160k -ar 48000 -movflags +faststart -shortest {out}", shell=True, check=True)
    return out


def finalize(src: Path):
    out = p("submission/demo_video.mp4")
    # two-pass loudness normalisation to -16 LUFS (first pass measures, second applies linearly)
    m = subprocess.run(f"ffmpeg -hide_banner -i {src} -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null - 2>&1",
                       shell=True, capture_output=True, text=True).stdout
    js = json.loads(m[m.rindex("{"):m.rindex("}") + 1])
    ln = (f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    subprocess.run(f"ffmpeg -y -loglevel error -i {src} -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p -r {FPS} "
                   f"-af {ln} -c:a aac -b:a 160k -ar 48000 -movflags +faststart {out}", shell=True, check=True)
    pr = json.loads(subprocess.run(f"ffprobe -v error -show_format -show_streams -of json {out}", shell=True,
                                   capture_output=True, text=True).stdout)
    dur = float(pr["format"]["duration"])
    size = out.stat().st_size / 1e6
    import pyloudnorm as pyln
    import soundfile as sf
    wav = p("data/video/final_audio.wav")
    subprocess.run(f"ffmpeg -y -loglevel error -i {out} -vn -ac 1 -ar 48000 {wav}", shell=True, check=True)
    y, sr = sf.read(wav)
    lo = f"{pyln.Meter(sr).integrated_loudness(y):.1f} LUFS integrated, peak {20 * np.log10(np.max(np.abs(y)) + 1e-9):.1f} dBFS"
    subprocess.run(f"ffmpeg -y -loglevel error -ss {min(dur * 0.42, dur - 1):.2f} -i {out} -frames:v 1 {p('submission/demo_video_still.png')}", shell=True)
    rep = dict(file=str(out.relative_to(p("."))), duration_s=round(dur, 2), size_mb=round(size, 1), loudness=lo,
               ok_duration=45.0 <= dur <= 60.0, ok_size=size < 100,
               streams=[(s["codec_type"], s["codec_name"]) for s in pr["streams"]])
    write_json(p("outputs/video_report.json"), rep)
    print(rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ffmpeg", action="store_true", help="skip Blender, compose with PIL + ffmpeg")
    a = ap.parse_args()
    tl = build_timeline(a.quick)
    print("timeline:", tl["frame_end"] / FPS, "s,", len(tl["strips"]), "strips")
    src = None
    if not a.ffmpeg and shutil.which("blender"):
        if blender_render(tl):
            src = Path(tl["out"])
        else:
            print("Blender VSE render failed (logs/video_blender.log); falling back to ffmpeg")
    if src is None:
        src = ffmpeg_render(tl)
    finalize(src)


if __name__ == "__main__":
    main()
