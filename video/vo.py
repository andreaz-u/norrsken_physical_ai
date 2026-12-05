"""Voiceover: the 7 lines with numbers filled from outputs/numbers.json (honesty switch applied), the recording
guide, and processing of the recordings (or the synthetic fallback voice).

    python -m video.vo --script        -> video/vo_script.md, video/RECORD_VO.md
    python -m video.vo --process       -> video/vo/processed/vo_0N.wav + video/vo/processed/durations.json
Recordings: video/vo/vo_01.wav ... vo_07.wav (team). Missing lines are synthesised with Piper (LJSpeech voice,
public-domain dataset) and the credits then say "Voice: synthetic".
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from hsutil import p, write_json

PIPER_MODEL = Path.home() / "headstart_assets" / "piper" / "en_US-ljspeech-high.onnx"


def lines() -> list[dict]:
    d = json.loads(p("outputs/numbers.json").read_text()) if p("outputs/numbers.json").exists() else {"numbers": {}, "honesty_switch": {"triggered": False}}
    t = {k: v["text"] for k, v in d["numbers"].items()}
    T = lambda k: t.get(k, "[PENDING]")
    hs = d["honesty_switch"]["triggered"]
    real = p("outputs/real_speed_check.json").exists()
    L = [
        dict(id=1, shot="fence", text="Warehouse safety zones are fixed fences. But the danger moves with the forklift."),
        dict(id=2, shot="stretch", text="Headstart draws a live danger zone from ordinary cameras, as long as the forklift's real "
                                        "stopping distance. It grows with speed and load, and follows the tail when it turns."),
        dict(id=3, shot="hidden", text="It flags people about to step in, and it knows what it can't see: at a blind corner, "
                                       "it slows before anyone appears."),
        dict(id=4, shot="s5", text=f"That's {T('X')} seconds earlier than a fixed zone."),
        dict(id=5, shot="results",
             text=(f"In {T('N')} simulated near misses it prevents {T('P_C')} versus {T('P_0')}, and spends {T('T_C')} in slow "
                   f"mode instead of {T('T_A')} behind a fixed fence: safer and faster.") if not hs else
                  (f"In {T('N')} simulated near misses it prevents {T('P_C')}, against {T('P_0')} for {T('baseline')}, and is "
                   f"slowed {T('T_C')} of the time instead of {T('T_A')}. The price: {T('S_C')} stops per hundred safe runs, "
                   f"against {T('S_0')}.")),
        dict(id=6, shot="hunter", text="A hunter searches for its blind spots, and a danger map shows where no warning can come in time."
                                       + (" It runs on real video too." if real else "")),
        dict(id=7, shot="end", text="Headstart. A danger zone that moves with the machine."),
    ]
    return L


def write_script():
    L = lines()
    md = ["# Voiceover script (numbers from outputs/numbers.json)", ""]
    for l in L:
        md.append(f"{l['id']}. ({l['shot']}) {l['text']}")
    md += ["", f"Words: {sum(len(l['text'].split()) for l in L)}"]
    p("video/vo_script.md").write_text("\n".join(md) + "\n")
    rec = ["# Recording the voiceover", "",
           "- One file per line: `video/vo/vo_01.wav` … `vo_07.wav` (any sample rate; mono or stereo).",
           "- Quiet room, soft furnishings, phone about 20 cm from the mouth, slightly off-axis.",
           "- Record 3 takes per line; keep the best one under the file name above.",
           "- Calm, confident pace, ~150 words per minute. Pause half a second before and after.",
           "- Then run: `python -m video.vo --process && python -m video.build`. The picture under each line is",
           "  stretched or trimmed to the real line length; the video must stay 45–60 s (line 4 is cut first if not).", "",
           "## Lines", ""] + [f"{l['id']}. {l['text']}" for l in L]
    p("video/RECORD_VO.md").write_text("\n".join(rec) + "\n")
    print("\n".join(md))


def _ff(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, check=True)


def process():
    import pyloudnorm as pyln
    import soundfile as sf
    L = lines()
    src_dir = p("video/vo")
    out_dir = p("video/vo/processed")
    syn_dir = p("video/vo/synth")
    out_dir.mkdir(parents=True, exist_ok=True)
    syn_dir.mkdir(parents=True, exist_ok=True)
    info = {"lines": [], "synthetic": False}
    for l in L:
        k = l["id"]
        rec = src_dir / f"vo_{k:02d}.wav"
        if rec.exists():
            src, kind = rec, "recorded"
        else:
            src, kind = syn_dir / f"vo_{k:02d}.wav", "synthetic"
            info["synthetic"] = True
            subprocess.run(f"echo {json.dumps(l['text'])} | {Path(__import__('sys').executable).parent}/piper -m {PIPER_MODEL} "
                           f"--length-scale 1.02 -f {src}", shell=True, check=True, capture_output=True)
        tmp = out_dir / f"tmp_{k:02d}.wav"
        # high-pass 80 Hz, light denoise, trim leading/trailing silence, 48 kHz mono
        _ff(["-i", str(src), "-af", "highpass=f=80,afftdn=nr=10:nf=-45,"
             "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse,"
             "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse",
             "-ar", "48000", "-ac", "1", str(tmp)])
        y, sr = sf.read(tmp)
        meter = pyln.Meter(sr)
        lufs = meter.integrated_loudness(y)
        y = pyln.normalize.loudness(y, lufs, -16.0)
        y = np.clip(y, -0.98, 0.98)
        f = out_dir / f"vo_{k:02d}.wav"
        sf.write(f, y, sr, subtype="PCM_16")
        tmp.unlink()
        info["lines"].append(dict(id=k, file=str(f.relative_to(p("."))), kind=kind, dur_s=round(len(y) / sr, 3),
                                  lufs_in=round(float(lufs), 1), text=l["text"]))
    write_json(out_dir / "durations.json", info)
    print(json.dumps(info, indent=1))


def ambience(dur_s: float, out: Path, sr=48000, seed=3):
    """Very quiet warehouse room tone, synthesised (no third-party audio): low-passed noise + faint 100 Hz hum."""
    import soundfile as sf
    from scipy.signal import butter, lfilter
    rng = np.random.default_rng(seed)
    n = int(dur_s * sr)
    x = rng.normal(0, 1, n)
    b, a = butter(2, 300 / (sr / 2))
    x = lfilter(b, a, x)
    x += 0.15 * np.sin(2 * np.pi * 100 * np.arange(n) / sr)
    x = x / np.max(np.abs(x)) * 0.02     # about -35 dBFS
    sf.write(out, x.astype(np.float32), sr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", action="store_true")
    ap.add_argument("--process", action="store_true")
    a = ap.parse_args()
    if a.script:
        write_script()
    if a.process:
        process()
