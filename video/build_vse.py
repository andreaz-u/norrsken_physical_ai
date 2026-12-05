"""Blender VSE timeline from data/video/timeline.json (run by video/build.py):

    blender -b -P video/build_vse.py -- data/video/timeline.json

Channels: 1 hero frames (1080p), 2 overlays (alpha over), 3 captions, 4 badges, 5 voiceover, 6 room tone.
A marker at each VO line start. Saves video/demo_edit.blend (open it to nudge by hand) and renders H.264 + AAC.
"""
import json
import os
import sys

import bpy

tl = json.load(open(sys.argv[sys.argv.index("--") + 1]))
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = tl["w"], tl["h"]
sc.render.resolution_percentage = 100
sc.render.fps = tl["fps"]
sc.frame_start, sc.frame_end = 1, tl["frame_end"]
for attr, val in (("view_transform", "Standard"), ("look", "None")):
    try:
        setattr(sc.view_settings, attr, val)          # no film-style tone mapping on graphics
    except Exception:
        pass
try:
    sc.sequencer_colorspace_settings.name = "sRGB"
except Exception:
    pass
se = sc.sequence_editor_create()
coll = se.strips if hasattr(se, "strips") else se.sequences


def add_images(s, k):
    files = s["files"]
    d = os.path.dirname(files[0])
    st = coll.new_image(name=f"img{k}", filepath=files[0], channel=s["channel"], frame_start=s["start"] + 1)
    for f in files[1:]:
        st.elements.append(os.path.basename(f) if os.path.dirname(f) == d else os.path.relpath(f, d))
    st.directory = d + "/"
    if s.get("alpha"):
        st.blend_type = "ALPHA_OVER"
    try:
        st.fit_method = "FIT"
    except Exception:
        pass
    return st


for k, s in enumerate(tl["strips"]):
    if s["kind"] == "images":
        # elements must share one directory: split runs by directory
        runs, cur = [], [s["files"][0]]
        for f in s["files"][1:]:
            if os.path.dirname(f) == os.path.dirname(cur[0]):
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        start = s["start"]
        for j, r in enumerate(runs):
            add_images(dict(s, files=r, start=start), f"{k}_{j}")
            start += len(r)
    elif s["kind"] == "sound":
        st = coll.new_sound(name=f"snd{k}", filepath=s["file"], channel=s["channel"], frame_start=s["start"] + 1)
        st.volume = s.get("volume", 1.0)

for m in tl["markers"]:
    sc.timeline_markers.new(m["name"], frame=m["frame"] + 1)

r = sc.render
if hasattr(r.image_settings, "media_type"):          # Blender 5.x: choose video output first
    r.image_settings.media_type = "VIDEO"
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"
r.ffmpeg.codec = "H264"
for attr, val in (("constant_rate_factor", "HIGH"), ("ffmpeg_preset", "GOOD")):
    try:
        setattr(r.ffmpeg, attr, val)
    except Exception:
        pass
r.ffmpeg.audio_codec = "AAC"
r.ffmpeg.audio_bitrate = 160
r.ffmpeg.audio_mixrate = 48000
r.filepath = tl["out"]
r.use_file_extension = False
bpy.ops.wm.save_as_mainfile(filepath=tl["blend"])
bpy.ops.render.render(animation=True)
print("VSE render done", tl["out"])
