"""One-frame render smoke test: blender -b -P tools/blender_smoke.py -- EEVEE|CYCLES out.png"""
import sys
import time

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
eng, out = args[:2]
backend = args[2] if len(args) > 2 else "OPTIX"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.mesh.primitive_plane_add(size=20)
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1))
bpy.ops.object.light_add(type="SUN", location=(3, -3, 8))
bpy.ops.object.camera_add(location=(8, -8, 5), rotation=(1.1, 0, 0.785))
sc.camera = bpy.context.object
sc.world = bpy.data.worlds.new("w")
sc.render.resolution_x, sc.render.resolution_y = 960, 540
sc.render.filepath = out
if eng == "CYCLES":
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == backend
    sc.cycles.device = "GPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX" if backend == "OPTIX" else "OPENIMAGEDENOISE"
    devs = [d.name for d in prefs.devices if d.use]
else:
    sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
    devs = ["GPU (EEVEE)"]
t0 = time.time()
bpy.ops.render.render(write_still=True)
print(f"SMOKE {sc.render.engine} render {time.time()-t0:.2f}s devices={devs}")
