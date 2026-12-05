"""Stage 0 smoke tests: torch matmul, YOLO inference, EEVEE + Cycles(OptiX) one-frame renders, MPFB load.
Writes logs/env_report.json and prints a one-screen report."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

from hsutil import ROOT, gpu_job, p

REPORT = {}


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def system():
    REPORT["os"] = sh("lsb_release -ds") or platform.platform()
    REPORT["kernel"] = platform.release()
    REPORT["gpu"] = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    REPORT["cuda_driver"] = sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'")
    REPORT["python"] = platform.python_version()
    REPORT["ram"] = sh("free -h | awk '/Mem:/{print $2\" total, \"$7\" available\"}'")
    REPORT["disk_free"] = sh(f"df -h {ROOT} | awk 'NR==2{{print $4}}'")
    REPORT["blender"] = sh("blender --version 2>/dev/null | head -1")
    REPORT["ffmpeg"] = sh("ffmpeg -version | head -1")


def torch_yolo():
    import torch
    with gpu_job("env_torch_matmul"):
        x = torch.randn(8192, 8192, device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            y = x @ x
        torch.cuda.synchronize()
        dt = time.time() - t0
        REPORT["torch"] = f"{torch.__version__} cuda={torch.version.cuda} matmul 8192^2 x10: {dt:.2f}s ({10*2*8192**3/dt/1e12:.1f} TFLOPS fp32)"
        REPORT["torch_peak_mib"] = int(torch.cuda.max_memory_allocated() / 2**20)
        del x, y
        torch.cuda.empty_cache()
    from ultralytics import YOLO
    wdir = ROOT / "assets" / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    out = {}
    with gpu_job("env_yolo"):
        for name in ("yolo11m.pt", "yolo11x.pt"):
            m = YOLO(str(wdir / name)) if (wdir / name).exists() else YOLO(name)
            if not (wdir / name).exists() and Path(name).exists():
                shutil.move(name, wdir / name)
                m = YOLO(str(wdir / name))
            img = "https://ultralytics.com/images/bus.jpg"
            m.predict(img, imgsz=640, verbose=False, device=0)  # warmup
            t0 = time.time()
            r = m.predict(img, imgsz=640, verbose=False, device=0)[0]
            names = [m.names[int(c)] for c in r.boxes.cls.tolist()]
            out[name] = f"{(time.time()-t0)*1000:.0f} ms, detected {names.count('person')} person / {names.count('bus')+names.count('truck')} vehicle"
        import torch
        REPORT["yolo_peak_mib"] = int(torch.cuda.max_memory_allocated() / 2**20)
    REPORT["yolo"] = out


def blender():
    script = ROOT / "tools" / "blender_smoke.py"
    res = {}
    for eng, backend in (("EEVEE", ""), ("CYCLES", "OPTIX"), ("CYCLES", "CUDA")):
        with gpu_job(f"env_blender_{eng}_{backend}"):
            t0 = time.time()
            o = sh(f"blender -b -noaudio -P {script} -- {eng} {ROOT/'logs'/('smoke_'+eng.lower()+'.png')} {backend} 2>&1 | grep -E 'SMOKE|OPTIX_ERROR' | tail -1")
            res[f"{eng} {backend}".strip()] = f"{time.time()-t0:.1f}s wall · {o[:160]}"
    REPORT["blender_smoke"] = res
    REPORT["mpfb"] = sh("blender -b -noaudio --python-expr \"import addon_utils,bpy; m=[x for x in addon_utils.modules() if 'mpfb' in x.__name__]; print('MPFB', [x.__name__ for x in m], [addon_utils.check(x.__name__) for x in m])\" 2>&1 | grep MPFB | tail -1")


if __name__ == "__main__":
    system()
    torch_yolo()
    blender()
    p("logs/env_report.json").write_text(json.dumps(REPORT, indent=1))
    print("=" * 72)
    for k, v in REPORT.items():
        print(f"{k:16s} {v}")
    print("=" * 72)
