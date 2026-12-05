"""Shared helpers: config, paths, GPU lock, VRAM logging."""
from __future__ import annotations

import contextlib
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # many worker processes: keep LightGBM / BLAS single-threaded

import yaml

ROOT = Path(__file__).resolve().parent
GPU_LOCK = Path("/tmp/headstart_gpu.lock")


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(path.read_text())
    overlay = os.environ.get("HEADSTART_CONFIG")
    if overlay and Path(overlay).exists():          # e.g. configs/quick.yaml for the smoke-test pipeline
        cfg = _merge(cfg, yaml.safe_load(Path(overlay).read_text()) or {})
    cal = ROOT / "configs" / "noise_calibrated.yaml"
    if cal.exists():
        cfg["noise_calibrated"] = yaml.safe_load(cal.read_text())
    return cfg


def p(rel: str | Path) -> Path:
    """Repo-relative path, created parent dirs."""
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _gpu_mem_used_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return -1


def _acquire_slot():
    """GPU lock with N slots (HEADSTART_GPU_SLOTS, default 1 = strictly one GPU job at a time)."""
    n = max(1, int(os.environ.get("HEADSTART_GPU_SLOTS", "1")))
    paths = [GPU_LOCK] + [GPU_LOCK.with_name(f"{GPU_LOCK.name}.{k}") for k in range(1, n)]
    while True:
        for pth in paths:
            pth.touch(exist_ok=True)
            fh = open(pth, "r+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        time.sleep(0.5)


@contextlib.contextmanager
def gpu_job(name: str, poll_s: float = 0.5):
    """GPU lock (slot-based) + peak VRAM logging to logs/vram.csv."""
    with _acquire_slot() as fh:
        peak = [_gpu_mem_used_mib()]
        stop = threading.Event()

        def watch():
            while not stop.is_set():
                peak[0] = max(peak[0], _gpu_mem_used_mib())
                stop.wait(poll_s)

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        t0 = time.time()
        try:
            yield
        finally:
            stop.set()
            th.join(timeout=2)
            log = p("logs/vram.csv")
            new = not log.exists()
            with open(log, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "job", "seconds", "peak_vram_mib"])
                w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), name, f"{time.time()-t0:.1f}", peak[0]])
            fcntl.flock(fh, fcntl.LOCK_UN)


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), default=_np_default))
    os.replace(tmp, path)


def _np_default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
