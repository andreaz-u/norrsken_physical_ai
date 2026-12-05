#!/usr/bin/env python3
"""Headstart end-to-end pipeline (resumable).

    python run_all.py                    # every stage, skipping stages whose .done marker matches the config hash
    python run_all.py --quick            # 10 scenarios, tiny budgets: smoke test of the whole chain
    python run_all.py --from evaluate    # re-run from a stage
    python run_all.py --only hunt,site

Stages: env sample world render finetune perceive state zones train evaluate outcomes hunt site explain viz numbers
        video package
GPU stages (render, finetune, perceive, video) run on the GPU server; the rest run anywhere with the venv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def sh(cmd, env=None):
    print(f"  $ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT), **(env or {})})
    if r.returncode:
        raise SystemExit(f"stage command failed ({r.returncode}): {cmd}")


def stages(q: bool):
    n = "--n 10" if q else ""
    lim = "--limit 10" if q else ""
    hb = 60 if q else 6000
    return [
        ("env", [f"{PY} tools/env_check.py"]),
        ("sample", [f"{PY} -m sim.sampler {'--quick' if q else ''}", f"{PY} -m viz.plan --check"]),
        ("world", [f"{PY} tools/contact_sheet.py {'--quick' if q else ''}"]),
        ("render", [f"{PY} tools/select_render_set.py {'--quick' if q else ''}",
                    f"{PY} tools/render_queue.py --set data/render_set.json {'--limit 2' if q else ''}",
                    f"{PY} tools/render_queue.py stills {'--limit 4' if q else ''}"]),
        ("finetune", [f"{PY} -m perception.finetune {'--quick' if q else ''}"]),
        ("perceive", [f"{PY} -m perception.run {'--quick' if q else ''}"]),
        ("state", [f"{PY} -m perception.noise_calibration"]),
        ("zones", [f"{PY} -m eval.zone_quality --noisy 0 {lim}", f"{PY} -m eval.zone_quality --noisy 1 {lim}"]),
        ("train", [f"{PY} -m predict.train"]),
        ("evaluate", [f"{PY} -m eval.evaluate {lim}"]),
        ("outcomes", [f"{PY} -m eval.outcome {lim}"]),
        ("hunt", [f"{PY} -m hunt.map_elites --mode random --budget {hb} --seed 101 --tag C_random",
                  f"{PY} -m hunt.map_elites --mode mapelites --budget {hb} --seed 202 --tag C_hunt",
                  f"{PY} -m hunt.retrain --tag C_hunt", f"{PY} -m eval.evaluate --only cp {lim}",
                  f"{PY} -m hunt.map_elites --mode mapelites --budget {hb} --seed 303 --strategy Cp --model entry_Cp --tag Cp_hunt"]),
        ("site", [f"{PY} site/danger_map.py", f"{PY} site/interventions.py"]),
        ("explain", [f"{PY} -m predict.explain", f"{PY} -m eval.perception_eval"]),
        ("viz", [f"{PY} -m viz.charts", f"{PY} -m viz.hero --make", f"{PY} tools/render_heroes.py",
                 f"{PY} -m viz.hero --overlays --replay --stills {'--quick' if q else ''}"]),
        ("numbers", [f"{PY} -m eval.numbers", f"{PY} -m eval.report"]),
        ("video", [f"{PY} -m video.vo --script", f"{PY} -m video.vo --process", f"{PY} -m video.build {'--quick' if q else ''}"]),
        ("package", [f"{PY} tools/package.py"]),
    ]


def cfg_hash() -> str:
    h = hashlib.sha1()
    for f in sorted((ROOT / "configs").glob("*.yaml")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.quick:
        os.environ["HEADSTART_CONFIG"] = str(ROOT / "configs" / "quick.yaml")
    done = ROOT / ".done"
    done.mkdir(exist_ok=True)
    hsh = cfg_hash() + ("-quick" if a.quick else "")
    st = stages(a.quick)
    names = [s for s, _ in st]
    sel = set(a.only.split(",")) if a.only else set(names[names.index(a.start):] if a.start else names)
    log = []
    t_all = time.time()
    for name, cmds in st:
        if name not in sel:
            continue
        mark = done / f"{name}.done"
        if mark.exists() and mark.read_text().strip() == hsh and not a.force and not a.start and not a.only:
            print(f"[skip] {name}")
            continue
        print(f"[stage] {name}", flush=True)
        t0 = time.time()
        for c in cmds:
            sh(c)
        mark.write_text(hsh)
        log.append(dict(stage=name, s=round(time.time() - t0, 1)))
    out = ROOT / "logs" / ("quick_run.json" if a.quick else "run_all.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(stages=log, total_s=round(time.time() - t_all, 1), config_hash=hsh), indent=1))
    print(f"done in {time.time() - t_all:.0f} s -> {out}")


if __name__ == "__main__":
    main()
