"""Stage 4 (detector): fine-tune YOLO11 on rendered stills auto-labelled from object-index masks.

Classes: 0 forklift (body + forks), 1 pallet (load on the forks + staging/trailer pallet units), 2 person.
Data: data/renders/stills/<id>/ (TRAIN-split scenarios only, disjoint from the rendered test clips).
Validation = held-out scenarios shot only from held-out cameras (cam_X, cam_DF), all lights incl. dim
(see tools/select_render_set.py). Reported: mAP50 / mAP50-95 overall and per class, and on the dim (night) subset.

    python perception/finetune.py build                      # -> data/yolo/{images,labels}/{train,val}, data.yaml
    python perception/finetune.py train [--epochs 60]        # -> models/headstart_fl.pt, outputs/detector_finetune.json
    python perception/finetune.py --bench / --bench-infer    # Stage-0 GPU benchmark jobs
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NAMES = ["forklift", "pallet", "person"]
YOLO_DIR = ROOT / "data" / "yolo"


def _write_label(path: Path, boxes, W, H):
    lines = []
    for cls, x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        lines.append(f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def build(root: Path = YOLO_DIR) -> dict:
    sset = json.loads((ROOT / "data" / "stills_set.json").read_text())
    split_of = {int(e["id"]): e["split_det"] for e in sset["entries"]}
    if root.exists():
        shutil.rmtree(root)
    stats = {"train": 0, "val": 0, "val_dim": 0, "boxes": {n: 0 for n in NAMES}, "scenarios": 0}
    val_dim = []
    for meta_p in sorted((ROOT / "data" / "renders" / "stills").glob("*/meta.json")):
        m = json.loads(meta_p.read_text())
        sid = int(m["scenario_id"])
        if sid not in split_of or m.get("split") != "train":
            continue
        sp = split_of[sid]
        stats["scenarios"] += 1
        for s in m["stills"]:
            img = meta_p.parent / "rgb" / f"{s['stem']}.jpg"
            if not img.exists():
                continue
            (root / "images" / sp).mkdir(parents=True, exist_ok=True)
            (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
            dst = root / "images" / sp / img.name
            try:
                os.link(img, dst)
            except OSError:
                shutil.copy(img, dst)
            n = _write_label(root / "labels" / sp / f"{s['stem']}.txt", s["yolo"], 960, 540)
            for b in s["yolo"]:
                stats["boxes"][NAMES[b[0]]] += 1
            stats[sp] += 1
            if sp == "val" and s["light"] == "dim":
                val_dim.append(str(dst))
                stats["val_dim"] += 1
    (root / "val_dim.txt").write_text("\n".join(val_dim) + "\n")
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n")
    (root / "data_dim.yaml").write_text(f"path: {root}\ntrain: images/train\nval: {root / 'val_dim.txt'}\n"
                                        f"names: {NAMES}\n")
    (root / "stats.json").write_text(json.dumps(stats, indent=1))
    print("dataset", stats)
    return stats


def _metrics(res) -> dict:
    b = res.box
    out = {"mAP50": float(b.map50), "mAP50_95": float(b.map), "precision": float(b.mp), "recall": float(b.mr),
           "per_class": {}}
    idx = list(getattr(b, "ap_class_index", range(len(NAMES))))
    for k, ci in enumerate(idx):
        out["per_class"][NAMES[int(ci)]] = {"AP50": float(b.ap50[k]), "AP50_95": float(b.ap[k]),
                                            "P": float(b.p[k]), "R": float(b.r[k])}
    return out


def train(epochs: int, imgsz: int, base: str, batch: int, use_slot=True, weights_out="models/headstart_fl.pt",
          metrics_out="outputs/detector_finetune.json", run_name="fl"):
    from ultralytics import YOLO
    stats = json.loads((YOLO_DIR / "stats.json").read_text())
    run_dir = ROOT / "data" / "yolo_runs"
    t0 = time.time()

    def _train():
        m = YOLO(str(ROOT / "assets" / "weights" / base))
        m.train(data=str(YOLO_DIR / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, device=0, workers=4,
                patience=15, project=str(run_dir), name=run_name, exist_ok=True, verbose=False, plots=False,
                hsv_v=0.5, hsv_s=0.5, degrees=0.0, mosaic=1.0, close_mosaic=8, cos_lr=True, seed=0)

    if use_slot:
        from tools.gpu_queue import gpu_slot
        with gpu_slot("yolo_finetune", 6800, name=f"yolo_finetune_{base}_{imgsz}"):
            _train()
    else:
        _train()
    best = run_dir / run_name / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / weights_out)
    t_train = time.time() - t0
    m = YOLO(str(ROOT / weights_out))
    r_all = m.val(data=str(YOLO_DIR / "data.yaml"), imgsz=imgsz, batch=8, device=0, verbose=False, plots=False,
                  project=str(run_dir), name="val_all", exist_ok=True)
    r_dim = m.val(data=str(YOLO_DIR / "data_dim.yaml"), imgsz=imgsz, batch=8, device=0, verbose=False, plots=False,
                  project=str(run_dir), name="val_dim", exist_ok=True)
    va, vd = _metrics(r_all), _metrics(r_dim)
    out = {"map50": va["mAP50"], "map50_95": va["mAP50_95"],
           "per_class_map50": {k: v["AP50"] for k, v in va["per_class"].items()},
           "dim_light_map50": vd["mAP50"], "dim_light_per_class_map50": {k: v["AP50"] for k, v in vd["per_class"].items()},
           "n_train": stats["train"], "n_val": stats["val"], "n_val_dim": stats["val_dim"],
           "base": base, "imgsz": imgsz, "epochs": epochs, "batch": batch, "train_s": round(t_train, 1),
           "classes": NAMES, "dataset": stats,
           "val_definition": "held-out scenarios (TRAIN split, disjoint from rendered test clips) shot only from "
                             "held-out cameras cam_X + cam_DF; all lights",
           "val_all": va, "val_dim_night": vd,
           "weights": weights_out, "note": "SIMULATED data: sim-trained detector on sim validation "
                                                         "images; not a claim about real CCTV"}
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / metrics_out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("val_all", "val_dim_night")}, indent=1))


# ----------------------------------------------------------------------------- benchmark helpers

def _bench_dataset() -> Path:
    """Tiny YOLO set from the benchmark render clips (render_checks/*/*bench*/boxes.json)."""
    root = ROOT / "data" / "yolo_bench"
    if root.exists():
        shutil.rmtree(root)
    n = 0
    for bj in sorted((ROOT / "data" / "render_checks").glob("*/*/*bench*/boxes.json")):
        d = bj.parent
        b = json.loads(bj.read_text())
        for fr in b["frames"]:
            img = d / "rgb" / f"{fr['i']:06d}.jpg"
            if not img.exists():
                continue
            for sp in ("train", "val"):
                (root / "images" / sp).mkdir(parents=True, exist_ok=True)
                (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
                stem = f"{d.name}_{fr['i']:06d}"
                shutil.copy(img, root / "images" / sp / f"{stem}.jpg")
                _write_label(root / "labels" / sp / f"{stem}.txt", fr["yolo"], 960, 540)
            n += 1
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n")
    print("bench images", n)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="train", choices=["build", "train"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", default="yolo11m.pt")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-infer", action="store_true")
    ap.add_argument("--no-gpu-slot", action="store_true")
    ap.add_argument("--weights-out", default="models/headstart_fl.pt")
    ap.add_argument("--metrics-out", default="outputs/detector_finetune.json")
    ap.add_argument("--run-name", default="fl")
    a = ap.parse_args()
    if a.bench:
        from ultralytics import YOLO
        root = _bench_dataset()
        m = YOLO(str(ROOT / "assets" / "weights" / a.base))
        m.train(data=str(root / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=4,
                project=str(ROOT / "data" / "yolo_runs"), name="bench", exist_ok=True, verbose=False, plots=False,
                val=False)
        return
    if a.bench_infer:
        from ultralytics import YOLO
        imgs = sorted((ROOT / "data" / "render_checks").glob("*/*/*bench*/rgb/*.jpg"))[:200]
        m = YOLO(str(ROOT / "assets" / "weights" / "yolo11x.pt"))
        t0 = time.time()
        for i in range(0, len(imgs), 16):
            m.predict([str(p) for p in imgs[i:i + 16]], imgsz=960, device=0, verbose=False)
        print(f"inference {len(imgs)} imgs {time.time() - t0:.1f}s")
        return
    if a.cmd == "build":
        build()
    else:
        build()
        train(a.epochs, a.imgsz, a.base, a.batch, use_slot=not a.no_gpu_slot, weights_out=a.weights_out,
              metrics_out=a.metrics_out, run_name=a.run_name)


if __name__ == "__main__":
    main()
