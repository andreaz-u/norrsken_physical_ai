"""Detector: YOLO11 fine-tuned on our renders (classes forklift, pallet, person); falls back to a COCO model
(person; forklift ~ truck/car). Ultralytics is AGPL-3.0."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hsutil import ROOT

FT = ROOT / "models" / "headstart_fl.pt"


class Detector:
    def __init__(self, weights: str | None = None, imgsz: int | None = None, conf: float = 0.10, device=0, batch: int = 16):
        from ultralytics import YOLO
        w = Path(weights) if weights else FT
        if not w.exists():
            alt = ROOT / "assets" / "weights" / (weights or "yolo11x.pt")
            w = alt if alt.exists() else Path(weights or "yolo11x.pt")
        self.model = YOLO(str(w))
        names = {int(k): v for k, v in self.model.names.items()}
        self.cls = {"person": [k for k, v in names.items() if v == "person"],
                    "forklift": [k for k, v in names.items() if v in ("forklift",)] or
                                [k for k, v in names.items() if v in ("truck", "car")],
                    "pallet": [k for k, v in names.items() if v == "pallet"]}
        trained = (getattr(self.model, "ckpt", None) or {}).get("train_args", {}) or {}
        tr_imgsz = trained.get("imgsz", 640)
        self.imgsz = imgsz or (tr_imgsz if isinstance(tr_imgsz, int) else 640)
        self.conf, self.device, self.batch = conf, device, batch
        self.name = f"{w.stem}@{self.imgsz}"

    def detect(self, frames: list) -> list[dict]:
        out = []
        allc = sum(self.cls.values(), [])
        for i in range(0, len(frames), self.batch):
            res = self.model.predict(frames[i:i + self.batch], imgsz=self.imgsz, conf=self.conf, device=self.device,
                                     classes=allc, verbose=False)
            for r in res:
                b = r.boxes
                xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
                sc = b.conf.cpu().numpy() if len(b) else np.zeros(0)
                cl = b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)
                d = {}
                for k, ids in self.cls.items():
                    m = np.isin(cl, ids)
                    d[f"{k}_xyxy"], d[f"{k}_conf"] = xyxy[m], sc[m]
                out.append(d)
        return out
