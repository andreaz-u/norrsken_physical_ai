"""ByteTrack (Ultralytics implementation) for people."""
from __future__ import annotations

import numpy as np


class _Dets:
    """Minimal Results-like container for ultralytics' BYTETracker (supports boolean indexing)."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)
        x1, y1, x2, y2 = self.xyxy.T
        self.xywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Dets(self.xyxy[idx], self.conf[idx])


class PersonTracker:
    """ByteTrack (Ultralytics implementation, IoU association, two-stage high/low score matching)."""

    def __init__(self, fps: float, lost_buffer_s: float = 1.0):
        from types import SimpleNamespace

        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                               new_track_thresh=0.25, track_buffer=int(round(lost_buffer_s * fps)),
                               match_thresh=0.8, fuse_score=True)
        self.bt = BYTETracker(args)  # track_buffer is in frames in this ultralytics version

    def update(self, xyxy: np.ndarray, conf: np.ndarray):
        out = self.bt.update(_Dets(xyxy, conf))
        if out is None or len(out) == 0:
            return np.zeros((0, 4)), np.zeros(0, int)
        out = np.asarray(out)
        return out[:, :4], out[:, 4].astype(int)


def truck_box(vxyxy: np.ndarray, vconf: np.ndarray):
    if len(vxyxy) == 0:
        return None
    area = (vxyxy[:, 2] - vxyxy[:, 0]) * (vxyxy[:, 3] - vxyxy[:, 1])
    return vxyxy[int(np.argmax(area))]


def count_id_switches(gt_present: np.ndarray, assigned_ids: list) -> int:
    """Number of changes in the tracker id matched to the GT person across frames where it is matched."""
    last = None
    n = 0
    for present, tid in zip(gt_present, assigned_ids):
        if not present or tid is None:
            continue
        if last is not None and tid != last:
            n += 1
        last = tid
    return n
