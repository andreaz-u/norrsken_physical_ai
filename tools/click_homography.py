"""Click 4 floor points with known positions (chalk marks, tape-measured) on the first frame of a real clip.

    python tools/click_homography.py data/real/r1_01.mp4 --world "0,0 5,0 5,3 0,3"
    -> data/real/r1_01.homography.json  (image px -> floor metres)
Click the points in the same order as --world. Needs a display (run on the laptop).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--world", required=True, help='"x,y x,y x,y x,y" in metres, same order as the clicks')
    a = ap.parse_args()
    W = np.array([[float(v) for v in s.split(",")] for s in a.world.split()], np.float32)
    cap = cv2.VideoCapture(a.video)
    ok, fr = cap.read()
    if not ok:
        raise SystemExit("cannot read video")
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(W):
            pts.append((x, y))
            cv2.circle(fr, (x, y), 6, (58, 162, 242), -1)
            cv2.putText(fr, f"{len(pts)}: {W[len(pts) - 1].tolist()}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 239, 242), 2)

    cv2.namedWindow("click floor points", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("click floor points", cb)
    while len(pts) < len(W):
        cv2.imshow("click floor points", fr)
        if cv2.waitKey(20) == 27:
            raise SystemExit("aborted")
    cv2.destroyAllWindows()
    H, _ = cv2.findHomography(np.array(pts, np.float32), W)
    out = Path(a.video).with_suffix(".homography.json")
    out.write_text(json.dumps(dict(image_points=pts, world_points=W.tolist(), H=H.tolist(),
                                   size=[fr.shape[1], fr.shape[0]]), indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
