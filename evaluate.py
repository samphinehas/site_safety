"""Measure accuracy (mAP) and throughput (FPS) so resume numbers are your own.
Usage: python evaluate.py --data data.yaml --video sample.mp4
"""
import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="weights/ppe_best.pt")
ap.add_argument("--data", default="data.yaml")
ap.add_argument("--video")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default=None)
ap.add_argument("--half", action="store_true")
a = ap.parse_args()

model = YOLO(a.weights)
m = model.val(data=a.data, imgsz=a.imgsz, device=a.device, half=a.half, split="test")
out = {"map50": float(m.box.map50), "map50_95": float(m.box.map),
       "per_class_map50": {model.names[i]: float(v) for i, v in zip(m.box.ap_class_index, m.box.ap50)}}

if a.video:
    cap = cv2.VideoCapture(a.video)
    n, t_total = 0, 0.0
    while n < 300:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=a.imgsz,
                    device=a.device, half=a.half, verbose=False)
        if n >= 10:  # skip warm-up
            t_total += time.perf_counter() - t0
        n += 1
    if n > 10:
        out["fps_with_tracking"] = round((n - 10) / t_total, 1)

Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
