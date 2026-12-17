"""Fine-tune YOLOv8 on a PPE dataset. Usage: python train.py --data data.yaml"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data.yaml")
ap.add_argument("--model", default="yolov8s.pt")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default=None)
a = ap.parse_args()

model = YOLO(a.model)
results = model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                      device=a.device, project="runs", name="ppe", patience=20)
best = Path(results.save_dir) / "weights" / "best.pt"
Path("weights").mkdir(exist_ok=True)
shutil.copy(best, "weights/ppe_best.pt")
print("Saved weights/ppe_best.pt")
