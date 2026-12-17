"""Detection + tracking + compliance loop for one video source."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from . import alerts
from .clips import ClipRecorder
from .compliance import Det, ViolationTracker, assess
from .db import DB

log = logging.getLogger("ppe.pipeline")

GREEN, RED, BLUE, ORANGE = (60, 190, 60), (40, 40, 230), (210, 160, 20), (0, 140, 255)


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.version = 0
        self.fps = 0.0
        self.people = 0
        self.violating = 0
        self.source_ok = False

    def publish(self, jpeg, fps, people, violating):
        with self.lock:
            self.jpeg, self.fps, self.people, self.violating = jpeg, fps, people, violating
            self.source_ok = True
            self.version += 1


def _open(source):
    src = int(source) if str(source).isdigit() else source
    return cv2.VideoCapture(src), not (isinstance(src, int) or "://" in str(src))


class Pipeline:
    def __init__(self, cfg: dict, source, db: DB, state: SharedState):
        self.cfg, self.source, self.db, self.state = cfg, source, db, state
        c = cfg["classes"]
        self.role_of = {v.lower(): k for k, v in c.items()}
        self.required = cfg["required_ppe"]

    def _detections(self, res):
        dets = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(cls)
        for b, p, k, i in zip(xyxy, conf, cls, ids):
            role = self.role_of.get(str(res.names[k]).lower())
            if role:
                dets.append(Det(role, float(p), tuple(float(v) for v in b), None if i is None else int(i)))
        return dets

    def _draw(self, frame, dets, bad: dict[int, list[str]], persons):
        for d in dets:
            if d.role == "person":
                continue
            x1, y1, x2, y2 = map(int, d.box)
            col = ORANGE if d.role.startswith("no_") else BLUE
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
            cv2.putText(frame, d.role.replace("_", " "), (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        for p in persons:
            x1, y1, x2, y2 = map(int, p.box)
            missing = bad.get(p.track_id, [])
            col = RED if missing else GREEN
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            label = f"#{p.track_id}" + (" missing: " + ", ".join(missing) if missing else " ok")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def run(self, stop: threading.Event):
        from ultralytics import YOLO

        cfg, m = self.cfg, self.cfg["model"]
        model = YOLO(m["weights"])
        clips_dir = Path(cfg["clips"]["dir"])
        clips_dir.mkdir(parents=True, exist_ok=True)
        comp = cfg["compliance"]
        fps_ema = 0.0

        while not stop.is_set():
            cap, is_file = _open(self.source)
            if not cap.isOpened():
                self.state.source_ok = False
                log.error("cannot open source %s, retrying", self.source)
                time.sleep(3)
                continue
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            recorder = ClipRecorder(src_fps, cfg["clips"]["pre_s"], cfg["clips"]["post_s"])
            tracker = ViolationTracker(comp["min_frames"], comp["cooldown_s"], comp["forget_after"])
            model.predictor = None  # reset tracker state for a fresh stream
            frame_idx = 0

            while not stop.is_set():
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                res = model.track(
                    frame, persist=True, tracker=cfg["tracker"], imgsz=m["imgsz"],
                    conf=m["conf"], iou=m["iou"], device=m["device"], half=m["half"], verbose=False,
                )[0]
                dets = self._detections(res)
                persons = [d for d in dets if d.role == "person" and d.track_id is not None]
                gear = [d for d in dets if d.role != "person"]
                assessments = {p.track_id: assess(p.box, gear, self.required) for p in persons}
                events = tracker.update(frame_idx, time.time(), assessments)
                bad = {p.track_id: tracker.violating(p.track_id) for p in persons}

                self._draw(frame, dets, bad, persons)
                cv2.putText(frame, f"{fps_ema:4.1f} FPS", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
                recorder.push(frame)

                for tid, item in events:
                    name = f"{datetime.now():%Y%m%d_%H%M%S}_id{tid}_{item}"
                    clip, snap = clips_dir / f"{name}.mp4", clips_dir / f"{name}.jpg"
                    cv2.imwrite(str(snap), frame)
                    recorder.trigger(str(clip), frame)
                    self.db.add(cfg["camera"], tid, item, clip.name, snap.name)
                    alerts.send(
                        {"camera": cfg["camera"], "track_id": tid, "item": item,
                         "time": datetime.now().isoformat(timespec="seconds"), "clip": clip.name},
                        cfg["alerts"].get("webhook_url"),
                    )

                ok_j, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                dt = max(time.time() - t0, 1e-6)
                fps_ema = 1 / dt if fps_ema == 0 else 0.9 * fps_ema + 0.1 / dt
                if ok_j:
                    self.state.publish(jpg.tobytes(), fps_ema, len(persons),
                                       sum(1 for v in bad.values() if v))
                if is_file and cfg["source"]["realtime"]:
                    time.sleep(max(0.0, 1 / src_fps - (time.time() - t0)))

            recorder.close()
            cap.release()
            if is_file and not cfg["source"]["loop"]:
                break
