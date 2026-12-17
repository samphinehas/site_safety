"""Ring-buffered clip recorder: saves a few seconds before and after an event."""
from __future__ import annotations

import collections
import logging
import os
import shutil
import subprocess
import threading

import cv2
import numpy as np

log = logging.getLogger("ppe.clips")


def _finalize(path: str):
    """Re-encode to H.264 so browsers can play the clip (needs ffmpeg)."""
    if not shutil.which("ffmpeg"):
        return
    tmp = path + ".tmp.mp4"
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
        capture_output=True,
    )
    if r.returncode == 0:
        os.replace(tmp, path)
    elif os.path.exists(tmp):
        os.remove(tmp)


class ClipRecorder:
    def __init__(self, fps: float, pre_s: float, post_s: float):
        self.fps = fps or 25.0
        self.post_frames = int(self.fps * post_s)
        self.buffer = collections.deque(maxlen=max(1, int(self.fps * pre_s)))
        self.active: list[list] = []  # [writer, remaining, path]

    def push(self, frame: np.ndarray):
        for item in list(self.active):
            item[0].write(frame)
            item[1] -= 1
            if item[1] <= 0:
                item[0].release()
                self.active.remove(item)
                threading.Thread(target=_finalize, args=(item[2],), daemon=True).start()
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.buffer.append(buf)

    def trigger(self, path: str, frame: np.ndarray):
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not writer.isOpened():
            log.error("could not open writer for %s", path)
            return
        for buf in self.buffer:
            writer.write(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        self.active.append([writer, self.post_frames, path])

    def close(self):
        for writer, _, path in self.active:
            writer.release()
        self.active.clear()
