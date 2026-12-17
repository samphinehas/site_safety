"""FastAPI dashboard server. Run: python -m app.server --source video.mp4"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .db import DB
from .pipeline import Pipeline, SharedState

STATIC = Path(__file__).parent / "static"


def create_app(cfg: dict, source) -> FastAPI:
    db, state, stop = DB(cfg["db"]), SharedState(), threading.Event()
    Path(cfg["clips"]["dir"]).mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app):
        t = threading.Thread(target=Pipeline(cfg, source, db, state).run, args=(stop,), daemon=True)
        t.start()
        yield
        stop.set()

    app = FastAPI(title="PPE Compliance", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return {"camera": cfg["camera"], "fps": round(state.fps, 1), "people": state.people,
                "violating": state.violating, "online": state.source_ok}

    @app.get("/api/stats")
    def stats():
        return db.stats()

    @app.get("/api/violations")
    def violations(limit: int = 50):
        return db.recent(min(limit, 200))

    @app.get("/stream.mjpg")
    def stream():
        def gen():
            last = -1
            while True:
                with state.lock:
                    jpg, ver = state.jpeg, state.version
                if jpg is None or ver == last:
                    time.sleep(0.02)
                    continue
                last = ver
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    app.mount("/clips", StaticFiles(directory=cfg["clips"]["dir"]), name="clips")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, RTSP/HTTP URL, or webcam index")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--weights")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(open(a.config))
    if a.weights:
        cfg["model"]["weights"] = a.weights
    uvicorn.run(create_app(cfg, a.source), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
