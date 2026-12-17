from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

FMT = "%Y-%m-%d %H:%M:%S"


class DB:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS violations(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
                    camera TEXT, track_id INTEGER, item TEXT,
                    clip TEXT, snapshot TEXT)"""
            )
            self.conn.commit()

    def add(self, camera, track_id, item, clip, snapshot) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO violations(ts,camera,track_id,item,clip,snapshot) VALUES(?,?,?,?,?,?)",
                (datetime.now().strftime(FMT), camera, track_id, item, clip, snapshot),
            )
            self.conn.commit()
            return cur.lastrowid

    def recent(self, limit: int = 50):
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM violations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self):
        now = datetime.now()
        with self.lock:
            total = self.conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
            by_item = {
                r[0]: r[1]
                for r in self.conn.execute("SELECT item, COUNT(*) FROM violations GROUP BY item")
            }
            since = (now - timedelta(hours=24)).strftime(FMT)
            rows = self.conn.execute("SELECT ts FROM violations WHERE ts >= ?", (since,)).fetchall()
            today = self.conn.execute(
                "SELECT COUNT(*) FROM violations WHERE ts >= ?", (now.strftime("%Y-%m-%d 00:00:00"),)
            ).fetchone()[0]
        buckets = {}
        for i in range(23, -1, -1):
            buckets[(now - timedelta(hours=i)).strftime("%H:00")] = 0
        for (ts,) in rows:
            k = datetime.strptime(ts, FMT).strftime("%H:00")
            if k in buckets:
                buckets[k] += 1
        return {
            "total": total,
            "today": today,
            "by_item": by_item,
            "hourly": [{"hour": k, "count": v} for k, v in buckets.items()],
        }
