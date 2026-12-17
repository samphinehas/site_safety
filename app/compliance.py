"""PPE-to-person association and temporal violation logic (no heavy deps)."""
from __future__ import annotations

from dataclasses import dataclass

# Vertical band of the person box (fractions of height) where each item is expected.
REGIONS = {"helmet": (0.0, 0.40), "vest": (0.15, 0.70), "mask": (0.0, 0.35)}
NEGATIVE = {"helmet": "no_helmet", "vest": "no_vest", "mask": "no_mask"}
MARGIN = 0.08


@dataclass
class Det:
    role: str
    conf: float
    box: tuple  # x1, y1, x2, y2
    track_id: int | None = None


def _inside(person: tuple, box: tuple, band: tuple) -> bool:
    px1, py1, px2, py2 = person
    w, h = px2 - px1, py2 - py1
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (
        px1 - MARGIN * w <= cx <= px2 + MARGIN * w
        and py1 + (band[0] - MARGIN) * h <= cy <= py1 + (band[1] + MARGIN) * h
    )


def assess(person: tuple, dets: list[Det], required: list[str]) -> dict[str, str]:
    """Return {item: 'ok' | 'missing' | 'unknown'} for one person."""
    out = {}
    for item in required:
        band = REGIONS[item]
        pos = [d.conf for d in dets if d.role == item and _inside(person, d.box, band)]
        neg = [d.conf for d in dets if d.role == NEGATIVE[item] and _inside(person, d.box, band)]
        if pos and (not neg or max(pos) >= max(neg)):
            out[item] = "ok"
        elif neg:
            out[item] = "missing"
        else:
            out[item] = "unknown"  # occluded / not detected: no evidence either way
    return out


class ViolationTracker:
    """Debounces per-frame assessments into alert events per (track, item)."""

    def __init__(self, min_frames: int = 8, cooldown_s: float = 30, forget_after: int = 90):
        self.min_frames = min_frames
        self.cooldown_s = cooldown_s
        self.forget_after = forget_after
        self.miss: dict[tuple, int] = {}
        self.last_alert: dict[tuple, float] = {}
        self.last_seen: dict[int, int] = {}

    def update(self, frame_idx: int, now: float, assessments: dict[int, dict[str, str]]):
        events = []
        for tid, items in assessments.items():
            self.last_seen[tid] = frame_idx
            for item, status in items.items():
                key = (tid, item)
                if status == "ok":
                    self.miss[key] = 0
                elif status == "missing":
                    self.miss[key] = self.miss.get(key, 0) + 1
                    if self.miss[key] >= self.min_frames and (
                        now - self.last_alert.get(key, -1e18) >= self.cooldown_s
                    ):
                        self.last_alert[key] = now
                        events.append((tid, item))
        for tid in [t for t, f in self.last_seen.items() if frame_idx - f > self.forget_after]:
            del self.last_seen[tid]
            for k in [k for k in self.miss if k[0] == tid]:
                del self.miss[k]
            for k in [k for k in self.last_alert if k[0] == tid]:
                del self.last_alert[k]
        return events

    def violating(self, tid: int) -> list[str]:
        return [k[1] for k, v in self.miss.items() if k[0] == tid and v >= self.min_frames]
