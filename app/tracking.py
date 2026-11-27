"""Stops flicker: per tracked instrument, vote on the class over recent frames, smooth the
angle, and keep a tool for a few frames when the detector briefly misses it."""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import replace

from app.state import Detection


class TrackSmoother:
    def __init__(self, window: int = 8, hold_frames: int = 4, angle_alpha: float = 0.4):
        self.window, self.hold, self.alpha = window, hold_frames, angle_alpha
        self.votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=window))
        self.angle: dict[int, tuple[float, float]] = {}  # unit vector of 2*angle (works for axes too)
        self.last: dict[int, tuple[Detection, int]] = {}  # last detection, frames since seen

    def reset(self) -> None:
        self.votes.clear()
        self.angle.clear()
        self.last.clear()

    def update(self, dets: list[Detection]) -> list[Detection]:
        out = []
        seen = set()
        for d in dets:
            seen.add(d.track_id)
            self.votes[d.track_id].append((d.class_name, d.confidence))
            score: dict[str, float] = defaultdict(float)
            for cls, conf in self.votes[d.track_id]:
                score[cls] += conf
            cls = max(score, key=score.get)
            conf = score[cls] / len(self.votes[d.track_id])
            angle = d.angle_deg
            if angle is not None:
                # smooth on the doubled angle so an axis (undirected) doesn't flip between a and a+180
                k = 1 if d.angle_directed else 2
                vx, vy = math.cos(math.radians(k * angle)), math.sin(math.radians(k * angle))
                px, py = self.angle.get(d.track_id, (vx, vy))
                sx, sy = px + self.alpha * (vx - px), py + self.alpha * (vy - py)
                self.angle[d.track_id] = (sx, sy)
                angle = math.degrees(math.atan2(sy, sx)) / k
            sd = replace(d, class_name=cls, confidence=conf, angle_deg=angle)
            self.last[d.track_id] = (sd, 0)
            out.append(sd)
        for tid, (d, missed) in list(self.last.items()):
            if tid in seen:
                continue
            if missed + 1 > self.hold:
                self.last.pop(tid)
                self.votes.pop(tid, None)
                self.angle.pop(tid, None)
            else:
                self.last[tid] = (d, missed + 1)
                out.append(d)
        return out
