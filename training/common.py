"""Shared paths and file formats for the data pipeline.

data/captures/<session>/meta.json        what was recorded (kind, class, lighting, camera, calibration)
data/captures/<session>/frames/*.jpg     the frames
data/labels/<session>/<frame>.json       {"status": auto|reviewed|rejected, "instances": [{cls, poly, src}]}
data/datasets/<name>/                    YOLO-seg export (images/, labels/, data.yaml)
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import ROOT, load_instruments

DATA = Path(os.environ.get("SURGTRAY_DATA", ROOT / "data"))  # override for tests
CAPTURES = DATA / "captures"
LABELS = DATA / "labels"
DATASETS = DATA / "datasets"

KINDS = ("single", "mixed", "empty", "test")


def class_names() -> list[str]:
    """Fixed class order for every dataset and model: instrument ids, sorted."""
    return sorted(load_instruments())


@dataclass
class SessionMeta:
    session: str
    kind: str  # single | mixed | empty | test
    classes: list[str] = field(default_factory=list)  # single: exactly one
    lighting: str = "default"
    camera: str = "0"
    tray: str = ""
    notes: str = ""
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    frame_size: list[int] = field(default_factory=list)
    calibration: list[list[float]] | None = None  # tray corners px (TL, TR, BR, BL), if calibrated

    @property
    def dir(self) -> Path:
        return CAPTURES / self.session

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, session: str) -> "SessionMeta":
        return cls(**json.loads((CAPTURES / session / "meta.json").read_text()))


def sessions(kind: str | None = None) -> list[SessionMeta]:
    out = []
    for p in sorted(CAPTURES.glob("*/meta.json")):
        m = SessionMeta.load(p.parent.name)
        if kind is None or m.kind == kind:
            out.append(m)
    return out


def frames(session: str) -> list[Path]:
    return sorted((CAPTURES / session / "frames").glob("*.jpg"))


def label_path(session: str, frame: Path | str) -> Path:
    return LABELS / session / (Path(frame).stem + ".json")


def load_label(session: str, frame: Path | str) -> dict[str, Any] | None:
    p = label_path(session, frame)
    return json.loads(p.read_text()) if p.exists() else None


def save_label(session: str, frame: Path | str, label: dict[str, Any]) -> None:
    p = label_path(session, frame)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(label))


def mask_to_poly(mask: np.ndarray, eps: float = 1.0) -> list[list[float]] | None:
    """Largest outer contour of a mask as a polygon (pixel coords)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), eps, True).reshape(-1, 2)
    return c.astype(float).tolist() if len(c) >= 3 else None


def poly_to_mask(poly: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(poly)).astype(np.int32)], 1)
    return m.astype(bool)
