"""DefectChecker interface. Receives Detection.crop (+ mask). Future: PatchCore / AnomalyDINO / VLM."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.state import Detection


@dataclass
class DefectResult:
    status: str  # not_checked | ok | defect
    reason: str = ""
    score: float | None = None


class DefectChecker(ABC):
    @abstractmethod
    def check(self, det: Detection) -> DefectResult: ...


def create_defect_checker(settings: dict, detector) -> DefectChecker:
    """defects.type: auto (mock damage with mock tools; trained anomaly model if present) | anomaly | off."""
    from app.config import ROOT
    from app.detectors.mock import MockDetector

    cfg = settings.get("defects", {})
    kind = cfg.get("type", "auto")
    path = ROOT / cfg.get("model", "weights/anomaly.npz")
    if kind == "off":
        from app.defects.stub import StubDefectChecker
        return StubDefectChecker()
    if isinstance(detector, MockDetector):
        from app.defects.mock import MockDefectChecker
        return MockDefectChecker(detector)
    if path.exists():
        from app.defects.anomaly import AnomalyDefectChecker
        return AnomalyDefectChecker(path, cfg.get("period_s", 2.0))
    from app.defects.stub import StubDefectChecker
    return StubDefectChecker()
