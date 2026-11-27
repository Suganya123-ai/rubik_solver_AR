"""Demo damage: mock tools marked as damaged (key X / Setup tab) are reported as defects."""
from app.defects.base import DefectChecker, DefectResult
from app.state import Detection


class MockDefectChecker(DefectChecker):
    def __init__(self, detector):
        self.detector = detector

    def check(self, det: Detection) -> DefectResult:
        tool = self.detector.get(det.track_id)
        if tool is None:
            return DefectResult("not_checked")
        return DefectResult("defect", tool.damage, 2.0) if tool.damage else DefectResult("ok")
