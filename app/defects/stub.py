from app.defects.base import DefectChecker, DefectResult
from app.state import Detection


class StubDefectChecker(DefectChecker):
    """Defect detection is future work: every tool is reported as not checked."""

    def check(self, det: Detection) -> DefectResult:
        return DefectResult("not_checked")
