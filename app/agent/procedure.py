"""Generic step procedures for the agent core (the "platform" part of the research doc, §8).

A procedure is data (config/procedures/*.yaml): ordered steps, each with a citation into a document and
optional checks. The runner is a strict state machine: steps can't be skipped or done out of order.
Work orders (config/mock/work_orders.yaml, mocked) say which procedure applies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.config import CONFIG_DIR


@dataclass
class Step:
    id: str
    text: str
    cite: str = ""
    expect: list[str] = field(default_factory=list)  # objects the camera should see when it's done
    verify_phrase: str = ""  # the technician must say this to complete the step (e.g. "zero energy")
    evidence: bool = False  # keep a photo for the record


@dataclass
class Procedure:
    id: str
    name: str
    doc: str
    steps: list[Step]


@dataclass
class WorkOrder:
    id: str
    title: str
    location: str
    procedure: str
    equipment: str = ""


def load_procedures(directory: Path | None = None) -> dict[str, Procedure]:
    out = {}
    for p in sorted((directory or CONFIG_DIR / "procedures").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        out[raw["id"]] = Procedure(raw["id"], raw["name"], raw.get("doc", ""),
                                   [Step(**s) for s in raw["steps"]])
    return out


def load_work_orders(path: Path | None = None) -> dict[str, WorkOrder]:
    raw = yaml.safe_load(open(path or CONFIG_DIR / "mock" / "work_orders.yaml", encoding="utf-8"))
    return {str(k): WorkOrder(str(k), **v) for k, v in raw["work_orders"].items()}


class VisualCheck:
    """Zero-shot check that a step's expected objects are in the picture (YOLOE text prompts)."""

    def __init__(self) -> None:
        self._model = None
        self._classes: tuple[str, ...] = ()

    def __call__(self, frame: np.ndarray | None, objects: list[str]) -> dict[str, bool] | None:
        if frame is None or not objects:
            return None
        try:
            from ultralytics import YOLOE

            from app.device import best_device
            if self._model is None:
                self._model = YOLOE("yoloe-26s-seg.pt")
            if tuple(objects) != self._classes:
                self._model.set_classes(list(objects))
                self._classes = tuple(objects)
            r = self._model.predict(frame, conf=0.15, device=best_device(), verbose=False)[0]
            seen = {r.names[int(c)] for c in r.boxes.cls.tolist()} if r.boxes is not None else set()
            return {o: o in seen for o in objects}
        except Exception:  # noqa: BLE001 - no model / offline: the technician's confirmation stands
            return None


@dataclass
class StepRecord:
    step: str
    text: str
    done_at: str
    said: str
    seen: dict[str, bool] | None = None
    evidence: str | None = None


class StepRunner:
    def __init__(self, procedure: Procedure, work_order: WorkOrder, out_dir: Path):
        self.proc, self.wo = procedure, work_order
        self.i = 0
        self.records: list[StepRecord] = []
        self.started = datetime.now()
        self.dir = out_dir / f"WO{work_order.id}_{self.started:%Y%m%d_%H%M%S}"

    @property
    def current(self) -> Step | None:
        return self.proc.steps[self.i] if self.i < len(self.proc.steps) else None

    @property
    def finished(self) -> bool:
        return self.i >= len(self.proc.steps)

    def step_text(self) -> str:
        s = self.current
        if s is None:
            return "All steps done. Say 'close the permit' to sign it off."
        return f"Step {self.i + 1} of {len(self.proc.steps)}: {s.text}"

    def complete(self, said: str, frame: np.ndarray | None, seen: dict[str, bool] | None) -> StepRecord:
        s = self.current
        assert s is not None
        evidence = None
        if s.evidence and frame is not None:
            from app.privacy import blur_faces
            self.dir.mkdir(parents=True, exist_ok=True)
            evidence = f"step{self.i + 1}_{s.id}.jpg"
            cv2.imwrite(str(self.dir / evidence), blur_faces(frame)[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
        rec = StepRecord(s.id, s.text, datetime.now().isoformat(timespec="seconds"), said, seen, evidence)
        self.records.append(rec)
        self.i += 1
        return rec

    def write_record(self, signoff: dict, notifications: list[dict]) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        import json
        rec = {"work_order": vars(self.wo), "procedure": self.proc.name, "procedure_doc": self.proc.doc,
               "started": self.started.isoformat(timespec="seconds"),
               "closed": datetime.now().isoformat(timespec="seconds"),
               "steps": [vars(r) for r in self.records], "signoff": signoff, "notifications": notifications,
               "disclaimer": "Research prototype. Vision is a documentation aid, not a rated safety function; it "
                             "never replaces the authorized employee's own verification. Work order is mocked."}
        (self.dir / "record.json").write_text(json.dumps(rec, indent=2, default=str))
        md = [f"# Permit record: {self.proc.name}", "",
              f"- Work order {self.wo.id}: {self.wo.title} ({self.wo.location}; {self.wo.equipment})",
              f"- Started {rec['started']} · closed {rec['closed']}",
              f"- Signed by {signoff.get('by')} ({signoff.get('method')})", "",
              "| # | Step | Done at | Confirmation | Camera check | Photo |", "|---|---|---|---|---|---|"]
        for k, r in enumerate(self.records, 1):
            seen = ", ".join(f"{o} {'✓' if v else '✗'}" for o, v in r.seen.items()) if r.seen else "-"
            photo = f"![{r.step}]({r.evidence})" if r.evidence else "-"
            md.append(f"| {k} | {r.text} | {r.done_at[11:]} | \"{r.said}\" | {seen} | {photo} |")
        md += ["", f"_{rec['disclaimer']}_"]
        (self.dir / "record.md").write_text("\n".join(md))
        return self.dir
