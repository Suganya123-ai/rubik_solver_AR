"""Core data structures passed between the pipeline, the HUD and the LLM."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


@dataclass
class Detection:
    """One instrument found in a frame. Produced by any Detector."""

    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels
    mask: np.ndarray | None = None  # HxW bool, from segmentation models
    crop: np.ndarray | None = None  # cropped tool image, for the defect / VLM stage
    # Orientation in image space (degrees, counter-clockwise as seen on screen,
    # 0 = pointing right). None = unknown; estimated from the mask if available.
    angle_deg: float | None = None
    # True when the angle points handle → tip; False when it is only an axis
    # (mask PCA cannot tell the tip from the handle).
    angle_directed: bool = False


# placement_status values
CORRECT = "correct"
WRONG_ZONE = "wrong_zone"
MISALIGNED = "misaligned"
EXTRA = "extra"
OFF_TRAY = "off_tray"  # seen next to the tray, still to be placed
SPARE = "spare"  # off the tray and not needed by this tray

# slot status values
SLOT_FILLED = "filled"
SLOT_MISALIGNED = "misaligned"
SLOT_EMPTY = "empty"
SLOT_WRONG_TOOL = "wrong_tool"
SLOT_COVERED = "covered"  # an approved exception (substitution / held incomplete) stands in for it


@dataclass
class ToolState:
    id: int
    name: str
    display_name: str
    confidence: float
    position_mm: tuple[float, float] | None
    angle_deg: float | None  # tray convention: 90 = tips toward the top of the tray
    current_zone: str | None
    expected_zone: str | None
    target_slot: str | None
    placement_status: str
    correctly_placed: bool
    position_error_mm: float | None = None
    angle_error_deg: float | None = None
    hint: str = ""
    defect_status: str = "not_checked"  # not_checked | pending | ok | defect | inspected_ok
    defect_reason: str = ""
    outline: list[list[float]] | None = None  # real mask outline in frame pixels (trained detector)
    held: bool = False  # being picked up / carried: show where it goes
    udi: str = ""  # code read on the instrument (serial from the registry if known)
    udi_match: bool | None = None  # registry instrument == visual identification? None = not checked
    udi_instrument: str = ""
    length_mm: float | None = None  # measured on the calibrated tray (trained detector)
    size_note: str = ""  # e.g. "size 126 mm fits a Mosquito hemostat (125 mm) better"
    hinge: str = ""  # ringed instruments / scissors: "open" | "closed" | "" (not checked)


@dataclass
class SlotState:
    id: str
    instrument: str
    display_name: str
    zone: str
    center_mm: tuple[float, float]
    angle_deg: float
    order: int
    status: str
    tool_id: int | None = None


@dataclass
class Step:
    index: int  # 1-based
    total: int
    slot_id: str | None
    tool_id: int | None
    instrument: str
    text: str
    kind: str  # place | move | align | remove


@dataclass
class TrayState:
    tray_id: str
    tray_name: str
    mode: str  # free | guided | fixup
    tools: list[ToolState] = field(default_factory=list)
    slots: list[SlotState] = field(default_factory=list)
    missing_tools: list[str] = field(default_factory=list)
    extra_tools: list[str] = field(default_factory=list)
    corrections: list[Step] = field(default_factory=list)
    next_step: Step | None = None
    progress: tuple[int, int] = (0, 0)  # correctly filled slots, total slots
    complete: bool = False
    tray_guess: dict[str, Any] | None = None
    # focus lock (app/focus.py): the picked-up tool stays the focus until it is put down in its slot
    focus_id: int | None = None
    focus_slot: str | None = None
    focus_kind: str = ""  # "" (none) | carry | ready | spare | aside | fix | first_fix | step
    focus_text: str = ""  # the one instruction line for it
    focus_say: str = ""  # speak this now (set only on the frame something happens)
    focus_pos_mm: tuple[float, float] | None = None  # held tool hidden in the hand: the arrow starts at the hand
    hands_px: list = field(default_factory=list)  # MediaPipe hand points (21 per hand), frame pixels
    tray_status: str = ""  # how the tray is being followed (laptop view + session log)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def summary(self) -> dict[str, int]:
        on_tray = [t for t in self.tools if t.placement_status not in (OFF_TRAY, SPARE)]
        return {
            "total": len(on_tray),
            "expected": self.progress[1],
            "correct": sum(t.placement_status == CORRECT for t in self.tools),
            "misplaced": sum(t.placement_status == WRONG_ZONE for t in self.tools),
            "misaligned": sum(t.placement_status == MISALIGNED for t in self.tools),
            "missing": len(self.missing_tools),
            "extra": len(self.extra_tools),
        }

    def tool(self, tool_id: int | None) -> ToolState | None:
        return next((t for t in self.tools if t.id == tool_id), None)

    def slot(self, slot_id: str | None) -> SlotState | None:
        return next((s for s in self.slots if s.id == slot_id), None)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["summary"] = self.summary
        return d
