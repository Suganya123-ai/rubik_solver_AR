"""Loads settings, tray definitions and the instrument knowledge base from YAML."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


@dataclass
class ZoneDef:
    id: str
    label: str  # short letter shown on the HUD, e.g. "B"
    name: str  # e.g. "Clamping"
    rect: tuple[float, float, float, float]  # x, y, w, h in tray mm
    color: str

    def contains(self, x: float, y: float) -> bool:
        rx, ry, rw, rh = self.rect
        return rx <= x < rx + rw and ry <= y < ry + rh


@dataclass
class SlotDef:
    id: str
    instrument: str
    zone: str
    center_mm: tuple[float, float]
    angle_deg: float  # 90 = tips toward the top of the tray
    order: int
    length_mm: float | None = None  # this slot's size when the count sheet names one (8" Kelly vs 5.5")
    variant: str = ""               # e.g. 'curved', '8"', 'non-perforating'


@dataclass
class TrayDef:
    id: str
    name: str
    specialty: str
    size_mm: tuple[float, float]
    zones: dict[str, ZoneDef]
    slots: list[SlotDef]

    @property
    def count_sheet(self) -> Counter[str]:
        return Counter(s.instrument for s in self.slots)

    def zone_at(self, x: float, y: float) -> ZoneDef | None:
        return next((z for z in self.zones.values() if z.contains(x, y)), None)

    def contains(self, x: float, y: float) -> bool:
        w, h = self.size_mm
        return 0 <= x <= w and 0 <= y <= h


@dataclass
class InstrumentDef:
    id: str
    name: str
    shape: str  # silhouette used for mock tools and ghost outlines
    length_mm: float
    width_mm: float
    family: str = ""
    aliases: list[str] = field(default_factory=list)
    look_alikes: list[str] = field(default_factory=list)
    tip_rule: str = "handle_heavy"  # how to tell the tip from the handle, see app/pose.py
    knowledge: dict[str, Any] = field(default_factory=dict)  # everything, for the LLM


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or CONFIG_DIR / "settings.yaml")


def load_trays(directory: Path | None = None) -> dict[str, TrayDef]:
    trays: dict[str, TrayDef] = {}
    for path in sorted((directory or CONFIG_DIR / "trays").glob("*.yaml")):
        raw = _load_yaml(path)
        zones = {
            zid: ZoneDef(zid, z.get("label", zid[:1].upper()), z.get("name", zid.title()),
                         tuple(z["rect"]), z.get("color", "#4aa3ff"))
            for zid, z in raw["zones"].items()
        }
        slots = [
            SlotDef(s["id"], s["instrument"], s["zone"], tuple(s["center_mm"]),
                    float(s.get("angle_deg", 90)), int(s.get("order", i + 1)),
                    float(s["length_mm"]) if s.get("length_mm") else None, str(s.get("variant", "")))
            for i, s in enumerate(raw["slots"])
        ]
        trays[path.stem] = TrayDef(path.stem, raw["name"], raw.get("specialty", ""),
                                   tuple(raw["size_mm"]), zones, slots)
    return trays


def load_instruments(directory: Path | None = None) -> dict[str, InstrumentDef]:
    out: dict[str, InstrumentDef] = {}
    for path in sorted((directory or CONFIG_DIR / "instruments").glob("*.yaml")):
        raw = _load_yaml(path)
        iid = raw.get("id", path.stem)
        out[iid] = InstrumentDef(
            id=iid,
            name=raw["name"],
            shape=raw.get("shape", "flat"),
            length_mm=float(raw.get("length_mm", 140)),
            width_mm=float(raw.get("width_mm", 20)),
            family=raw.get("family", ""),
            aliases=raw.get("aliases", []),
            look_alikes=raw.get("look_alikes", []),
            tip_rule=raw.get("tip_rule", "handle_heavy"),
            knowledge=raw,
        )
    return out
