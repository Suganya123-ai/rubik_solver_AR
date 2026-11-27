"""Turn a count sheet (a published or hospital set list) into a tray definition the app can run.

    python -m training.make_tray data/public/tray_lists/minor_general.txt --id minor_general_set \\
        --name "Minor General Set" --source "https://www.surgicalholdings.co.uk/minor-general-set.html"

Count sheet = plain text, one instrument per line, quantity as a number at the start or end of the line
(none = 1; a repeated line adds 1). Headings, totals and blank lines are skipped.
- Each line is matched to a known instrument (config/instruments, including classes the public model
  already recognises: Crile, Allis, Babcock, DeBakey, ...). Unknown ones get a STUB instrument file:
  name, family, silhouette and length (if the line states one) - no uses or other facts are invented;
  fill those from the IFU / teaching material.
- Zones are made per family (ringed clamps on "stringers", scissors, thumb forceps, retractors, sharps,
  other) and laid out as shelves; one slot per instrument; guided order = retractors, clamps, needle
  holders/scissors, forceps, other, sharps last.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

import yaml

from app.config import CONFIG_DIR, load_instruments

SKIP = re.compile(r"^(total|tray name|tray number|page \d|qty|\d+(st|nd|rd|th) stringer|stringer|retractors|forceps|"
                  r"additional instruments|instruments?)\b", re.I)

# (pattern, instrument id) - first match wins; ids exist in config/instruments or the public model's classes
KNOWN = [
    (r"mayo[- ]?hegar|needle (driver|holder)", "needle_holder"),
    (r"kelly (clamp|hemostat|forcep)", "kelly_hemostat"),
    (r"mosquito", "mosquito_hemostat"),
    (r"crile[- ]?wood", "needle_holder"),
    (r"crile", "crile_hemostat"),
    (r"metzenbaum", "metzenbaum_scissors"),
    (r"mayo scissor|cvd mayo|st\.? mayo", "mayo_scissors"),
    (r"backhaus|towel (clip|clamp)", "towel_clip"),
    (r"army[/ -]?navy", "army_navy_retractor"),
    (r"(#|no\.?\s?|handle\s?)3\b(?!l)|scalpel handle 3|knife handle.*#?3\b", "scalpel_handle_3"),
    (r"(#|no\.?\s?)4\b|scalpel handle no\.?\s?4|handle no\.?4", "scalpel_handle_4"),
    (r"adson", "adson_forceps"),
    (r"debakey (forcep|atraumatic dissecting)", "debakey_forceps"),
    (r"bonn(e)?y|bonnie", "bonney_forceps_toothed"),
    (r"gillies (dissecting )?forceps", "gillies_forceps_toothed"),
    (r"allis", "allis_forceps"),
    (r"babcock", "babcock_forceps"),
    (r"sponge (forcep|holder)|rampley", "sponge_forceps"),
    (r"lahey", "lahey_forceps"),
    (r"minnesota", "minnesota_retractor"),
    (r"molt|periosteal elevator", "periosteal_elevator"),
    (r"mouth mirror|dental mirror", "dental_mirror"),
    (r"explorer", "explorer"),
]

FAMILY_RULES = [  # (pattern, family, silhouette)
    (r"scissor", "scissors", "scissors"),
    (r"towel|clip\b", "ringed_clamps", "clip"),
    (r"needle (driver|holder)|clamp|hemostat|artery|mosquito|kocher|ochsner|allis|babcock|crile|tonsil|"
     r"sponge|right angle|satinsky|cooley|lahey|moynihan|spencer|forcep.*(ring|curved|cvd)", "ringed_clamps", "ringed"),
    (r"dissecting forcep|tissue forcep|forcep|tweezer", "thumb_forceps", "forceps"),
    (r"retractor|ribbon|deaver|richardson|langenbeck|kilner|weitlan|travers|goligher", "retractors_elevators",
     "double_blade"),
    (r"knife handle|scalpel", "sharps", "scalpel"),
    (r"hook|probe|explorer", "other", "probe"),
    (r"dissector|elevator|lever", "retractors_elevators", "elevator"),
]
ZONE_ORDER = ["retractors_elevators", "ringed_clamps", "scissors", "thumb_forceps", "other", "sharps"]
ZONE_STYLE = {"ringed_clamps": ("Stringer: clamps", "#4aa3ff"), "scissors": ("Scissors", "#ffb020"),
              "thumb_forceps": ("Thumb forceps", "#a78bfa"), "retractors_elevators": ("Retractors", "#22d3ee"),
              "sharps": ("Sharps", "#ff6b6b"), "other": ("Other", "#34d399")}


def parse_lines(text: str) -> Counter:
    out: Counter = Counter()
    for raw in text.splitlines():
        line = " ".join(raw.replace("”", '"').split()).strip(" -•*")
        if not line or SKIP.match(line) or len(line) < 4:
            continue
        m = re.match(r"^(\d+)\s*[x×]?\s+(.*)$", line) or None
        qty, name = (int(m.group(1)), m.group(2)) if m and not re.match(r"^\d+\s*(\"|”|''|in|mm|cm|½)", line) else (1, line)
        m2 = re.match(r"^(.*?)\s+(\d+)$", name)
        if m2 and not re.search(r"(#|no\.?|(?:scalpel|knife|bp) handle|size|fig\.?)\s*\d+$", name, re.I):  # "scalpel handle 3" = a size
            name, qty = m2.group(1), int(m2.group(2))
        out[name] += qty
    return out


def length_from(name: str) -> float | None:
    """Length stated on the line: 125mm, 14.5cm, 7", 7 1/2", 9 1/4"."""
    if m := re.search(r"(\d+(?:\.\d+)?)\s*mm\b", name, re.I):
        return float(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*cm\b", name, re.I):
        return float(m.group(1)) * 10
    if m := re.search(r"(\d+)\s*(?:(\d)/(\d)|½)?\s*(?:\"|''|in\b)", name):
        whole = float(m.group(1))
        frac = 0.5 if "½" in m.group(0) else (int(m.group(2)) / int(m.group(3)) if m.group(2) else 0)
        return round((whole + frac) * 25.4)
    return None


def slug(name: str) -> str:
    s = re.sub(r"gold handle|\d+(\.\d+)?\s*(mm|cm|\"|''|in\b)|\b(cvd|curved|st\.?|straight|sm\.?|med\.?|lg\.?|xlg|small|large|"
               r"standard|tc|tungsten|carbide|gold|bows?|black|chrome|long|supercut|w/o|with)\b|[^a-z ]", " ", name.lower())
    return "_".join(s.split())[:40] or "instrument"


def classify(name: str) -> tuple[str, str]:
    for pat, fam, shape in FAMILY_RULES:
        if re.search(pat, name, re.I):
            return fam, shape
    return "other", "flat"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("count_sheet")
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", default="")
    ap.add_argument("--specialty", default="general_surgery")
    ap.add_argument("--width", type=float, default=560, help="tray width in mm")
    a = ap.parse_args()

    known = load_instruments()
    items = parse_lines(open(a.count_sheet, encoding="utf-8").read())
    groups = yaml.safe_load(open(CONFIG_DIR / "lookalike_groups.yaml", encoding="utf-8"))["groups"]
    family_of = {n: f for f, ns in groups.items() for n in ns}
    resolved: list[tuple[str, int, str]] = []  # (instrument id, qty, line)
    stubs = []
    for line, qty in items.items():
        iid = next((i for pat, i in KNOWN if re.search(pat, line, re.I)), None)
        if iid is None:
            iid = slug(line)
        if iid not in known:
            fam, shape = classify(line)
            L = length_from(line) or {"ringed": 150, "scissors": 160, "clip": 115, "forceps": 160,
                                      "double_blade": 220, "scalpel": 130, "probe": 150, "elevator": 180,
                                      "flat": 150}[shape]
            W = {"ringed": 45, "scissors": 45, "clip": 35, "forceps": 14, "double_blade": 30, "scalpel": 14,
                 "probe": 10, "elevator": 15, "flat": 20}[shape]
            known[iid] = None  # mark as created
            stubs.append({"id": iid, "name": re.sub(r"\s+\d+(\.\d+)?\s*(mm|cm)\b.*$", "", line).strip().title(),
                          "aliases": [line], "family": fam, "shape": shape, "length_mm": L, "width_mm": W,
                          "stub": True, "uses": [], "look_alikes": [],
                          "note": "STUB from a count sheet: identification fields only. Add uses, handling and "
                                  "defects from the manufacturer IFU or teaching material before relying on it.",
                          "source": a.source})
            family_of.setdefault(iid, fam)
        resolved.append((iid, qty, line))

    for s in stubs:
        path = CONFIG_DIR / "instruments" / f"{s['id']}.yaml"
        if not path.exists():
            path.write_text(yaml.safe_dump(s, sort_keys=False, allow_unicode=True))

    insts = load_instruments()
    fam_of = lambda iid: family_of.get(iid) or classify(insts[iid].name)[0]  # noqa: E731
    by_fam: dict[str, list[str]] = {}
    for iid, qty, _ in resolved:
        f = fam_of(iid)
        f = {"handles": "sharps", "scalpel_handles": "sharps"}.get(f, f)
        f = f if f in ZONE_STYLE else ("sharps" if insts[iid].shape == "scalpel" else "other")
        by_fam.setdefault(f, []).extend([iid] * qty)

    zones, slots, x, y, shelf_h, order = {}, [], 0.0, 0.0, 0.0, 0
    letter = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for fam in ZONE_ORDER:
        ids = sorted(by_fam.get(fam, []), key=lambda i: (-insts[i].length_mm, i))
        if not ids:
            continue
        pitch = max(insts[i].width_mm for i in ids) + 12
        if fam == "ringed_clamps" and len(ids) > 12:
            pitch = 16  # many ringed instruments: threaded on stringers, overlapping like a fanned deck
        rowh = max(insts[i].length_mm for i in ids) + 30
        per_row = max(int((a.width - 20) // pitch), 1)
        cols = min(len(ids), per_row)
        rows = -(-len(ids) // per_row)
        zw, zh = cols * pitch + 20, rows * rowh
        if x + zw > a.width:  # next shelf
            x, y, shelf_h = 0.0, y + shelf_h, 0.0
        lab = next(letter)
        name, color = ZONE_STYLE[fam]
        zid = fam
        zones[zid] = {"label": lab, "name": name, "rect": [round(x), round(y), round(zw), round(zh)], "color": color}
        for k, iid in enumerate(ids):
            r, c = divmod(k, per_row)
            order += 1
            slots.append({"id": f"{lab}{k + 1}", "instrument": iid, "zone": zid,
                          "center_mm": [round(x + 10 + pitch * (c + 0.5)), round(y + rowh * (r + 0.5))],
                          "angle_deg": 90, "order": order})
        x += zw
        shelf_h = max(shelf_h, zh)
    size = [round(max(z["rect"][0] + z["rect"][2] for z in zones.values())),
            round(max(z["rect"][1] + z["rect"][3] for z in zones.values()))]
    tray = {"name": a.name, "specialty": a.specialty, "size_mm": size, "source": a.source,
            "generated_from": a.count_sheet.split("/")[-1], "zones": zones, "slots": slots}
    out = CONFIG_DIR / "trays" / f"{a.id}.yaml"
    out.write_text(f"# Generated by training/make_tray.py from a count sheet; layout is automatic.\n"
                   f"# Source: {a.source}\n" + yaml.safe_dump(tray, sort_keys=False, allow_unicode=True))
    print(f"{out}: {len(slots)} slots in {len(zones)} zones, tray {size[0]} x {size[1]} mm; "
          f"{len(stubs)} new stub instruments")
    for iid, qty, line in resolved:
        print(f"  {qty:>2} x {line[:55]:55} -> {iid}{'  (stub)' if any(s['id'] == iid for s in stubs) else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
