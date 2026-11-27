"""Local policy / IFU search with citations (BM25 over document sections; no downloads).

Documents: config/docs/*.md (sample docs shipped with the repo) and data/docs/*.md|*.txt (your own).
Each `## ` section is one passage, cited as "<DOC-ID> §<n>".
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.config import CONFIG_DIR, ROOT

STOP = set("a an the of to in for and or is are be by with on at it this that as from may must not no any if "
           "each every can i do does what which who when how".split())


@dataclass
class Passage:
    doc_id: str
    section: str
    title: str
    text: str

    @property
    def citation(self) -> str:
        if not self.section:
            return self.doc_id
        return f"{self.doc_id} {self.section}" if self.section.startswith("p.") else f"{self.doc_id} §{self.section}"


SUFFIXES = ("ations", "ation", "ions", "ion", "ing", "ed", "es", "e", "s")


def _stem(t: str) -> str:
    """Very light stemming so substitute / substitutes / substitution match."""
    for suf in SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def load_passages(dirs: list[Path] | None = None) -> list[Passage]:
    out = []
    paths = [p for d in dirs or [CONFIG_DIR / "docs", ROOT / "data" / "docs"] if d.exists()
             for p in sorted(list(d.glob("*.md")) + list(d.glob("*.txt")))]
    if any(p.stem.startswith("IFU-") and not p.stem.startswith("IFU-SAMPLE") for p in paths):
        paths = [p for p in paths if not p.stem.startswith("IFU-SAMPLE")]  # real IFUs replace the sample
    for path in paths:
        if True:
            doc_id = path.stem.split("_")[0]
            for block in re.split(r"\n(?=## )", path.read_text(encoding="utf-8")):
                m = re.match(r"## (p\.\d+|\d+)\.?\s*(.*)", block)
                body = re.sub(r"^#+ .*\n", "", block).strip()
                if m and body:
                    out.append(Passage(doc_id, m.group(1), m.group(2).strip(), body))
    return out


# SPD vocabulary: questions and documents often use different words for the same thing. Expansions are
# added to the query at lower weight, so the words actually asked still count most.
SYNONYMS = {
    "ratchet": "open position unlocked hinged box lock jaws",
    "hinge": "box lock joint ratchet hinged", "hinged": "box lock joint ratchet",
    "steriliz": "steam autoclave sterilized open position", "autoclav": "steam sterilization",
    "lubricat": "lubricant milk joints", "oil": "lubricant",
    "rust": "corrosion stain pitting", "corros": "rust stain", "stain": "corrosion spots discoloration",
    "sharp": "cutting edges inspect test", "dull": "cutting edges sharpen",
    "bleach": "chlorinated chlorine saline corrosive", "saline": "chlorinated corrosive",
    "clean": "cleaning detergent enzymatic rinse", "wash": "cleaning rinse", "dry": "drying moisture",
    "ultrason": "ultrasonic cleaner sonic", "inspect": "inspection check function",
    "damag": "inspect remove from service defect", "broken": "remove from service repair",
    "substitut": "substitution replacement approval", "missing": "replacement substitution",
}


def expand(query: str) -> list[str]:
    """Extra (lower-weight) tokens for the query, from SYNONYMS."""
    q = query.lower()
    extra = " ".join(v for k, v in SYNONYMS.items() if k in q)
    return _tokens(extra)


class PolicyIndex:
    def __init__(self, passages: list[Passage] | None = None, k1: float = 1.4, b: float = 0.75):
        self.passages = passages if passages is not None else load_passages()
        self.k1, self.b = k1, b
        self.docs = [_tokens(f"{p.title} {p.title} {p.text}") for p in self.passages]
        self.avg = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 3, expansion_weight: float = 0.5) -> list[tuple[Passage, float]]:
        q = Counter(_tokens(query))
        for t in expand(query):
            if t not in q:
                q[t] = expansion_weight
        scored = []
        for p, d in zip(self.passages, self.docs):
            tf = Counter(d)
            s = sum(w * self.idf.get(t, 0) * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg)) for t, w in q.items() if t in tf)
            if s > 0:
                scored.append((p, s))
        return sorted(scored, key=lambda x: -x[1])[:k]
