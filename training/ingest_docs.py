"""Turn PDF documents (manufacturer IFUs, hospital policies) into passages the Copilot can cite.

    python -m training.ingest_docs          # data/docs/pdf/*.pdf -> data/docs/<DOC-ID>.md

The file name (without .pdf) is the citation id, e.g. IFU-INTEGRA-CARE.pdf -> [IFU-INTEGRA-CARE p.3].
Passages are ~900 characters, split at sentence ends, cited by page. data/docs/ is git-ignored:
manufacturers' documents are used locally, never redistributed.
"""
from __future__ import annotations

import re
import sys

from app.config import ROOT

DOCS = ROOT / "data" / "docs"
CHUNK = 900


def chunks(text: str) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9•\-(])", text)
    out, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > CHUNK and cur:
            out.append(cur.strip())
            cur = ""
        cur += " " + s
    if cur.strip():
        out.append(cur.strip())
    return out


def title_of(text: str) -> str:
    """First ALL-CAPS phrase in the passage, if any (IFU section headings are usually capitals)."""
    m = re.search(r"\b([A-Z][A-Z ,/&-]{6,60}[A-Z])\b", text)
    return m.group(1).title() if m else "Text"


def main() -> int:
    from pypdf import PdfReader

    pdfs = sorted((DOCS / "pdf").glob("*.pdf"))
    if not pdfs:
        print(f"Put PDFs in {DOCS / 'pdf'} first.")
        return 1
    for pdf in pdfs:
        doc_id = pdf.stem
        reader = PdfReader(str(pdf))
        lines = [f"# {doc_id}", "", f"> Extracted from {pdf.name}. Cite as [{doc_id} p.N].", ""]
        n = 0
        for page_no, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if len(text) < 40:
                continue
            for c in chunks(text):
                lines += [f"## p.{page_no} {title_of(c)}", c, ""]
                n += 1
        (DOCS / f"{doc_id}.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"{doc_id}: {len(reader.pages)} pages -> {n} passages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
