"""docs/HANDOVER.md -> docs/HANDOVER.pdf (styled HTML, printed by headless Google Chrome).

    pip install markdown            # once (not needed by the app)
    python docs/make_handover_pdf.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
md_path, pdf_out = DOCS / "HANDOVER.md", DOCS / "HANDOVER.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
text = md_path.read_text(encoding="utf-8")

# Title block -> cover; the rest renders as-is
lines = text.split("\n")
title = lines[0].lstrip("# ").strip()
body = []
fence = False
for ln in lines[1:]:  # Python-Markdown nests lists only at 4 spaces (GitHub also accepts 2-3)
    if ln.lstrip().startswith("```"):
        fence = not fence
    m = re.match(r"^( {2,3})(- |\d+\. )", ln)
    body.append("    " + ln.lstrip(" ") if m and not fence else ln)
body_md = "\n".join(body)
html = markdown.markdown(body_md, extensions=["tables", "fenced_code", "toc", "sane_lists"],
                         extension_configs={"toc": {"permalink": False}})
html = html.replace("<code>[ ]</code>", '<span class="blank">&nbsp;</span>')
html = html.replace("\\|", "|")
html = re.sub(r"\[ \] ", '<span class="box"></span> ', html)

css = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
:root { --ink:#1d2327; --muted:#5b6670; --accent:#0e6e6e; --line:#d5dde0; --code:#f3f6f7; --warn:#a2471a; }
* { box-sizing: border-box; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 9.6pt; line-height: 1.45;
       color: var(--ink); margin: 0; }
.cover { height: 255mm; display: flex; flex-direction: column; justify-content: center; page-break-after: always; }
.cover .kicker { color: var(--accent); font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: 10pt; }
.cover h1 { font-size: 34pt; margin: 6mm 0 3mm; line-height: 1.1; }
.cover .sub { font-size: 13pt; color: var(--muted); max-width: 150mm; }
.cover .meta { margin-top: 14mm; border-top: 2px solid var(--accent); padding-top: 4mm; font-size: 10pt; color: var(--muted); }
.cover .meta b { color: var(--ink); }
h2 { font-size: 15pt; color: var(--accent); border-bottom: 1.5px solid var(--accent); padding-bottom: 1.5mm;
     margin: 0 0 3mm; page-break-before: always; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 5mm 0 2mm; break-after: avoid; }
h2 + p, h3 + p { margin-top: 0; }
p { margin: 0 0 2.4mm; }
ul, ol { margin: 0 0 2.6mm; padding-left: 5.5mm; }
li { margin: 0.6mm 0; }
a { color: var(--accent); text-decoration: none; }
code { font-family: Menlo, "SF Mono", Consolas, monospace; font-size: 8.2pt; background: var(--code);
       padding: 0.2mm 1mm; border-radius: 2px; }
pre { background: var(--code); border: 1px solid var(--line); border-left: 3px solid var(--accent);
      padding: 2.4mm 3mm; margin: 1mm 0 3mm; overflow: hidden; break-inside: avoid; border-radius: 2px; }
pre code { background: none; padding: 0; font-size: 7.4pt; line-height: 1.38; white-space: pre; }
pre code.language-bash { white-space: pre-wrap; font-size: 7.8pt; }
table { border-collapse: collapse; width: 100%; margin: 1mm 0 3.2mm; font-size: 8.3pt; line-height: 1.35;
        break-inside: auto; }
tr { break-inside: avoid; }
th { background: #e6efef; text-align: left; font-weight: 700; }
th, td { border: 1px solid var(--line); padding: 1.1mm 1.6mm; vertical-align: top; }
td code, th code { font-size: 7.6pt; }
blockquote { margin: 0 0 3mm; padding: 2mm 3mm; border-left: 3px solid var(--warn); background: #fbf1ec; color: var(--warn); }
blockquote p { margin: 0; }
hr { display: none; }
.blank { display: inline-block; min-width: 22mm; border-bottom: 1px solid var(--muted); }
.box { display: inline-block; width: 3mm; height: 3mm; border: 1px solid var(--ink); margin-right: 1mm; vertical-align: -0.3mm; }
em { color: var(--muted); }
strong { color: #10181c; }
h2#contents { page-break-before: avoid; }
"""

cover = f"""
<section class="cover">
  <div class="kicker">Project handover</div>
  <h1>{title.replace("SPD Copilot: Handover", "SPD Copilot")}</h1>
  <div class="sub">Everything needed to continue the project: what it is, how to set it up on a new machine,
  what to read, how every important file works, and the step-by-step runbook for the next step,
  training the detector on the 3D-printed instruments.</div>
  <div class="meta"><b>Status on 27 Nov 2026:</b> app, guidance, hand tracking and papers done; detector trained on
  the paper kit (227 of 231 unseen instruments found and named right); 3D-printed kit printed, not yet recorded;
  pilot study and on-glasses camera not yet run.<br><br>
  <b>Source:</b> docs/HANDOVER.md in the project (branch surgical-tray). This PDF is a copy of it.<br>
  Research and demo prototype, not a clinical device.</div>
</section>
"""
doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>SPD Copilot Handover</title>
<style>{css}</style></head><body>{cover}{html}</body></html>"""
with tempfile.TemporaryDirectory() as tmp:
    html_path = Path(tmp) / "handover.html"
    html_path.write_text(doc, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_out}", html_path.as_uri()], check=True, capture_output=True)
print("wrote", pdf_out)
