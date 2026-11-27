"""Printable study kit for the pilot: count sheet + layout (condition A), NASA-TLX per trial, end questionnaire,
experimenter protocol with counterbalanced order. Everything comes from the tray definition the app uses.

    python docs/study/make_kit.py docs/study/SPD_Study_Kit.pdf      # run from the project folder
"""
import sys
from collections import Counter

sys.path.insert(0, ".")
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from app.config import load_instruments, load_trays
from app.shapes import silhouette

OUT = sys.argv[1]
TRAY = load_trays()["basic_general_surgery"]
INST = load_instruments()
SLOTS = sorted(TRAY.slots, key=lambda s: s.id)
DISTRACTORS = ["crile_hemostat", "minnesota_retractor"]
INK, SOFT, LINE = colors.HexColor("#1d2430"), colors.HexColor("#5b6472"), colors.HexColor("#b9c0cb")
W, H = A4
c = canvas.Canvas(OUT, pagesize=A4)
c.setTitle("SPD Copilot pilot study kit")
c.setAuthor("SPD Copilot")


def name(i):
    return INST[i].name if i in INST else i.replace("_", " ")


def header(title, sub, page_w=W, page_h=H):
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(18 * mm, page_h - 20 * mm, title)
    c.setFont("Helvetica", 9.5)
    c.setFillColor(SOFT)
    c.drawString(18 * mm, page_h - 26 * mm, sub)
    c.setStrokeColor(LINE)
    c.setLineWidth(0.6)
    c.line(18 * mm, page_h - 29 * mm, page_w - 18 * mm, page_h - 29 * mm)


def field(x, y, label, width):
    c.setFont("Helvetica", 9)
    c.setFillColor(SOFT)
    c.drawString(x, y, label)
    lw = c.stringWidth(label, "Helvetica", 9) + 2 * mm
    c.setStrokeColor(LINE)
    c.line(x + lw, y - 1, x + width, y - 1)


def box(x, y, s=4.2 * mm):
    c.setStrokeColor(INK)
    c.setLineWidth(0.8)
    c.rect(x, y, s, s)


def wrap(text, x, y, width, font="Helvetica", size=9.5, lead=13.5, color=INK):
    c.setFont(font, size)
    c.setFillColor(color)
    for para in text.split("\n"):
        words, line = para.split(" "), ""
        for wd in words:
            t = (line + " " + wd).strip()
            if c.stringWidth(t, font, size) > width:
                c.drawString(x, y, line)
                y -= lead
                line = wd
            else:
                line = t
        c.drawString(x, y, line)
        y -= lead
    return y


# ---- 1. count sheet ----------------------------------------------------------------------------------------
header(f"Count sheet - {TRAY.name}", "Condition A (manual). Use with the layout diagram on the next page.")
y = H - 38 * mm
field(18 * mm, y, "Participant ID", 70 * mm)
field(95 * mm, y, "Trial no.", 35 * mm)
field(135 * mm, y, "Date", 57 * mm)
y -= 9 * mm
field(18 * mm, y, "Start time", 70 * mm)
field(95 * mm, y, "End time", 97 * mm)
y -= 13 * mm
cols = [18, 28, 100, 140, 160, 177]  # mm: #, instrument, section, slot, placed, (end)
c.setFillColor(colors.HexColor("#eef1f5"))
c.rect(18 * mm, y - 2.5 * mm, (192 - 18) * mm, 8 * mm, stroke=0, fill=1)
c.setFillColor(INK)
c.setFont("Helvetica-Bold", 9.5)
for x, t in zip(cols, ["#", "Instrument", "Tray section", "Slot", "Placed", "Checked"]):
    c.drawString(x * mm, y, t)
y -= 9 * mm
for k, s in enumerate(SLOTS, 1):
    z = TRAY.zones[s.zone]
    c.setFont("Helvetica", 10)
    c.setFillColor(INK)
    c.drawString(cols[0] * mm, y, str(k))
    c.drawString(cols[1] * mm, y, name(s.instrument))
    c.drawString(cols[2] * mm, y, f"{z.label} - {z.name}")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(cols[3] * mm, y, s.id)
    box(cols[4] * mm + 3 * mm, y - 1.2 * mm)
    box(cols[5] * mm + 3 * mm, y - 1.2 * mm)
    c.setStrokeColor(LINE)
    c.setLineWidth(0.4)
    c.line(18 * mm, y - 3.5 * mm, 192 * mm, y - 3.5 * mm)
    y -= 9.5 * mm
cnt = Counter(s.instrument for s in TRAY.slots)
c.setFont("Helvetica", 9)
c.setFillColor(SOFT)
c.drawString(18 * mm, y, f"Total: {len(TRAY.slots)} instruments ("
             + ", ".join(f"{n} x {name(i)}" for i, n in cnt.items() if n > 1) + ")")
y -= 11 * mm
y = wrap("Instructions\n"
         "1. Take instruments from the basket one at a time. Place each one in its slot as shown on the layout "
         "diagram, tips toward the top of the tray (section labels side).\n"
         "2. Tick 'Placed' when it is in its slot. When all are placed, re-check the tray against this sheet and "
         "tick 'Checked'.\n"
         "3. Some instruments in the basket are NOT on this sheet. Leave them off the tray.\n"
         "4. If an instrument on this sheet is not in the basket, write it below. Say 'done' when finished.",
         18 * mm, y, 174 * mm)
y -= 4 * mm
field(18 * mm, y, "Missing / problems:", 174 * mm)
y -= 9 * mm
c.setStrokeColor(LINE)
c.line(18 * mm, y, 192 * mm, y)
c.setFont("Helvetica", 7.5)
c.setFillColor(SOFT)
c.drawString(18 * mm, 12 * mm, "SPD Copilot pilot study - paper instruments (cut-outs), research prototype, not a clinical device.")
c.showPage()

# ---- 2. layout diagram --------------------------------------------------------------------------------------
LW, LH = landscape(A4)
c.setPageSize((LW, LH))
header(f"Tray layout - {TRAY.name}", "Where each instrument goes. All tips point toward the top of the tray. "
       "Slot labels match the count sheet.", LW, LH)
tw, th = TRAY.size_mm
s = min((LW - 36 * mm) / tw, (LH - 66 * mm) / th)
ox, oy = (LW - tw * s) / 2, 20 * mm + th * s  # top-left of the tray on the page
SHORT = {"scalpel_handle_3": "Scalpel", "kelly_hemostat": "Kelly", "mosquito_hemostat": "Mosquito",
         "mayo_scissors": "Mayo", "metzenbaum_scissors": "Metzenbaum", "adson_forceps": "Adson",
         "needle_holder": "Needle holder", "towel_clip": "Towel clamp", "army_navy_retractor": "Army-Navy"}


def P(x, y):
    return ox + x * s, oy - y * s


for z in TRAY.zones.values():
    x, y, w, h = z.rect
    col = colors.HexColor(z.color)
    c.setFillColor(colors.Color(col.red, col.green, col.blue, alpha=0.10))
    c.setStrokeColor(col)
    c.setLineWidth(1.6)
    X, Y = P(x, y + h)
    c.rect(X + 1, Y + 1, w * s - 2, h * s - 2, fill=1, stroke=1)
    # section names sit outside the tray (above for the top row, below for the bottom row): tools never cover them
    c.setFillColor(col)
    c.setFont("Helvetica-Bold", 10)
    lx = P(x, y)[0] + 1.5 * mm
    ly = P(x, 0)[1] + 11 * mm if y == 0 else P(x, y + h)[1] - 5 * mm
    c.drawString(lx, ly, f"{z.label}  {z.name}")
for sl in TRAY.slots:
    inst = INST[sl.instrument]
    for part in silhouette(inst, sl.center_mm, sl.angle_deg):
        pth = c.beginPath()
        pts = [P(*p) for p in part.pts]
        pth.moveTo(*pts[0])
        for q in pts[1:]:
            pth.lineTo(*q)
        pth.close()
        c.setLineWidth(0.9)
        c.setStrokeColor(INK)
        c.setFillColor(colors.white if part.hole else colors.HexColor("#c9d1dc"))
        c.drawPath(pth, fill=1, stroke=1)
    # label on the tool itself (its centre): slot id + short name
    cx, cy = P(*sl.center_mm)
    lab = SHORT.get(sl.instrument, name(sl.instrument))
    bw = max(c.stringWidth(lab, "Helvetica", 7), c.stringWidth(sl.id, "Helvetica-Bold", 10)) + 3 * mm
    c.setFillColor(colors.white)
    c.setStrokeColor(INK)
    c.setLineWidth(0.8)
    c.roundRect(cx - bw / 2, cy - 4.6 * mm, bw, 9.6 * mm, 1.4 * mm, fill=1, stroke=1)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(cx, cy + 0.6 * mm, sl.id)
    c.setFont("Helvetica", 7)
    c.drawCentredString(cx, cy - 3.2 * mm, lab)
c.setFont("Helvetica", 7.5)
c.setFillColor(SOFT)
c.drawRightString(LW - 18 * mm, 7 * mm, f"Tray {tw:.0f} x {th:.0f} mm, drawn at {s / mm * 100:.0f}% scale. "
                  "Tools are drawn where the app expects them.")
c.showPage()
c.setPageSize(A4)

# ---- 3. NASA-TLX (raw) after each trial -------------------------------------------------------------------
TLX = [("Mental demand", "How mentally demanding was the task?", "Very low", "Very high"),
       ("Physical demand", "How physically demanding was the task?", "Very low", "Very high"),
       ("Temporal demand", "How hurried or rushed was the pace of the task?", "Very low", "Very high"),
       ("Performance", "How successful were you in accomplishing what you were asked to do?", "Perfect", "Failure"),
       ("Effort", "How hard did you have to work to accomplish your level of performance?", "Very low", "Very high"),
       ("Frustration", "How insecure, discouraged, irritated, stressed, and annoyed were you?", "Very low",
        "Very high")]
for copy in range(2):
    header("After this trial - workload (NASA-TLX)", "Fill in right after each trial. Mark one cross (X) on "
           "each line. Use one sheet per trial.")
    y = H - 38 * mm
    field(18 * mm, y, "Participant ID", 60 * mm)
    field(85 * mm, y, "Trial no.", 30 * mm)
    c.setFont("Helvetica", 9)
    c.setFillColor(SOFT)
    c.drawString(122 * mm, y, "Condition:")
    for k, t in enumerate(["A", "B", "C"]):
        box(140 * mm + k * 15 * mm, y - 1.2 * mm)
        c.setFillColor(INK)
        c.drawString(146 * mm + k * 15 * mm, y, t)
    y -= 14 * mm
    x0, x1 = 30 * mm, 180 * mm
    for title, q, lo, hi in TLX:
        c.setFont("Helvetica-Bold", 10.5)
        c.setFillColor(INK)
        c.drawString(18 * mm, y, title)
        c.setFont("Helvetica", 9.5)
        c.drawString(55 * mm, y, q)
        y -= 9 * mm
        c.setStrokeColor(INK)
        c.setLineWidth(0.8)
        c.line(x0, y, x1, y)
        for t in range(21):
            xx = x0 + (x1 - x0) * t / 20
            c.line(xx, y, xx, y + (4.5 if t % 10 == 0 else 3) * mm)
        c.setFont("Helvetica", 8.5)
        c.setFillColor(SOFT)
        c.drawString(x0, y - 4.5 * mm, lo)
        c.drawRightString(x1, y - 4.5 * mm, hi)
        y -= 14 * mm
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(INK)
    c.drawString(18 * mm, y, "Confidence")
    c.setFont("Helvetica", 9.5)
    c.drawString(55 * mm, y, "How sure are you that the tray is complete and correct?")
    y -= 8 * mm
    for k, t in enumerate(["1 not at all", "2", "3", "4", "5 completely"]):
        box(30 * mm + k * 32 * mm, y - 1.2 * mm)
        c.drawString(36 * mm + k * 32 * mm, y, t)
    c.setFont("Helvetica", 7.5)
    c.setFillColor(SOFT)
    c.drawString(18 * mm, 12 * mm, "NASA Task Load Index (raw TLX, unweighted), NASA Ames Research Center. Score each "
                 "line 0-100 in steps of 5 (left end = 0).")
    c.showPage()

# ---- 4. end of session ------------------------------------------------------------------------------------
header("End of session", "Fill in once, after the last trial.")
y = H - 40 * mm
field(18 * mm, y, "Participant ID", 60 * mm)
y -= 13 * mm


def choice(q, opts, y, step=38):
    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(INK)
    y = wrap(q, 18 * mm, y, 174 * mm, "Helvetica-Bold", 10)
    y -= 1 * mm
    for k, t in enumerate(opts):
        box(22 * mm + k * step * mm, y - 1.2 * mm)
        c.setFont("Helvetica", 9.5)
        c.setFillColor(INK)
        c.drawString(28 * mm + k * step * mm, y, t)
    return y - 12 * mm


y = choice("Have you assembled surgical instrument trays before?", ["Never", "A few times", "Regularly"], y)
y = choice("Have you used AR or smart glasses before?", ["Never", "Once or twice", "Often"], y)
y = choice("For real tray assembly, which method would you choose?", ["A  Paper sheet", "B  Station check",
                                                                       "C  AR glasses"], y, 45)
y = choice("While wearing the glasses, did you feel any discomfort (eye strain, dizziness, headache)?",
           ["None", "Mild", "Moderate", "Strong"], y)
for q in ["Why did you choose that method?", "What would you change about the glasses guidance?",
          "Any other comments?"]:
    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(INK)
    c.drawString(18 * mm, y, q)
    y -= 2 * mm
    for _ in range(3):
        y -= 9 * mm
        c.setStrokeColor(LINE)
        c.line(18 * mm, y, 192 * mm, y)
    y -= 11 * mm
c.showPage()

# ---- 5. experimenter protocol --------------------------------------------------------------------------------
header("Experimenter protocol - pilot study", "Within-subjects. Each participant assembles the same tray once "
       "per condition. About 25 minutes per participant.")
y = H - 38 * mm
y = wrap(
    "Conditions\n"
    "A  Manual: count sheet + layout diagram (this kit). No glasses. Screen shows no guidance.\n"
    "B  Fixed-station check (optional): no guidance while assembling. The participant may ask for a station "
    "check at any time; press K. The screen lists what is missing or wrong, never where things go.\n"
    "C  AR guidance: XREAL glasses with the live overlay.\n"
    "Main comparison is A vs C. Add B only if there is time; then use the 3-condition order.",
    18 * mm, y, 174 * mm)
y -= 3 * mm
y = wrap(
    "Before each participant\n"
    "- Basket: all 12 instruments on the count sheet + 2 distractors that are NOT on the sheet ("
    + ", ".join(name(d) for d in DISTRACTORS) + "). Shuffle the basket before every trial.\n"
    "- Mat empty, camera sees the whole mat (app shows the tray outline). Laptop screen faces the experimenter.\n"
    "- Run:  cd ~/rubik_solver_AR_surgical && source .venv/bin/activate && python main.py\n"
    "  Study tab: enter participant ID (P01, P02...), pick the condition.",
    18 * mm, y, 174 * mm, size=9.2, lead=12.8)
y -= 3 * mm
y = wrap(
    "Each trial\n"
    "1. Practice (2 min, same for every condition): explain the method with 2 instruments not used in the "
    "trial; remove them afterwards.\n"
    "2. Read the task: 'Assemble the tray from the basket. Leave anything that is not on this tray off it. "
    "Say done when you are finished.'\n"
    "3. Press Start trial as you say 'go'. Press Stop trial when they say 'done'. Do not help or hint.\n"
    "4. Before clearing the mat, check the tray by eye and note in the log if the app's result looks wrong.\n"
    "5. Hand over the NASA-TLX sheet. Then clear the mat and refill/shuffle the basket.\n"
    "B only: unplug the glasses, click 'Open glasses view' (it opens on the laptop), F11 for full screen, and turn it toward "
    "the participant; press K when they ask for a check.  C only: glasses on, check the overlay lines up "
    "with the mat before pressing Start.\n"
    "After the last trial: end-of-session sheet. Results: data/sessions/study_summary.csv.",
    18 * mm, y, 174 * mm, size=9.2, lead=12.8)
y -= 4 * mm
c.setFont("Helvetica-Bold", 10)
c.setFillColor(INK)
c.drawString(18 * mm, y, "Order (alternate so each method goes first equally often)")
y -= 7 * mm
two = ["A, C", "C, A"]
three = ["A, B, C", "B, C, A", "C, A, B", "A, C, B", "B, A, C", "C, B, A"]
heads = ["Participant", "2 conditions", "3 conditions", "Done", "Notes (app result wrong? discomfort?)"]
xs = [18, 42, 70, 100, 115]
c.setFont("Helvetica-Bold", 8.8)
for x, t in zip(xs, heads):
    c.drawString(x * mm, y, t)
y -= 2.5 * mm
for k in range(10):
    y -= 6.6 * mm
    c.setFont("Helvetica", 9)
    c.setFillColor(INK)
    c.drawString(xs[0] * mm, y, f"P{k + 1:02d}")
    c.drawString(xs[1] * mm, y, two[k % 2])
    c.drawString(xs[2] * mm, y, three[k % 6])
    box(xs[3] * mm + 1 * mm, y - 1.2 * mm, 3.8 * mm)
    c.setStrokeColor(LINE)
    c.line(xs[4] * mm, y - 1.5, 192 * mm, y - 1.5)
c.setFont("Helvetica", 7.5)
c.setFillColor(SOFT)
c.drawString(18 * mm, 12 * mm, "Pilot study with 6-10 novices: report it as a pilot (descriptive results, small sample).")
c.showPage()
c.save()
print("saved", OUT)
