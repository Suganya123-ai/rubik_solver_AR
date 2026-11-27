// Run: cd docs/paper && npm install docx@9 && node concept_docx.js concept.docx
// Word version of docs/paper/concept.tex in IEEE conference style (US Letter, two columns, Times New Roman).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  SectionType, BorderStyle, TabStopType, LevelFormat,
} = require("docx");

const FIG = path.join(process.env.HOME, "rubik_solver_AR_surgical/docs/paper/figures");
const OUT = process.argv[2];
const FONT = "Times New Roman";
const RED = "C00000";
const COL = 5040;        // 3.5 in column (dxa)
const GAP = 360;         // 0.25 in between columns
const FULL = 2 * COL + GAP;

// ---- inline markup: *italic*  **bold**  [[red text]]  _{sub} --------------------------------------------
function runs(s, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\]|_\{[^}]+\})/g;
  let last = 0, m;
  const push = (text, extra = {}) => { if (text) out.push(new TextRun({ text, font: FONT, ...base, ...extra })); };
  while ((m = re.exec(s))) {
    push(s.slice(last, m.index));
    const t = m[0];
    if (t.startsWith("**")) push(t.slice(2, -2), { bold: true });
    else if (t.startsWith("*")) push(t.slice(1, -1), { italics: true });
    else if (t.startsWith("[[")) push("[" + t.slice(2, -2) + "]", { color: RED });
    else push(t.slice(2, -1), { subScript: true });
    last = m.index + t.length;
  }
  push(s.slice(last));
  return out;
}

const body = (s, opts = {}) => new Paragraph({
  children: runs(s, { size: 20 }), alignment: AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? undefined : { firstLine: 202 }, spacing: { after: 0, line: 240 },
});
const h1 = (num, s) => new Paragraph({
  children: [new TextRun({ text: `${num}. `, font: FONT, size: 20 }), new TextRun({ text: s, font: FONT, size: 20, smallCaps: true })],
  alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true,
});
const h2 = (letter, s) => new Paragraph({
  children: [new TextRun({ text: `${letter}. ${s}`, font: FONT, size: 20, italics: true })],
  spacing: { before: 120, after: 60 }, keepNext: true,
});
const img = (file, wPx, hPx) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
  children: [new ImageRun({ type: file.endsWith(".png") ? "png" : "jpg", data: fs.readFileSync(path.join(FIG, file)),
    transformation: { width: wPx, height: hPx } })],
});
const figCap = (n, s) => new Paragraph({
  children: [new TextRun({ text: `Fig. ${n}.  `, font: FONT, size: 16 }), ...runs(s, { size: 16 })],
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 200 },
});
const tabCap = (roman, title) => [
  new Paragraph({ children: [new TextRun({ text: `TABLE ${roman}`, font: FONT, size: 16 })], alignment: AlignmentType.CENTER, spacing: { before: 200, after: 0 }, keepNext: true }),
  new Paragraph({ children: [new TextRun({ text: title, font: FONT, size: 16, smallCaps: true })], alignment: AlignmentType.CENTER, spacing: { after: 80 }, keepNext: true }),
];
const equation = (left, num) => new Paragraph({
  tabStops: [{ type: TabStopType.CENTER, position: COL / 2 }, { type: TabStopType.RIGHT, position: COL }],
  children: [new TextRun({ text: "\t", font: FONT, size: 20 }), ...runs(left, { size: 20 }), new TextRun({ text: `\t(${num})`, font: FONT, size: 20 })],
  spacing: { before: 100, after: 100 },
});

// tables: rules above and below the header and at the end, no vertical lines (IEEE look)
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function table(widths, rows, { boldLast = false, note = null, align = [] } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (cells, i) => new TableRow({
    cantSplit: true,
    children: cells.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA },
      margins: { top: 20, bottom: 20, left: 70, right: 70 },
      borders: { left: NONE, right: NONE, top: i === 0 ? RULE : NONE,
        bottom: i === 0 || i === rows.length - 1 ? RULE : NONE },
      children: [new Paragraph({ alignment: align[j] || AlignmentType.LEFT, spacing: { after: 0 }, keepNext: i < rows.length - 1 || !!note, keepLines: true,
        children: runs(c, { size: 16, bold: i === 0 || (boldLast && i === rows.length - 1) }) })],
    })),
  });
  const out = [new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER, rows: rows.map(mk) })];
  if (note) out.push(new Paragraph({ children: runs(note, { size: 14 }), spacing: { before: 40, after: 160 }, alignment: AlignmentType.LEFT }));
  else out.push(new Paragraph({ children: [], spacing: { after: 120 } }));
  return out;
}
const bullet = (lead, s) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 0 },
  children: [...runs(`*${lead}* `, { size: 20 }), ...runs(s, { size: 20 })],
});
const ref = (n, s) => new Paragraph({
  tabStops: [{ type: TabStopType.LEFT, position: 400 }], indent: { left: 400, hanging: 400 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 30 },
  children: [new TextRun({ text: `[${n}]\t`, font: FONT, size: 16 }), ...runs(s, { size: 16 })],
});

// ---- content ---------------------------------------------------------------------------------------------
const titleBlock = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: "From a Rubik’s Cube Tutor to the Sterile Processing Bench: A Low-Cost AR Copilot for Surgical Tray Assembly", font: FONT, size: 48 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: runs("[[Your Name]]", { size: 22 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: runs("[[Department, Institution]]", { size: 20, italics: true }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: runs("[[City, Country]]", { size: 20, italics: true }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 }, children: runs("[[email]]", { size: 20 }) }),
];

const abstract = new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 },
  children: [new TextRun({ text: "Abstract", font: FONT, size: 18, bold: true, italics: true }),
    new TextRun({ text: "—A surgical tray that reaches the operating room with an instrument missing stops the operation while someone fetches it. In a seven-week observation of 562 cases at a U.S. children’s hospital, 26% of cases had at least one instrument error, most often a missing instrument, and cases lost about 10 minutes on average to these delays. Trays are still assembled by hand from paper count sheets, and most errors come from the visual work of identifying and checking instruments. We describe SPD Copilot, an augmented reality (AR) assistant that sees the assembly bench through a small camera clipped to the technician’s consumer see-through glasses and shows, on the same glasses, where the instrument in their hand belongs; it moves on only when that instrument is in its slot. The system grew out of a Rubik’s cube tutor we built first on the same glasses and camera, which used the same loop of seeing an object, knowing its target state, and guiding one physical step at a time. We explain why tray assembly suits this approach, compare it with paper count sheets, tracking systems, inspection stations, and robots, and set out its costs. One bench needs about $2,450 of hardware, while a single delayed case costs about $370 in operating room time alone, so a bench pays for itself after about seven avoided delays. We close with other tasks the same platform can support.", font: FONT, size: 18, bold: true })],
});
const keywords = new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 },
  children: [new TextRun({ text: "Index Terms", font: FONT, size: 18, bold: true, italics: true }),
    new TextRun({ text: "—augmented reality, sterile processing, surgical instruments, cost analysis, assistive systems, human–computer interaction", font: FONT, size: 18, bold: true })],
});

const part1 = [
  abstract, keywords,
  h1("I", "The Problem"),
  body("Every scheduled operation depends on a tray of instruments that a sterile processing technician has assembled earlier in the day. The technician takes the cleaned instruments, identifies each one, checks it, and lays it in its place according to a paper or on-screen count sheet. If an instrument is missing or wrong, nobody finds out until the tray is opened in the operating room. Then the case waits."),
  body("This happens often. Nichol *et al.* [1] placed observers in seven pediatric operating rooms for seven weeks and recorded 562 cases. In 147 of them (26%) at least one instrument error occurred, for 236 errors in total. Missing instruments were the largest group (144 errors), and the study reports an average delay of 10.16 minutes per case. Error types that stem from inspection and identification made up 88.6% of all errors [1]. At a 700-bed academic hospital, Alfred *et al.* [2] reviewed 3,900 reported tray defects over 18 months. Most arose during assembly, together they affected about 5% of 41,799 cases, and a missing instrument was again the most frequent assembly defect."),
  body("The pattern is consistent. The errors happen at one bench, at one moment (when an instrument is picked up, identified, and put down), and they are visual. The tool the technician has at that moment is usually a sheet of paper. Our aim was to put help at exactly that moment."),
  h1("II", "Where It Started: A Rubik’s Cube Tutor"),
  body("The project did not begin in a hospital. In October 2026 we built a live tutor for the Rubik’s cube that ran on XREAL AR glasses. The XREAL Eye, a small camera that clips onto the glasses, looked at the cube in the user’s hands. Its picture is not available to a computer as an ordinary webcam, so we found a way to read it through the XREAL Beam Pro, the small Android computer that drives the glasses. Fig. 2 shows what that camera saw while the tutor scanned a cube. The tutor read the cube’s colours from two views, solved it, and then guided the user one move at a time with arrows drawn over the real cube. It watched each turn as it happened. If the user turned the wrong face, it did not simply restart: it showed how to undo the mistake and carried on. Hand tracking let it follow the cube whether it was held by a corner, an edge, or a face. Fig. 1 shows the tutor guiding a solve."),
  body("The very first version ran on a laptop webcam, but the tutor moved to the glasses’ camera as soon as we could read it, first streaming frames to a laptop and then running entirely on the Beam Pro at 8–11 frames per second. A voice interface and a language model let users ask why a move was needed, and the same approach was extended to a second puzzle, the Pyraminx, with its own solver."),
  body("What we had built, without planning to, was a general loop for physical tasks: see an object, know what it should look like when finished, show one step, check that the step was done, and recover when it was not. A Rubik’s cube is a convenient test bed for that loop because its target state is exact and every mistake is visible. We then looked for a real task with the same structure and a real cost when it goes wrong, and sterile processing fit."),
];

const wide1 = [
  img("cube_moves.jpg", 696, Math.round(696 * 545 / 2728)),
  figCap(1, "The Rubik’s cube tutor guiding a solve (screen recording of 12 October 2026, laptop view). (a) Move 1 of 16: a green arrow on the real cube shows the turn (“Turn the red side, facing you”), the 3D cube beside it, oriented as the user sees the cube, shows the same move, and the tracked hands are drawn in cyan. (b) After a correct turn the tutor confirms it and gives move 4 (“Turn the blue side, on your left”). (c) Move 11, a half turn of the bottom layer, outlined on the real cube and on the 3D model. The same guidance ran on the XREAL glasses."),
];

const part2 = [
  img("cube.png", 336, Math.round(336 * 359 / 972)),
  figCap(2, "The Rubik’s cube tutor as the XREAL Eye camera on the glasses saw it (13 October 2026): the two views of one scan, with the seven cube corners the tutor detected (yellow) and the 3 × 3 sticker grids they define (cyan), from which it read the colours. Drawn from the tutor’s saved scan."),
  h1("III", "From Cube to Tray"),
  body("Table I shows how each part of the cube tutor carried over. The overall loop stayed the same; what changed was what the camera had to recognize and how strict the checks had to be."),
  ...tabCap("I", "How the Cube Tutor Became a Tray Assistant"),
  ...table([1050, 1800, 2190], [
    ["Step", "Rubik’s cube tutor", "SPD Copilot"],
    ["Find the object", "cube detector", "printed tray mat, found without markers"],
    ["Read its state", "sticker colours", "each instrument, its position and angle"],
    ["Target", "solved cube", "count sheet and slot layout"],
    ["Next step", "next move from the solver", "next empty slot, in order"],
    ["Show it", "arrows on the cube", "slot highlight and arrow from the instrument in hand"],
    ["Check it", "tracks the turn", "instrument resting in its slot, within 30 mm and 20°"],
    ["Mistakes", "“undo” guidance", "one spoken correction; step does not advance"],
    ["Hands", "follows a cube held any way", "locks onto the instrument being carried"],
    ["Voice", "coach explains moves", "answers cite the instructions for use"],
    ["Camera", "XREAL Eye on the glasses, via the Beam Pro", "same camera, same route"],
  ]),
  body("In practice the technician works as usual, wearing the glasses. The XREAL Eye, a small camera that clips onto them, sees what the technician sees, and the Beam Pro streams its frames to a laptop, exactly as it did for the cube tutor. The laptop finds the tray mat and recognizes every instrument on it, including the one in the technician’s hand. The glasses show only one thing at a time: where this instrument goes, with an arrow to its slot and a short spoken line such as “tips up, top-right corner.” The step completes only when the instrument has been put down in the right place and the hand has left it; a wrong placement gets a single correction (Fig. 3). Instruments that do not belong on the tray are flagged, and at the end the system checks the whole tray before the technician signs it off."),
  body("Tray assembly suits this approach for four reasons. First, the target is fully specified: a count sheet and a layout define the finished tray as precisely as a solved cube. Second, the errors that matter are visual and occur at one bench, in a sequence, which is exactly where a camera and a display can help. Third, the current aid is paper, so there is no expensive incumbent to replace. Fourth, the cost of a mistake is easy to measure in operating room minutes."),
  h1("IV", "Why This Approach"),
  body("Hospitals already have other ways to fight tray errors. Table II compares them with the approach taken here. Barcode and RFID systems track instruments and trays through reprocessing, but they work by scanning or tagging and do not show the technician where an instrument goes while the tray is being built. Inspection stations check a tray once it is finished, so they catch errors after the work is done and send the tray back for rework. Robots that pack trays [4] and camera systems that count instruments [5] are promising, but robots need a dedicated cell and both are still at the research stage. AR has already shortened instrument handling and assembly tasks for scrub nurses by 21.3% against a paper manual [6], but with several calibrated cameras."),
  ...tabCap("II", "Approaches to Tray Errors (Typical Configurations)"),
  ...table([1380, 620, 560, 1150, 1330], [
    ["Approach", "Guides", "Hand", "Install", "Price"],
    ["Paper count sheet", "no", "no", "none", "paper"],
    ["Barcode / RFID tracking", "no", "no", "tags, scanners", "by quote"],
    ["Inspection station", "no", "no", "fixed station", "by quote"],
    ["Tray-packing robot [4]", "–", "–", "robot cell", "research"],
    ["**SPD Copilot**", "**yes**", "**yes**", "**none**", "**≈$2,450 per bench**"],
  ], { note: "Guides: shows where each instrument goes during assembly. Hand: recognizes the instrument in the technician’s hand. Install: fixed equipment needed.",
       align: [AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.LEFT] }),
  body("The approach acts at the moment the error is made rather than after it. It needs no tags on instruments, no fixed station, and no camera mount, because the camera is worn on the glasses, so it moves with the technician to any bench, and a new tray is added as a count-sheet file rather than a software change. It is also the only option in Table II built entirely from consumer electronics, at about $2,450 per bench. These are design arguments, not yet measured results: a pilot study comparing AR guidance with paper count sheets is designed and will report time, errors, and workload."),
];

const wide2 = [
  img("hud.png", 696, Math.round(696 * 800 / 2576)),
  figCap(3, "SPD Copilot on a session recorded during development with an overhead camera and true-size paper instruments. Left: the laptop view while the user carries the Metzenbaum scissors; their slot is highlighted, an arrow leads to it, and the bottom line gives the remaining offset. Right: the same guidance as the glasses draw it; black is transparent on the see-through lenses."),
];

const part3 = [
  h1("V", "Cost and Benefit"),
  h2("A", "What a bench costs"),
  body("The hardware is consumer electronics (Table III). The glasses list at $649 [7] and the Beam Pro at $199 [8]. The camera is the XREAL Eye add-on ($99 [7]), which clips onto the glasses, so nothing has to be mounted over the bench. Processing runs on a laptop with a graphics processor. We estimate about $2,450 per bench, or under $1,000 where a suitable computer is already available. Software licensing for commercial use is not included."),
  ...tabCap("III", "Hardware for One Assembly Bench"),
  ...table([3840, 1200], [
    ["Item", "Cost (USD)"],
    ["XREAL One Pro see-through glasses [7]", "649"],
    ["XREAL Beam Pro [8]", "199"],
    ["XREAL Eye camera add-on [7]", "99"],
    ["Laptop with graphics processor, estimate", "1,500"],
    ["Total per bench", "≈2,450"],
  ], { boldLast: true, align: [AlignmentType.LEFT, AlignmentType.RIGHT] }),
  h2("B", "What an error costs"),
  body("Operating room time cost a mean of $36 to $37 per minute in California hospitals in fiscal year 2014 [3]; current costs are higher. Combined with the average delay of 10.16 minutes [1], one delayed case costs about"),
  equation("*C*_{delay} ≈ 10.16 min × $36.5/min ≈ $370", 1),
  body("in operating room time alone, before overtime, rescheduled cases, re-sterilization, or any harm to the patient. On these numbers, one bench costs as much as", { noIndent: true }),
  equation("*N*_{break-even} = $2,450 ÷ $370 ≈ 6.6", 2),
  body("delayed cases. Put simply, a bench pays for itself after about seven avoided delays.", { noIndent: true }),
  h2("C", "An example hospital"),
  body("The hospital studied by Alfred *et al.* [2] performed about 27,900 cases a year (41,799 in 18 months), and tray defects affected about 5% of them, roughly 1,390 cases a year. If each lost the average 10.16 minutes observed by Nichol *et al.* [1], these defects cost about $516,000 a year in operating room time. This combines figures from two hospitals and should be read as an order of magnitude. We do not yet know what share of these errors guidance would prevent, which is what the pilot will measure, so Table IV shows several cases for a deployment of ten benches (about $24,500)."),
  ...tabCap("IV", "Illustrative Savings for Ten Benches ($24,500)"),
  ...table([1500, 2140, 1400], [
    ["Defects prevented", "OR time saved per year", "Payback"],
    ["5%", "$25,800", "11 months"],
    ["10%", "$51,700", "6 months"],
    ["25%", "$129,100", "2.3 months"],
  ], { note: "Based on 1,393 affected cases a year at $370 each; operating room time only.",
       align: [AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.CENTER] }),
  body("Even the most cautious case recovers the hardware within a year. Operating room time is only part of the benefit. Fewer reprocessed trays, faster training of new technicians who are guided on the job, and an automatic assembly record with a photograph for each tray all add value that we have not priced here."),
  h1("VI", "Other Use Cases"),
  body("Nothing in the core is specific to surgery. The same loop runs today on the Rubik’s cube and the Pyraminx, on an eight-step lockout/tagout procedure for isolating a pump before maintenance, and on four surgical trays, including a 127-instrument organ procurement set built directly from a published count sheet. Any task with a known target arrangement and visual mistakes is a candidate:"),
  bullet("other medical kits:", "dental, oral surgery, and veterinary trays; orthopedic loaner sets; crash carts and anesthesia carts that must be restocked to a list;"),
  bullet("maintenance and safety:", "tool control on aircraft maintenance shadow boards, lockout/tagout, and equipment checklists;"),
  bullet("manufacturing and logistics:", "kitting, assembly of small batches, and packing orders against a pick list;"),
  bullet("laboratories and training:", "bench protocols, kit preparation, and teaching hands-on skills, which is where the cube tutor started."),
  h1("VII", "Limits and Next Steps"),
  body("SPD Copilot is a research prototype, not a medical device. So far it has been trained and tested with true-size paper instruments and 3D-printed stand-ins rather than steel; the camera route itself is proven, since the cube tutor ran on the XREAL Eye, but the tray results so far were recorded with an overhead camera, the tray version of the bridge has been tested only with a simulated phone, and head-worn tray frames will need their own training data; the overlay is not yet anchored to the tray as a hologram; and the effect on assembly time and errors has not yet been measured. The next steps are running the Eye camera on the device, the pilot study against paper count sheets, recordings with steel instruments and sterile processing staff, and a hospital pilot that measures delays before and after. A companion paper [9] gives the technical details and the system’s measured recognition accuracy and speed."),
  h1("VIII", "Conclusion"),
  body("Missing instruments delay surgery, and they come from a visual task that is still done from paper. A tutor we first built for the Rubik’s cube showed that a camera, a pair of consumer AR glasses, and a strict one-step-at-a-time loop can guide physical work and catch mistakes as they happen. Applied to the sterile processing bench, that loop costs about $2,450 per bench and pays for itself after about seven avoided delays. The pilot study will show how many delays it actually prevents."),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true,
    children: [new TextRun({ text: "Acknowledgment", font: FONT, size: 20, smallCaps: true })] }),
  body("[[Funding and thanks.]] The author used Claude (Anthropic), an AI assistant, to help build the software and to draft and edit the text of this paper. The author reviewed all content, checked every figure against its source, and takes full responsibility for the paper."),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true,
    children: [new TextRun({ text: "References", font: FONT, size: 20, smallCaps: true })] }),
  ref(1, "P. F. Nichol *et al.*, “Observed rates of surgical instrument errors point to visualization tasks as being a critically vulnerable point in sterile processing and a significant cause of lost chargeable OR minutes,” *BMC Surg.*, vol. 24, Art. no. 110, 2024, doi: 10.1186/s12893-024-02407-1."),
  ref(2, "M. Alfred, K. Catchpole, E. Huffer, L. Fredendall, and K. M. Taaffe, “Work systems analysis of sterile processing: Assembly,” *BMJ Qual. Saf.*, vol. 30, no. 4, pp. 271–282, 2021, doi: 10.1136/bmjqs-2019-010740."),
  ref(3, "C. P. Childers and M. Maggard-Gibbons, “Understanding costs of care in the operating room,” *JAMA Surg.*, vol. 153, no. 4, Art. no. e176233, 2018."),
  ref(4, "R. Sankaranarayanan *et al.*, “Towards autonomous instrument tray assembly for sterile processing applications,” arXiv:2602.01679, 2026."),
  ref(5, "E. S. Deol *et al.*, “Artificial intelligence model for automated surgical instrument detection and counting: An experimental proof-of-concept study,” *Patient Saf. Surg.*, vol. 18, Art. no. 24, 2024, doi: 10.1186/s13037-024-00406-y."),
  ref(6, "S. Li, J. Kreimeier *et al.*, “Multi-camera AR guidance system for surgical instrument handling and assembly: Investigating workload and efficiency,” arXiv:2606.04992, 2026."),
  ref(7, "XREAL, “XREAL One Pro begins general availability as company expands AR glasses capabilities with modular camera,” press release, Jun. 18, 2025."),
  ref(8, "XREAL, “XREAL product catalog,” online store. Accessed: Nov. 26, 2026. [Online]. Available: https://us.shop.xreal.com/collections/xreal-product-catalog"),
  ref(9, "[[Your Name]], “SPD Copilot: Hand-aware augmented reality guidance for surgical instrument tray assembly,” [[venue / in preparation]]."),
];

// ---- sections: one column for the title and wide figures, two columns for text ---------------------------
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const one = (children, first = false) => ({ properties: { page, ...(first ? {} : { type: SectionType.CONTINUOUS }), column: { count: 1 } }, children });
const two = (children) => ({ properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: GAP, equalWidth: true } }, children });

const doc = new Document({
  creator: "SPD Copilot",
  title: "From a Rubik’s Cube Tutor to the Sterile Processing Bench",
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [one(titleBlock, true), two(part1), one(wide1), two(part2), one(wide2), two(part3)],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
