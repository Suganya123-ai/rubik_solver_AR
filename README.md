# Surgical Tray Organizer

Real-time surgical tray assistant for sterile processing (SPD) technicians: a camera looks down at a
tray, and the app checks each instrument's zone and slot, lists missing and extra instruments, guides
placement step by step, and answers questions grounded in the live tray state.

**Research/demo prototype, not a clinical device.** Full brief: [CLAUDE.md](CLAUDE.md).

**Taking over the project? Start with [docs/HANDOVER.md](docs/HANDOVER.md)**: setup, what to read, every important
file, and the next step (training on the 3D-printed instruments).

Status: app, guidance, glasses mode, logging and real LLM answers are done. Real detection is a
trained YOLO segmentation model (`weights/best.pt`): the full data pipeline (record → auto-label →
review → dataset → train → evaluate) is in `training/`, see **[training/RECORDING_GUIDE.md](training/RECORDING_GUIDE.md)**.
Until a model is trained, the app falls back to draggable mock instruments (`detector.type: auto`).

### Detection

- YOLO26-seg finds and outlines each instrument; ByteTrack keeps IDs; each tool's class is a vote over
  the last 8 frames (no flicker); a tool briefly missed is kept for 4 frames.
- Orientation from the mask's long axis; which end is the tip from where the mass sits
  (`tip_rule` per instrument: handles are heavier, the mirror's head is at the tip, double-ended tools
  only have an axis).
- Runs on a background thread (M1 GPU via `mps`), always on the newest camera frame.
- Per-frame processing is ~6 ms at 1080p (zone lookup limited to each tool's box).
- Camera resolution and model input size match the training captures (1920x1080, 1024 px), so tools
  appear at the size the model learned; size is a clue for look-alikes.
- Replay a recording through the model: `python main.py --source data/captures/<session>/frames`.
- Public data (HOSPI-Tools, dental dataset), the zero-shot instrument finder (YOLOE) and photo matching
  (DINOv2) are summarised, with measured results and licences, in
  **[training/PUBLIC_DATA.md](training/PUBLIC_DATA.md)**.

### Copilot (agent layer, brief §4B)

Type or say (hold **F2** on the laptop, **Space** in the glasses window; speech is transcribed locally
with faster-whisper):

| Say | What happens |
|---|---|
| "start tray for case 4471" | Loads the case from the (mock) schedule, selects its tray, starts guided setup |
| "I can't find the Kelly hemostat" | (Mock) inventory: same-type spare → just take it; else allowed substitute → asks to confirm |
| "can I substitute?" / "can I use X instead of Y?" | Answer from the policy/IFU documents **with citations** (`config/docs/`, sample docs) |
| "sign off" | Safety gate checks every slot, extras, tray identity and recognition confidence |
| "confirm" / "cancel" | Every consequential action (substitution, notification, release) waits for this |
| anything else | Grounded answer from the tray state + instrument knowledge |

The procedure is a fixed state machine (idle → assembling → awaiting sign-off → released); the LLM only
picks among allowed actions. Proactive alerts (e.g. a tool in the wrong zone for 1.5 s) are shown and
spoken, rate-limited. Release writes an **assembly record** (`data/records/<case>_<time>/record.md` +
`.json` + evidence photo); every agent step goes to an audit log (`data/audit/`). Mocked: case schedule
(`config/mock/cases.yaml`), inventory (`config/mock/inventory.yaml`), notifications, supervisor approval.
Approved exceptions (e.g. a substitute) count as done in guidance and show as "exception approved".

**Damage check (research doc step 5).** Each tracked tool is checked in the background against a memory
of what *good* instruments of that type look like (DINOv2 patches, PatchCore-style; trained on good
instruments only: `python -m training.fit_anomaly`). A possible defect is outlined in magenta
("⚠ INSPECT: unusual surface near the tip"), announced, and **blocks release** until the technician
says "it's fine" (recorded as inspected) or "it's damaged" (mock repair work order + spare/substitute
lookup). Measured on synthetic damage (no real damaged instruments yet): 3.6% false alarms, 68% of stains
and 42% of bent tips caught (sensitive setting: 8% / 92% / 66%). With mock tools: select one and press **X**.

**Same agent core, second procedure (platform).** `config/procedures/*.yaml` are step procedures; work
orders (`config/mock/work_orders.yaml`) say which applies. "start lockout for work order 7781" runs an
8-step pump lockout/tagout: strict order (no skipping), cited answers from `PROC-LOTO-002` (sample),
a zero-shot camera check for expected objects (padlock, tag), an explicit "zero energy verified"
phrase, photos per step, and a permit record on "close the permit" + "confirm".

**Knowledge capture.** "write the work instruction" (or the Copilot-tab button) drafts a work instruction
from what was actually done in the job: placement / step order, spoken remarks, alerts, corrections and
exceptions. Saved next to the record, marked as a draft for expert review.

**Privacy.** Evidence photos have faces blurred (OpenCV YuNet); logs, records and audit trails older
than `privacy.retention_days` (30) are deleted at start-up; sign-off records whether it was spoken.

**The tray follows you (no markers, on by default).** Every other frame, on a background thread:
1. *Printed mat:* the printed mat's details (labels, zone borders; `training/make_mat.py`) are matched to
   the picture (SIFT + RANSAC homography). Synthetic test: 40/40 found, 0.6 px median corner error; while
   moving and rotating with a hand over it half the time: 1.6 px median, 2.4 px worst.
2. *Outline* (real trays without a print): largest tray-shaped quadrilateral; 28-39/40, ~11 px.
Sudden jumps are only accepted when seen twice; a briefly hidden tray keeps its last position. Zones,
slots, ghosts and mock tools all move with the tray. Setup tab shows which method is locked on.

**Picked-up tools.** A tool being carried (moving, touched by skin, or dragged in the mock demo) gets its
slot pulsing, an arrow and "Kelly hemostat → B1, Clamping zone, tips up" on the laptop and the glasses,
spoken once per pickup; a tool that isn't in this tray gets "isn't needed in this tray".

**Any question.** Answers use the instrument knowledge, the live tray state and the policy/IFU documents
(cited, e.g. [IFU-SAMPLE §1]). If none of them cover it, a general-knowledge answer is given but always
starts with "General knowledge (not from your documents):" (`llm.allow_general`, default on).

**Real manufacturer IFUs.** Put PDFs in `data/docs/pdf/` and run `python -m training.ingest_docs`: each
becomes cited passages ([IFU-INTEGRA-CARE p.3]). Loaded now: Integra "Care and Handling of Surgical and
Dental Instruments", Miltex/Padgett instrument IFU, instruMED reprocessing instructions (public PDFs, kept
locally in the git-ignored `data/docs/`, not redistributed). When real IFUs are present the fictional
IFU-SAMPLE is dropped; the hospital policies (POL-SPD-*) stay samples until Baptist shares theirs. Search
adds SPD synonyms (ratchet → open position / box lock, rust → corrosion, ...) so wording differences don't
hide the right page.

**Look-alikes: second-stage classifier + real size.**
- `python -m training.build_crops` + `python -m training.train_classifier` train a classifier on
  high-resolution instrument crops (`weights/fine_cls.pt`). The app re-checks every detected name with it,
  but the classifier may only change a name *within the same family* (`config/lookalike_groups.yaml`:
  Kelly ↔ mosquito, never scissors ↔ retractor), or when the detector itself is unsure.
  `python -m training.eval_cascade` compares detector alone vs detector + classifier.
- Each instrument's length is measured in mm on the tracked tray; if a "Kelly" measures like a mosquito
  (> 6% off and twice as close to the look-alike), the HUD says so. The nominal lengths in
  `config/instruments/*.yaml` are catalogue values: **replace them with your instruments' measured lengths**.

**Any tray from a count sheet.** `python -m training.make_tray <list.txt> --id ... --name ... --source ...`
turns a published or hospital set list into a tray: lines matched to known instruments (and to classes
the public model already knows), unknown ones become stub instrument files (no invented facts), zones per
family laid out automatically (many ringed instruments = stringers). Added this way: Minor General Set
(Surgical Holdings list) and Organ Procurement Set (a 127-instrument count sheet; too big for one view).

**Open or closed.** Ringed instruments and scissors are checked open vs closed (classifier trained on an
MIT-licensed open/closed dataset); a closed one shows "open the ratchet" and blocks release, citing the
real IFU rule (sterilize in the open position, [IFU-MILTEX-EXAMPLE p.2]). Mock demo: select a tool, **C**.

**Instrument codes (UDI / DataMatrix).** Read about once a second in the background (zxing-cpp), matched
to the tool they sit on and looked up in the mock registry (`config/mock/udi.yaml`): "UDI KH-0001 ✓", or
an alert when the code and the camera disagree. `python -m training.make_codes` prints labels for the
demo instruments. Printed labels are read reliably from ~3 px/mm (a 1080p camera over a whole tray gives
~2 px/mm: move closer or use 4K); real laser-etched codes need a close-up.

**Recording for the dataset.** Setup tab: tick the technician's consent, then "Record this session":
frames (only when the picture changes, faces blurred) go to `data/captures/` as a `mixed` session ready
for auto-label → review → train. A red "● REC dataset" shows on the laptop and glasses while recording.

`python main.py --serve` also streams the live TrayState + Copilot state on `ws://<laptop>:8765/state`
for a future Unity / Android XR client.

### Questions (LLM)

Answers come only from the tray state + `config/instruments/*.yaml`, stream in word by word, and show
on the glasses HUD. `llm.provider: auto` in `config/settings.yaml` picks the first configured service:
Azure OpenAI → OpenAI → Claude → Gemini → local Ollama → built-in offline answers. Keys go in `.env`
(see `.env.example`); Azure settings are also read from `~/.cube_tutor_llm.env`. If the service fails
mid-demo (no network), the app answers from the built-in offline rules instead. Every question is
logged with the provider and latency.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -r requirements-dev.txt

python main.py                  # laptop mode, webcam from config/settings.yaml
python main.py --no-camera      # synthetic bench, no webcam needed
python main.py --camera 1       # external overhead USB webcam
python main.py --mode glasses   # full-screen HUD on the XREAL One Pro (second display)
python main.py --tray oral_surgery --scene messy
python main.py --source data/captures/<session>/frames   # replay a recording
python main.py --weights weights/v1.pt                   # a specific model
python main.py --serve                                   # + live state on ws://<laptop>:8765/state
pytest                          # logic tests (no camera or display needed)
python -m tools.record_demo      # backup demo videos -> data/demo/demo_laptop.mp4, demo_glasses.mp4 (~3 min)
```

macOS asks for camera permission the first time (for Terminal / VS Code). If the camera can't be
opened, the app falls back to the synthetic bench.

## Using it

| Action | How |
|---|---|
| Move a mock tool | drag it |
| Rotate | scroll wheel over it (Shift = fine steps) |
| Flip tips/handle | right-click |
| Remove | select + Delete |
| "This tool" for questions | click a tool (else: the one closest to the frame centre) |
| Demo scenes | Setup tab: **Kit on bench** (guided setup), **Messy tray** (fix-up), **Fill correctly**, **Clear** |
| Modes | **Check** (green/red + missing/extra), **Guided setup** (one slot at a time), **Fix-up** (corrections in order) |
| Calibrate to a real tray/mat | Setup tab → Calibrate, click the 4 corners TL, TR, BR, BL (saved to `data/calibration.json`) |
| Glasses view | Setup tab → *Open glasses view*. On the One Pro (external display) it opens full-screen. Keys: V camera on/off, G/F/N modes, B kit on bench, Esc close |
| User study | Study tab: participant + condition (A/B/C), Start/Stop trial → `data/sessions/study_summary.csv`; *Export events CSV* |

Every session writes a JSONL event log to `data/sessions/` (placements, wrong zones, corrections,
guidance steps, questions, completion), debounced so dragging doesn't spam events.

## Layout

```
main.py                    entry point (--mode laptop|glasses)
config/settings.yaml       camera, detector/LLM choice, tolerances, logging, glasses options
config/trays/*.yaml        zones + slots (position, angle, guided order) per tray = the count sheet
config/instruments/*.yaml  knowledge base per instrument (the LLM's ground truth)
app/state.py               Detection, ToolState, SlotState, TrayState
app/layout.py              tray mm <-> pixels (homography), calibration, zone of a tool (mask area)
app/guidance.py            slot matching, placement status, hints, guided + fix-up steps
app/tray_id.py             which tray is this? (weighted content matching over frames)
app/pipeline.py            frame -> detector -> layout -> guidance -> TrayState (no Qt)
app/detectors/             base (interface), mock, yolo (Phase 2 adapter)
app/llm/                   base (interface, grounded prompt, provider choice), azure/openai, claude,
                           gemini, ollama, mock (offline answers)
app/defects/               interface + stub (future work)
app/logging/               session JSONL log, study mode + CSV
app/ui/                    controller, shared HUD painter, laptop + glasses windows
app/agent/                  orchestrator (state machine + LLM routing), planner, procedure (step procedures,
                           work orders), knowledge (work-instruction drafts), rag (policy search with
                           citations), tools/ (mock inventory, notifications), safety_gate, documentation,
                           audit_log
app/defects/               anomaly (PatchCore-style damage check), mock (demo damage), stub
app/privacy.py             face blurring for evidence, retention
app/tray_finder.py         tray following: printed-mat matching + outline fallback, smoothing
app/udi.py, app/recorder.py  instrument code reading; consented session recording for training data
app/voice/                 stt (push-to-talk, faster-whisper), tts (spoken steps / alerts)
app/server.py              ws://…:8765/state stream for an AR client
config/docs/, config/mock/ sample policy/IFU/LOTO docs (fictional), mock cases, inventory, work orders
config/procedures/         step procedures for the agent core (lockout/tagout)
app/pose.py, app/tracking.py  tool angle + tip end from the mask; class voting / smoothing per track
training/                  capture, autolabel (empty mat / YOLOE finder / model), review, build_dataset
                           (+cut-and-paste scenes), train_yolo, eval (confusion matrix, look-alikes),
                           make_mat, import_hospi / import_dental / merge_datasets (public pre-training),
                           gallery_eval (photo matching)
app/identify/gallery.py    DINOv2 photo matching (enrol an instrument from photos, no retraining)
app/identify/fine.py       second-stage look-alike classifier + family-limited cascade rule
app/size_check.py          instrument length in mm from the mask + look-alike size note
tests/                     layout, guidance, tray ID, LLM context, logging
```

Adding a tray or instrument is YAML only: drop a file into `config/trays/` or `config/instruments/`.

## Coordinates

Tray millimetres, x to the right, y down (y = 0 is the top edge of the tray). Angles: 90 = tips
toward the top of the tray, counter-clockwise positive. Slot centres are the instrument's area
centroid, which is what a segmentation mask's centroid gives.

## Next phases

Two-week plan: record + train on the real instruments (then a crop classifier for the look-alikes if
the evaluation shows it's needed), markerless tray finding, automatic tray recognition polish. Out of scope for now: DEIMv2 benchmark, Blender synthetic data, defects.
