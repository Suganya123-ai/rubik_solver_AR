# SPD Copilot: Handover

*For whoever continues the project. Written 27 Nov 2026, when the original developer stopped. Fill in the names and
contacts marked `[ ]`.*

> Research and demo prototype. **Not a clinical device.**

---

## Contents

0. [Read this first](#0-read-this-first)
1. [What SPD Copilot is](#1-what-spd-copilot-is)
2. [Where everything is](#2-where-everything-is)
3. [Set up a new machine](#3-set-up-a-new-machine)
4. [What to read, in order](#4-what-to-read-in-order)
5. [How the system works](#5-how-the-system-works)
6. [File-by-file guide](#6-file-by-file-guide)
7. [Data and models](#7-data-and-models)
8. [The next step: train on the 3D-printed instruments](#8-the-next-step-train-on-the-3d-printed-instruments)
9. [After that: the rest of the road map](#9-after-that-the-rest-of-the-road-map)
10. [Gotchas](#10-gotchas)
11. [Hardware, accounts and people](#11-hardware-accounts-and-people)
12. [Glossary](#12-glossary)

---

## 0. Read this first

**In one paragraph.** SPD Copilot helps a sterile-processing (SPD) technician put the right surgical instruments
into the right places in a tray. A camera looks down at the tray. The app finds every instrument, works out which
one is in the technician's hand, and tells them where it goes: one instrument at a time, on a laptop screen or in
XREAL AR glasses. It also answers questions with citations (IFU and policy), runs a sign-off check before a tray is
released, and logs everything for a user study. It grew out of an earlier project of ours: a Rubik's cube tutor that
guided moves through the XREAL glasses' camera.

**Where it stands (27 Nov 2026).**

| Works and is measured | Built but not tried for real | Not started |
|---|---|---|
| The full app on a MacBook with an overhead iPhone camera, using a **paper cut-out kit** of 12 instruments | The Android bridge that uses the **XREAL Eye** camera on the glasses (built and tested against a simulated phone, never run on the Beam Pro) | The **pilot study** (kit, blind mode and analysis script are ready; no participants yet) |
| Detector: 227 of 231 instruments found on a test clip it never saw, all named right, 0 false alarms | **3D-printed working instruments** (printed; designs checked in simulation; never filmed) | Real **steel** instruments (the steel-trained models exist; no recordings) |
| Hand tracking (which tool is in the hand), one-at-a-time guidance, tray tracking without markers | | |
| Two IEEE papers (technical paper; concept paper with cost analysis), a slide kit | | |

**The next step** is to teach the detector the 3D-printed instruments, which are already printed. [Section 8](#8-the-next-step-train-on-the-3d-printed-instruments) is a complete runbook: about 30 minutes of recording, 2–3 hours of
checking labels, one night of training.

**Day-one checklist**

1. [ ] Get repository access and check out the `surgical-tray` branch (§3.1).
2. [ ] Get the data and model package (about 5 GB) from the previous owner and copy it in (§3.4).
3. [ ] Set up Python and check that `pytest` passes 59 tests and `python -m analysis.naming_check` gives 227/231 (§3.5).
4. [ ] Run the app on a recording: `python main.py --source data/captures/20261124_003637_mixed_basic_general_surgery/frames` (§3.6).
5. [ ] Read the documents in §4 (about half a day).
6. [ ] Set up the bench (printed mat, overhead camera, light) and run the app live with the paper kit (§3.7).
7. [ ] Start §8.

---

## 1. What SPD Copilot is

### 1.1 The problem

Instruments come back from surgery, are cleaned, and are put back into trays by SPD technicians, working from a
count sheet. Mistakes are common and expensive:

- In an observational study of 562 operations, **26% had an instrument error**, and errors delayed cases by about 10 minutes on average.
- Operating-room time costs about **$36–37 per minute**, so each delayed case costs roughly **$370**.

(Sources: Nichol et al., *BMC Surgery* 24:110, 2024; Childers & Maggard-Gibbons, *JAMA Surgery* 153(4), 2018.
Full references are in `docs/paper/concept.tex`.)

### 1.2 The solution

A camera and AR glasses at the assembly bench:

1. **See:** find and outline every instrument on the tray, and follow the tray as it moves (no markers).
2. **Know which tool is in the hand:** MediaPipe hand tracking plus movement means "picked up".
3. **Guide, one item at a time:** show and say where the held tool goes ("Kelly hemostat → B1, Clamping, tips up"). The guidance stays on that tool until it lies still in its slot with no hand on it. A wrong placement must be fixed before the guide moves on.
4. **Check:** list what's missing, extra, or in the wrong zone; check the tray's identity; flag recognition doubts.
5. **Copilot:** answer questions from the documents with citations; handle substitutions and sign-off. Every consequential action waits for a human "confirm".
6. **Record:** keep event logs, assembly records with evidence photos (faces blurred), and study measurements.

### 1.3 How it started

The same loop (see → work out the next move → show it in the glasses → check it was done) first ran as a **Rubik's
cube tutor** on the XREAL glasses (Oct 2026, the other branches of this repository). The cube tutor proved that the
**XREAL Eye camera** can be read through the **Beam Pro** and that the HUD can run in the glasses. The tray
project reuses that pipeline idea, the hand tracking, the glasses display and the camera route. The papers explain
why a tray is a better use of the loop than a cube: real cost, a fixed "solution" (the count sheet), and an error
that's easy to measure.

### 1.4 Who it's for, and the business case

The concept paper (`docs/paper/concept.tex`/`.pdf`) has the numbers:

- **Hardware per bench:** about $2,450 (XREAL One Pro $649, Beam Pro $199, Eye $99, laptop about $1,500). The Beam Pro price was taken from a search listing: **check it**.
- **Break-even:** about 7 avoided delayed cases.
- **Scenarios** for 10 benches are given. They are **scenarios only**: there are no measured savings until the pilot study runs.

Other use cases are in the papers too (other tray types, maintenance lockout/tagout, kitting). The agent core
already runs a second procedure, a pump lockout/tagout (see §5).

---

## 2. Where everything is

| What | Where | Notes |
|---|---|---|
| **Code** | GitHub `Suganya123-ai/rubik_solver_AR`, branch **`surgical-tray`** | An *orphan* branch: it shares no history with the cube branches, and checking it out gives only the tray project. Ask the owner for access. |
| **Data + models** (recordings, labels, test sets, trained weights) | Handover package made with `tools/pack_handover.sh` (about 5 GB), on a drive from the previous owner | Not in git (too big). §3.4 |
| Papers, figures, slide kit | `docs/paper/` (in git) | LaTeX source + PDFs. Desktop copies were also made. |
| Study kit (count sheet, layout, NASA-TLX, questionnaire, protocol) | `docs/study/SPD_Study_Kit.pdf`, generator `docs/study/make_kit.py` | |
| 3D-print models (STL) | `data/print_models_functional/` (working, hinged) and `data/print_models/` (flat) | in the data package; generators in `tools/` |
| Paper cut-out kits, tray mats | `data/paper_kit/`, `data/mats/` | in the data package; the mat can be regenerated (`training/make_mat.py`) |
| Full history of what was done | `docs/PROJECT_HISTORY.md` | day by day, every model and fix |
| This handover | `docs/HANDOVER.md` + `docs/HANDOVER.pdf` | after editing the `.md`: `pip install markdown`, then `python docs/make_handover_pdf.py` (needs Google Chrome) |
| Original brief | `CLAUDE.md` | the plan the project started from (written for Claude Code) |
| Original research plan PDF ("FPV + Agentic AI", SPD Copilot) | **not in the repo** | ask the owner `[ ]` |
| API keys | your own `.env` (never committed) | §3.3 |

---

## 3. Set up a new machine

Tested route: **macOS on Apple Silicon** (M1 Pro), Python 3.13.7. Linux or Windows with an NVIDIA GPU should work
for training and replays (the code picks `mps` → `cuda` → `cpu`). The live app, voice (`say`) and Continuity
Camera are macOS-specific.

### 3.1 Get the code

```bash
git clone https://github.com/Suganya123-ai/rubik_solver_AR.git spd_copilot
cd spd_copilot
git checkout surgical-tray
```

### 3.2 Python environment

```bash
python3.13 -m venv .venv            # 3.11+ works; 3.13.7 is what was used
source .venv/bin/activate
pip install -r requirements-dev.txt  # loose versions + pytest
# or, to match the working machine exactly:
pip install -r requirements-lock.txt
```

On first use, some things download by themselves:

- Ultralytics base models (`yolo26s-seg.pt`, `yoloe-26s-seg.pt`, `mobile_sam.pt`, `mobileclip2_b.ts`), into the project folder. Only needed for training from scratch and for auto-labelling.
- The faster-whisper speech model (`base.en`, about 145 MB).

**Other tools** (only for some jobs):

| For | Install |
|---|---|
| Building the papers | `brew install tectonic`, then `cd docs/paper && tectonic main.tex` |
| The Word version of the concept paper | Node.js; `cd docs/paper && npm install docx@9 && node concept_docx.js concept.docx` |
| The Beam Pro app | Java 17+, the Android SDK (platform 35, build-tools) and `adb` (§9.2) |
| An offline LLM | Ollama, `ollama pull qwen3:8b` |

### 3.3 Keys (optional)

The app works with **no keys**: questions are then answered by the built-in offline rules (`app/llm/mock.py`). For
real answers:

```bash
cp .env.example .env    # then fill in ONE provider
```

- `llm.provider: auto` picks the first one configured: Azure OpenAI → OpenAI → Claude → Gemini → Ollama → offline.
- Azure settings are also read from `~/.cube_tutor_llm.env` (shared with the cube tutor).
- `ROBOFLOW_API_KEY` is only needed to download the public datasets again.
- **Use your own keys.** Never commit `.env`. Never paste a key into a document or screenshot.

### 3.4 Data and models

On the old machine (already done, or redo it):

```bash
zsh tools/pack_handover.sh /Volumes/<drive>/SPD_Copilot_handover          # about 5 GB
zsh tools/pack_handover.sh /Volumes/<drive>/SPD_Copilot_handover --all    # the whole data/ folder (~15 GB)
```

On the new machine, from the project folder:

```bash
rsync -a /Volumes/<drive>/SPD_Copilot_handover/ ./
python -m tools.fix_dataset_paths      # every data.yaml stores an absolute path: point them here
```

What the package holds: every trained model (`weights/`), all recordings and their labels, the test sets that
`training/select_model.py` uses (`paper_v3`, `fresh_test`, `held_test`, `robust/*`), the round-4 training set
(`paper_v7`), the paper's measured numbers, the kits, the STL files, the logs and the IFU passages. It leaves out
the older round datasets and the raw public datasets, which can be rebuilt (§7.4).

### 3.5 Check that it works

```bash
pytest                               # 59 passed (no camera or display needed)
python -m analysis.naming_check      # {"instruments": 231, "found": 227, "named_right": 227, "false_alarms": 0}
```

If the naming check gives these numbers, the models, the test data and the environment all match the paper.

### 3.6 Run it without the bench

```bash
python main.py --no-camera           # synthetic bench with draggable mock instruments
python main.py --source data/captures/20261124_003637_mixed_basic_general_surgery/frames   # replay a real recording
```

In the window, **Copilot** tab → **Case:** 4471 → **Start**: the guide begins. Drag mock tools (scroll to rotate,
right-click to flip). Hold **F2** to talk.

### 3.7 Run it live on the bench

1. **Mat:** `python -m training.make_mat --tray basic_general_surgery`. Print `data/mats/basic_general_surgery.pdf` at **100% / actual size** on A4, tape the sheets together, lay it flat and tape it down. Black-and-white printing is fine.
2. **Camera** overhead, looking straight down at the whole mat plus a hand-width around it. The original setup was an **iPhone 14 Pro Max through Continuity Camera**, mounted upside down (`camera.flip: both`), Center Stage **off**, 1920×1080.
3. **Light:** even and diffuse. No hard spotlight (glare).
4. **Instruments:** the paper kit (cut-outs of `data/paper_kit/SPD_Paper_Kit_Basic_and_Oral.pdf`), or the 3D prints once §8 is done.
5. **Start it:** `python main.py` uses the camera in `config/settings.yaml` (index 1). If the index changed (it does when other cameras or the glasses are plugged in), use `python main.py --camera 2`.
6. The top-right corner shows the tray status. When the mat is found, the zones line up with the paper. If the camera or mat was moved, press **T** (search afresh) or delete `data/tray_position.json`.
7. **Glasses:** plug in the XREAL One Pro and set it as an **extended** display (not mirrored) with the MacBook as the main display. Then **Setup** tab → **Open glasses view**, or start with `python main.py --mode glasses`.

macOS asks for camera permission for the program that starts Python (Terminal, VS Code). If the camera can't be
opened, the app quietly falls back to the synthetic bench, and the session log records `camera_failed`.

---

## 4. What to read, in order

| # | Read | Why | Time |
|---|---|---|---|
| 1 | This document | the map | 1 h |
| 2 | `docs/paper/concept.pdf` (4 pages) | problem, origin, cost case, use cases | 20 min |
| 3 | `docs/paper/main.pdf` (7 pages) | the technical design and every measured result | 45 min |
| 4 | `README.md` | features and how to drive the app | 20 min |
| 5 | `docs/PROJECT_HISTORY.md` §§2, 9, 11, 13 | what was tried, every model, every bug and its fix, known weaknesses | 1 h |
| 6 | `config/settings.yaml`, `config/trays/basic_general_surgery.yaml`, one `config/instruments/*.yaml` | how a tray and an instrument are described | 15 min |
| 7 | `app/pipeline.py` → `app/focus.py` → `app/guidance.py` | the heart of the runtime (§5) | 1–2 h |
| 8 | `training/RECORDING_GUIDE.md`, then `training/recipes/README.md`, `analysis/README.md` | how data becomes a model and how models are compared | 45 min |
| 9 | `data/print_models_functional/README.md` | the printed kit you will train on | 10 min |
| 10 | `CLAUDE.md` | the original brief (some of it is still future work) | 30 min |

Optional: `training/PUBLIC_DATA.md` (public datasets and licences), `android_bridge/README.md` (glasses camera),
`docs/paper/slide_kit.pdf` (talk material).

---

## 5. How the system works

```
camera / recording / Beam Pro bridge
        |  frames (QThread in app/capture.py, or app/bridge.py)
        v
app/pipeline.py   Pipeline.process(frame), every frame:
   1. detector   app/detectors/yolo.py   YOLO26-seg + ByteTrack ids          } run in
   2. hands      app/hands.py            MediaPipe, 21 points per hand       } parallel
   3. tracking   app/tracking.py         class vote over 8 frames; keeps briefly missed tools
   4. tray       app/tray_finder.py      printed-mat SIFT + homography, every 0.5 s in the
                                         background; smoothed; remembers the last sure position
   5. layout     app/layout.py           tray mm <-> pixels, zone of each tool, box-centre position
   6. HandLock   app/focus.py            which tool is in the hand; freezes its name and slot
   7. guidance   app/guidance.py         match tools to slots -> statuses, missing / extra
   8. Guide      app/focus.py            the one instruction to show and say now
        |
        v
TrayState (app/state.py): the one object every consumer reads
   +-- app/ui/overlay_painter.py        laptop window and glasses window (same painter)
   +-- app/agent/orchestrator.py        Copilot: state machine + LLM routing, sign-off gate
   +-- app/voice/tts.py, stt.py         spoken instructions, push-to-talk
   +-- app/logging/*, app/recorder.py   session JSONL, study CSV, consented dataset recording
   +-- app/server.py                    ws://:8765/state for an external AR client
   +-- app/bridge.py                    guide pictures + instruction back to the Beam Pro
app/ui/controller.py owns all of it: threads, settings, windows, logging.
```

**Key ideas**

- **Tray millimetres everywhere.** Slots, zones and tolerances are in tray mm (x to the right, y down, angle 90° = tips toward the top). `app/layout.py` converts using the homography from the tray finder. The same tray definition drives the detector check, the HUD, the paper kit, the mat and the study kit.
- **One instrument at a time.** This is the user's mental model and the most-tuned part of the code:
  - *Picked up* = fingers on the tool for at least 0.12 s, and the tool moved at least 12 mm (or disappeared under the fingers).
  - While it's held, the tool's name is frozen from when it was lying flat (paper and prints lifted off the mat get misnamed), and its slot is fixed at pick-up.
  - It is released only when it lies in its slot, still (moving less than 6 mm), with no hand on it, for 0.8 s.
  - The thresholds are class constants at the top of `HandLock` in `app/focus.py`. The full reasoning, through six rounds of fixes, is in `docs/PROJECT_HISTORY.md` §11.
- **A tray is data.** A tray is `config/trays/<id>.yaml` (zones and slots); an instrument is `config/instruments/<id>.yaml` (knowledge, look-alikes, length). The LLM only sees these plus the live state and the documents.
- **Agent safety.** The procedure is a fixed state machine: idle → assembling → awaiting sign-off → released. The LLM only picks among allowed actions. Anything consequential (substitution, notification, release) waits for "confirm". Release is blocked by `app/agent/safety_gate.py` while anything is unresolved.
- **Second procedure.** `config/procedures/loto_pump.yaml` (pump lockout/tagout) runs on the same agent core, to show the platform idea.
- **Models are switched only by a rule.** A new detector replaces the current one only if `training/select_model.py` says it is not worse on any guard set and better overall. The rule was written down before results were seen (§7.3).

**Speed** (`data/paper/system_metrics.json`): about 90 ms per frame for the whole pipeline at 1080p on an M1 Pro.
The tray overlay holds to about 1.4 px median.

---

## 6. File-by-file guide

★ = read it before changing anything nearby. Line counts are approximate.

### 6.1 Entry point and configuration

| File | What it is | When you touch it |
|---|---|---|
| ★ `main.py` | Starts the app. Flags: `--mode laptop\|glasses`, `--camera N`, `--flip`, `--no-camera`, `--source <frames dir \| video \| bridge>`, `--detector`, `--weights`, `--serve`, `--tray`, `--scene` | Rarely |
| ★ `config/settings.yaml` | Everything you can change without code: camera index, flip and resolution; detector weights and confidence; optional checks (fine / hinge / defects, all **off** for paper and prints); guidance tolerances (30 mm / 20°); hands; LLM; voice; bridge; privacy | Often. Comments explain each line. |
| ★ `config/trays/*.yaml` | 4 trays: `basic_general_surgery` (the study tray: 12 slots, 7 zones), `oral_surgery`, `minor_general_set`, `organ_procurement_set` (127 items, too big for one camera view) | New tray layouts |
| `config/instruments/*.yaml` | 47 instruments: name, aliases, family, shape, `length_mm`, uses, handling, look-alikes, `tip_rule`. **The sorted list of these file names is the detector's class list** (§10.1) | Knowledge edits are safe. Adding or removing a file changes the classes. |
| `config/lookalike_groups.yaml` | Families: the fine classifier may only rename within a family | With steel models |
| `config/docs/*.md` | Sample policy, IFU and LOTO documents (fictional, marked as samples) that the Copilot cites | Replace with the hospital's real documents |
| `config/mock/*.yaml` | Mock case schedule (case 4471), inventory, UDI registry, work orders | Demos |
| `config/procedures/loto_pump.yaml` | The 8-step lockout/tagout procedure | Second use case |

### 6.2 Runtime (`app/`)

| File | Lines | What it does |
|---|---|---|
| ★ `pipeline.py` | 290 | Frame → TrayState: detector and hands in parallel, tracking, tray finder, layout, HandLock, guidance, Guide. Picks the position rule (min-area-rect centre for real tools). Marks touching tools so they get a looser angle tolerance. Holds the "wait" state when no tray is found. |
| ★ `focus.py` | 400 | `HandLock` (which tool is in the hand: frozen name and slot, followed by position and hand) and `Guide` (what to show and say; slots stay done through flicker; corrections before new steps). Pure logic, well tested (`tests/test_focus.py`). |
| ★ `guidance.py` | 260 | Matches tools to slots (position + angle + zone), gives each tool a status (correct, misaligned, wrong zone, extra, off tray, spare) and each slot one (filled, empty, covered, wrong tool), and builds guided and fix-up steps. |
| ★ `tray_finder.py` | 360 | Finds the printed mat with SIFT + RANSAC at 1920 px working width, using blurred templates for soft images. Moves only when 3 fits agree; takes the median of the last 5 when still; remembers the last sure position (`data/tray_position.json`). Has a `moving_camera` mode for the head-worn camera. The outline fallback is off (it locked onto the white paper sheet). |
| ★ `layout.py` | 200 | Tray mm ↔ pixels, the zone of a tool (by mask area), calibration, `where_on_tray()` phrases. |
| `state.py` | 140 | Data classes: `Detection`, `ToolState`, `SlotState`, `TrayState`, `Step`, and the status constants. |
| `detectors/yolo.py` | 90 | Ultralytics YOLO-seg + ByteTrack. Speed settings (`retina_masks=False`, per-box mask resize). Applies `out_of_tray_names`. |
| `detectors/mock.py` | 170 | Draggable fake instruments, rendered as masks exactly like a model would report them. |
| `tracking.py` | 60 | Per-track class vote (8 frames), angle smoothing, keeps a missed tool for 4 frames. |
| `hands.py` | 85 | MediaPipe Hand Landmarker (`weights/hand_landmarker.task`). |
| `pose.py`, `shapes.py`, `size_check.py` | – | Angle and tip end from the mask; silhouettes for ghosts and mock tools; length in mm against the catalogue length (look-alike note, **off** for paper). |
| `tray_id.py` | 45 | Which tray is this, from its contents. |
| `identify/fine.py`, `identify/hinge.py`, `identify/gallery.py` | – | Steel-only second stages: look-alike classifier, open/closed check, DINOv2 photo matching. **Off** for paper and prints. |
| `defects/anomaly.py` | 170 | PatchCore-style damage check (DINOv2 patches, trained on good instruments). **Off** for paper and prints. |
| `udi.py` | 90 | DataMatrix/QR reading (zxing-cpp) matched to the tool it sits on. |
| `capture.py` | 150 | Camera thread (warm-up, auto-reconnect, flip) and file and folder replay sources. |
| `bridge.py` | 180 | `BridgeSource`: the Beam Pro sends JPEG frames on `ws://:8766/feed`; it gets the instruction back and guide pictures on `/view`. |
| `recorder.py`, `privacy.py` | – | Consented dataset recording (red REC indicator, faces blurred); face blur for evidence photos; **retention**: logs, records and audit files older than 30 days are deleted at start-up (§10). |
| `server.py` | 55 | Read-only TrayState stream on `ws://:8765/state` for a future native AR client. |
| ★ `ui/controller.py` | 540 | Glue: owns the camera, pipeline thread, logger, LLM, voice and windows. Logs camera frame size and tray status. |
| `ui/overlay_painter.py` | 380 | Draws the HUD from a TrayState. One focus at a time: held tool > clicked tool > next step or first correction. Filled slots fade away. Draws nothing it decides itself. |
| `ui/laptop_window.py`, `ui/glasses_window.py`, `ui/video_view.py` | – | Tabs: Copilot, Setup, Status, TrayState JSON, Study. Keys: F2 talk (laptop), Space talk (glasses), T re-find tray, K station check, X / C mock damage / closed, V camera on/off, G/F/N modes. |
| `agent/orchestrator.py` | 600 | The Copilot: stages, intent routing, confirm/cancel, alerts, sign-off, records. Companions: `safety_gate.py`, `documentation.py` (assembly record), `knowledge.py` (draft work instruction), `rag.py` (BM25 search with citations), `procedure.py` (step procedures), `audit_log.py`, `tools/inventory.py` and `tools/notify.py` (mocks). |
| `llm/*.py` | – | Provider clients behind one interface (`base.py` builds the grounded prompt). No SDKs, standard-library HTTP. |
| `voice/stt.py`, `voice/tts.py` | – | Push-to-talk with faster-whisper (local); macOS `say`. |
| `logging/session_log.py`, `study_mode.py`, `study_report.py` | – | Debounced JSONL events; study trials → `data/sessions/study_summary.csv`; the analysis (medians, paired differences, exact Wilcoxon). |

### 6.3 Data and training (`training/`)

The normal loop is **capture → autolabel → review → build_dataset → (prepare_round) → train_yolo → soup →
select_model**.

| File | What it does |
|---|---|
| `common.py` | Paths and formats. A session is `data/captures/<session>/` (`meta.json` + `frames/`). Labels are `data/labels/<session>/<frame>.json` with `status` auto / reviewed / rejected / test. `class_names()` = the sorted instrument ids. |
| ★ `capture.py` | Records a session: `--kind empty\|single\|mixed\|test`, `--cls`, `--tray`, `--lighting`, `--camera`, `--flip`, `--seconds`, `--notes`. Saves only changed frames (at most 2/s). |
| ★ `autolabel.py` | Proposes outlines. **single** sessions: difference from the empty mat (`--lightness 0.8` for grey prints), with the clip's class. **mixed/test**: YOLOE zero-shot finder + MobileSAM (class "unknown"), or `--model <weights>` for names. |
| ★ `review.py` | Qt tool to accept or fix labels. Space = accept; 1–9 = class; Delete; B + drag = add; U = next unreviewed. |
| ★ `build_dataset.py` | Reviewed frames of **every** session → a YOLO-seg dataset. `test` sessions → test split; whole 10-frame blocks go to val. Adds cut-and-paste synthetic scenes on empty-mat frames. |
| ★ `prepare_round.py` *(new)* | The round recipe: exclude `paper_v3` val frames, use mixed frames 8×, add round-4 hand-held scenes, make 30% of pictures "hard". |
| ★ `make_test_set.py` *(new)* | Test split or test-session frames → a standalone test set (e.g. `prints_test`). |
| ★ `train_yolo.py` | Ultralytics training (180° rotations, flips, mosaic; no rescaling, because size is a clue). Copies to `weights/<name>.pt`; also to `weights/best.pt` unless `--no-app`. |
| ★ `soup.py` | Weight-average two models of the same line: `a·B + (1−a)·A`. |
| ★ `select_model.py` | Scores candidates on 8 (+1) test sets and applies the selection rule. `--switch` rewrites `detector.weights`; `--report --json` writes the paper's numbers. |
| `eval.py`, `eval_cascade.py`, `gallery_eval.py` | Per-class precision and recall + confusion matrix; detector vs detector + classifier; photo-matching accuracy. |
| `make_mat.py`, `make_tray.py`, `make_codes.py` | Printable mat; a tray from a count-sheet text file; DataMatrix labels. |
| `import_hospi.py`, `import_dental.py`, `import_roboflow.py`, `merge_datasets.py`, `build_crops.py`, `train_classifier.py`, `fit_anomaly.py`, `ingest_docs.py`, `preview_labels.py` | Public pre-training data, steel second stages, IFU PDFs → citable passages, label preview sheets. |
| `recipes/` *(new)* | The exact one-off scripts of rounds 1–4 that produced the current model. Read `recipes/README.md`. |
| `RECORDING_GUIDE.md`, `PUBLIC_DATA.md` | How to record; which public data was used or rejected, with licences. |

### 6.4 Tools, analysis, tests, docs, Android

| Path | What |
|---|---|
| `tools/record_prints.sh` | The guided ~30-minute recording session for the 3D prints (§8.2). |
| `tools/make_functional_models.py` | Working printable instruments (hinges, ratchets, shear) with simulated checks. → `data/print_models_functional/` |
| `tools/make_print_models.py`, `tools/make_stl.py` | Flat printable versions traced from the paper kit; tray silhouettes. |
| `tools/make_paper_kit.py`, `tools/record_paper_kit.sh` | The paper cut-out kit. The source photos (Wikimedia) were not kept; the PDFs in `data/paper_kit/` are the masters. |
| `tools/record_demo.py` | Records the 5-minute demo as two backup videos (`data/demo/`). |
| `tools/pack_handover.sh`, `tools/fix_dataset_paths.py` *(new)* | Hand over data and models; repair dataset paths on a new machine. |
| `analysis/system_metrics.py`, `analysis/naming_check.py`, `analysis/README.md` | Reproduce the paper's numbers (speed, tray stability, guide replays, per-instrument naming). |
| `tests/` | 59 tests: guidance, layout, focus/hand lock, agent, LLM + logging, bridge, study report, tracking and codes. Run `pytest` before and after every change. |
| `docs/paper/` | `main.tex` (technical paper), `concept.tex` (concept + cost), `slide_kit.tex` (talk kit), `make_figures.py` (every figure from project data), `concept_docx.js` (Word version). |
| `docs/study/` | `SPD_Study_Kit.pdf` + `make_kit.py`; `tlx_entry.csv` (type the paper NASA-TLX sheets in here). |
| `android_bridge/` | "SPD Copilot Bridge" for the Beam Pro (Kotlin): `TrayUploader.kt`, `GuideReceiver.kt`, `GlassesScreen.kt` added to the open-source XR Cam (MIT). The XREAL native libraries are fetched by `get_xreal_libs.sh`, not stored. |

---

## 7. Data and models

### 7.1 Recordings (`data/captures/`, labels in `data/labels/`)

| Date | Sessions | Notes |
|---|---|---|
| 22 Nov | empty mat; one clip per instrument type (single); a mixed tray | paper kit, iPhone overhead (camera 1, flip both). Kelly and mosquito clips had swapped cut-outs; fixed in the labels. |
| 23 Nov | 2nd mixed tray clip (`20261123_005944`) | labelled from placements (`training/recipes/mixed_*_23nov.py`) |
| 24 Nov | empty; Crile, mosquito, Metzenbaum (dim light), Minnesota; mixed (`20261124_003637`) | The **last 40% of the mixed clip has status `test`**: that is `fresh_test`. Never train on it. |

Bad clips were moved to `data/captures_discarded/` (not handed over).

### 7.2 Test sets (`data/datasets/`)

| Set | What | Used as |
|---|---|---|
| `paper_v3` (val split, 129 frames) | held-back frames. Most outlines were drawn by earlier models, then checked | "clean" |
| `robust/v3_blur`, `v3_motion`, `v3_dark` | degraded copies of clean | robustness |
| `fresh_test` (20 frames, 231 instruments) | the unseen end of the 24 Nov clip | the honest test |
| `robust/ft_motion`, `ft_dark` | degraded copies of fresh | robustness |
| `held_test` (200 scenes) | tools in real hands and overlapping, built only from unseen material | hand-held |
| `prints_test` *(to make, §8)* | the held-out 3D-print clip | prints |

### 7.3 Model lineage and the rule

- **Steel pre-training:** `yolo26s-seg` → `public` → `public_v2` → `public_v3` (HOSPI-Tools, dental and Roboflow photos; 52 classes).
- **Paper kit (47 classes):** `public_v3` → `paper_v1` → `v2` → `v3` → `v4` → `v5h` → `v6h` → `v6m`, each fine-tuned from the one before.
- `soup_v4_v6m_07` = 0.3·v4 + 0.7·v6m (the app's model on 24 Nov).
- `paper_v7a` = `soup_v4_v6m_07` fine-tuned for 4 epochs on `paper_v7` (adds hand-held scenes).
- **`soup_v4_v7a_08` = 0.2·v4 + 0.8·v7a: the app's model now.**

| Model | Clean mask50 | Fresh mask50 | Fresh + motion | Held (in hand) mask50-95 | Overall |
|---|---|---|---|---|---|
| `paper_v4` | 0.866 | 0.984 | 0.486 | 0.609 | 0.592 |
| `soup_v4_v6m_07` | 0.881 | 0.995 | 0.995 | 0.667 | 0.684 |
| **`soup_v4_v7a_08`** (current) | **0.889** | **0.995** | **0.995** | **0.730** | **0.687** |

(`data/paper/detector_scores.json`. "Overall" = mean of clean, fresh and the five degraded sets, on mask mAP50-95.)

Weakest classes on clean: periosteal elevator 0.68, Minnesota 0.73, Crile 0.74, scalpel handle 0.75.

**The rule** (in `training/select_model.py`, written down before the round-4 results):

- **Guards:** a candidate may not be worse than the current model on clean (mask50 −0.005, box50-95 −0.01), fresh (−0.005), fresh_motion / fresh_dark (−0.01), or prints (−0.005, once that set exists).
- **Better:** overall +0.003; *or* level (−0.002) on overall and +0.02 on held; *or* level on overall and +0.02 on prints.
- **Winner:** the highest overall + 0.25·held (+ 0.25·prints).

### 7.4 What else is in `weights/` and `data/`

- `public_v3.pt`, `fine_cls_v3.pt`, `hinge_cls.pt`, `anomaly.npz`: the **steel** models, for when real instruments arrive.
- `hand_landmarker.task` (MediaPipe) and `face_detection_yunet_2023mar.onnx` (face blur): **required** by the app.
- `best.pt`: a leftover copy of `paper_v4` (the app reads `detector.weights`, not `best.pt`).
- `data/datasets/paper_v1…v6m`, `public*`, `hospi`, `dental`, `roboflow`: older round sets and public data. Only in the `--all` package; rebuildable with `build_dataset`, `import_*` and `training/recipes/`.

---

## 8. The next step: train on the 3D-printed instruments

**Goal.** The detector names the printed instruments as reliably as the paper ones, so the pilot study can use the
prints (they look and handle more like steel).

**Why it's needed.** The model has only seen flat paper cut-outs. The prints are grey PLA, 3D, cast shadows, and
the hinged ones open and close. Expect wrong names (or misses) until it is trained.

**What "done" looks like.**

1. `prints_test` exists, made from a clip in changed light that was never trained on.
2. `select_model` has switched the app to a new model that passes every guard.
3. `naming_check` on `prints_test` finds and names correctly at least 95% of the instruments.
4. A live run with the prints guides a full tray without wrong names.

### 8.0 Before recording

- **Assemble the prints** (`data/print_models_functional/README.md`): M3×8 screws with nyloc nuts.
  - Check that every hinged tool swings and that the ratchets click: Kelly 3 clicks, needle holder 3, mosquito 2, towel clamp 2, Crile 1.
  - The kit is 2 Kellys, 2 mosquitos, 2 towel clamps, and 1 each of needle holder, Mayo, Metzenbaum, Adson, Army-Navy, scalpel handle, plus the Crile and the Minnesota as distractors.
- **Bench:** the mat taped down, camera overhead and fixed, even light (§3.7). Don't move the camera during the session: the empty-mat clip is the labelling reference.
- **Find the camera index:**
  - Start `python main.py --camera 1` (or 2) and check you see the mat the right way round.
  - The iPhone was index 1 for all the recordings, and index 2 during the glasses test on 24 Nov.
- **Free disk space:** a few GB. The training set is built from every session.

### 8.1 Do not change the class list

Before or during this round, **do not add, remove or rename files in `config/instruments/`**. The model's 47
classes are those file names in sorted order (§10.1). The prints use existing ids (`kelly_hemostat`,
`towel_clip`, …).

### 8.2 Record (about 30 minutes)

```bash
source .venv/bin/activate
zsh tools/record_prints.sh 1          # the argument is the camera index
```

The script walks you through four steps:

1. **Empty mat** (10 s).
2. **Each of the 11 types** for 90 s. All your copies of that type go on the mat, not touching. Half of the hinged ones closed, half open. Move, rotate and flip them; slide one partly off the mat. For the **last ~30 s, hold one in your hand** over the mat.
3. **A mixed tray** (3 min), with mistakes, the two distractors, and tools picked up.
4. **The test clip** (2 min) in **changed light** (lamp on or off, curtain): assemble the whole tray once, as a participant would.

Every clip is tagged `3d-print` in its `meta.json` notes. Press Q to end a clip early; type `s` + Enter to skip a
type. Change `SECS=120 zsh tools/record_prints.sh 1` for longer clips.

### 8.3 Label (2–3 hours, most of it in the review tool)

```bash
python -m training.autolabel --lightness 0.8
```

- Single clips: outlines come from the difference with the empty mat, with the clip's class.
- Mixed and test clips: outlines come from the YOLOE finder, with class "unknown".
- `--lightness 0.8` suits grey PLA. If the outlines miss the prints, try 0.6–1.0; if they pick up shadows, raise `--thresh` (default 22).

Optional: get *names* proposed for the mixed and test clips from the current model (they will often be wrong;
review fixes them):

```bash
python -m training.autolabel --session <mixed or test session> --model weights/soup_v4_v7a_08.pt --overwrite
```

Then review:

```bash
python -m training.review
```

- **Single clips:** look through ~30 frames. If they're right, use **Accept ALL remaining**. Hand-held frames: the outline must cover the tool, not the fingers.
- **Mixed clip:** check every frame. Give every outline a class (keys 1–9). Split touching tools (Delete, then B + drag for each).
- **Test clip: check every frame by hand.** This is the number the paper will quote. Don't skip any.

### 8.4 Build the dataset and the test set

```bash
python -m training.build_dataset --name prints_v1 --synthetic 3000
python -m training.preview_labels prints_v1          # data/previews/prints_v1_labels_grid.jpg - look at it
python -m training.make_test_set --data prints_v1 --out prints_test
python -m training.prepare_round --data prints_v1 --out prints_v1h --include paper_v7:synthheld_
```

- `build_dataset` uses **all** sessions: paper and prints. That's deliberate. The selection rule guards the paper scores, so the model must not forget paper.
- Its table shows examples per class. Any print class under ~150 training examples needs more recording.
- `prepare_round` repeats what made the current model robust:
  - keeps `paper_v3` val out of training;
  - uses mixed frames 8×;
  - adds the 1,600 round-4 hand-held scenes;
  - makes 30% of the pictures hard (blur, dark, low resolution).

### 8.5 Train (one night)

```bash
caffeinate -i python -m training.train_yolo --data prints_v1h --name prints_v1a \
    --model weights/soup_v4_v7a_08.pt --epochs 6 --imgsz 1024 --batch 4 --no-app \
    > data/train_prints_v1a.log 2>&1
```

- **Time:** about 40 min per epoch per 6,500 pictures on an M1 Pro, so expect 5–6 hours. `caffeinate` keeps the Mac awake.
- **Memory:** `--batch 4` fits 1024 px on a 16 GB Mac.
- **Output:** `--no-app` leaves the app's model alone; the result is `weights/prints_v1a.pt`.
- **Progress:** `tail -c 2000 data/train_prints_v1a.log | tr '\r' '\n' | tail -5`
- Rounds 1–4 used 4–8 epochs. Use 6 here because the material is new.

### 8.6 Blend and select

```bash
python -m training.soup weights/soup_v4_v7a_08.pt weights/prints_v1a.pt 0.5 weights/soup_cur_p1a_05.pt
python -m training.soup weights/soup_v4_v7a_08.pt weights/prints_v1a.pt 0.8 weights/soup_cur_p1a_08.pt
python -m training.soup weights/paper_v4.pt       weights/prints_v1a.pt 0.8 weights/soup_v4_p1a_08.pt
python -m training.select_model weights/prints_v1a.pt weights/soup_cur_p1a_05.pt \
    weights/soup_cur_p1a_08.pt weights/soup_v4_p1a_08.pt              # scores + verdicts, nothing changes
python -m training.select_model <same list> --switch                   # switch to the winner, if any
```

- Scoring takes about 3 minutes per model.
- The rule now includes `prints_test`, because it exists.
- **If nothing passes:** look at which guard failed and fix that first. Usually that means more recordings of the weak class, or a better-labelled test clip. **Don't change the rule after seeing the results.** If the rule itself must change (for example, the paper kit is retired), write the new rule down and commit it *before* scoring.

### 8.7 Check it for real

```bash
python -m analysis.naming_check --data data/datasets/prints_test      # → data/paper/naming_check_prints_test.json
python -m training.eval --weights weights/<winner>.pt --data prints_v1   # per-class report + confusion matrix
python main.py --source data/captures/<test session>/frames             # watch the replay
python main.py --camera 1                                                # live, with the prints
```

Then go through `config/settings.yaml` for the prints:

| Setting | Paper value | Try with prints |
|---|---|---|
| `guidance.position_tolerance_mm` | 30 (paper was laid loosely) | 20, then 15 (the value for real trays) |
| `detector.size_warnings` | false (paper lengths wobble ±10 mm) | true: the prints are within 2% of catalogue length |
| `detector.out_of_tray_names` | `explorer: scalpel_handle_3` (paper quirk) | remove it if the printed scalpel handle is named right |
| `fine_weights`, `hinge_weights`, `defects.type` | off | **keep off** (steel-trained) |

Afterwards:

- Run `pytest`.
- Regenerate the paper's numbers: `python -m training.select_model --report --per-class weights/soup_v4_v7a_08.pt weights/<winner>.pt --json data/paper/detector_scores.json`, then `python -m analysis.system_metrics`.
- Update `docs/paper/main.tex`, `docs/PROJECT_HISTORY.md` and this file.

### 8.8 If something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| Autolabel outlines include shadows | grey PLA vs a dark mat; side light | lower the light angle, raise `--thresh`, or fix in review |
| The empty-mat comparison is all wrong | the camera moved after the empty clip | record a new empty clip; the autolabel picks the empty session with the same camera + lighting |
| The model names closed and open prints differently | not enough of one state | record more of that state |
| Hand-held prints are lost | not enough hand-held frames | longer last part of each single clip; consider adapting `training/recipes/r4_make_v7.py` to make hand-held scenes from print cut-outs |
| Mat not found live | a soft picture (2 px of blur cuts the matched points from ~90 to ~10), the mat is crumpled or covered, or the camera moved | refocus; flatten and tape the mat; press **T**. More in `docs/PROJECT_HISTORY.md` §11 |
| Training is very slow or the system is sluggish | the app is running at the same time | don't run both; one GPU |

---

## 9. After that: the rest of the road map

In order of value:

1. **Pilot study** (paper vs AR glasses) with the prints. Everything is ready:
   - Design: within-subjects; condition A paper (blind: the camera only measures) vs C AR glasses; B (station check) optional; 12 tools + 2 distractors; order alternates A,C / C,A.
   - Kit: `docs/study/SPD_Study_Kit.pdf`.
   - Run: **Study** tab → participant ID + condition → Start / Stop trial → `data/sessions/study_summary.csv`.
   - Results: type the NASA-TLX sheets into `docs/study/tlx_entry.csv`, then `python -m app.logging.study_report` → `data/study_results/`.
   - **Needs first:** ethics approval / consent `[ ]`. Retention is 30 days (§10.5); copy the CSV out after each day.
   - Then fill the red `\pend` and `\tbd` gaps in `docs/paper/main.tex`: pilot results, N, ethics, funding, author name and affiliation. **Never invent numbers.**
2. **The XREAL Eye camera on the device** (`android_bridge/`, built, never run on the Beam Pro):
   - The Beam Pro must be connected to the Mac through its **data** port, with USB debugging on. The charge-only port showed no device.
   - Run `./get_xreal_libs.sh`, `./gradlew assembleDebug`, `adb install -r app/build/outputs/apk/debug/app-debug.apk`.
   - On the laptop: `python main.py --source bridge`. Laptop and Beam Pro on the same network (a phone hotspot works).
   - Then record head-worn sessions (Setup tab → consent → Record this session) and fine-tune as in §8. The overhead-camera model will need it.
   - The cube tutor's Beam Pro apps on the `xreal-glasses` / `phone-standalone` branches show the route working.
3. **A hand-checked test set** of about 30 frames. Most "clean" outlines were drawn by models; a hand-checked set makes every score more trustworthy.
4. **Weak classes:** periosteal elevator, Minnesota, Crile/mosquito. Record more of them.
5. **Real steel instruments:**
   - Record with the same scripts and fine-tune from `public_v3` / the paper line.
   - Turn `fine_weights`, `hinge_weights` and `defects` back on.
   - Measure the real lengths into `config/instruments/*.yaml`. 33 count-sheet "stub" instruments carry unverified catalogue sizes (`size_note: unverified`).
6. **Native AR client** reading `ws://:8765/state` (Unity / Android XR), instead of streaming pictures.
7. **Publish:**
   - The papers compile with `tectonic` and also on Overleaf.
   - Check the Beam Pro price.
   - Keep the AI-use statement in the Acknowledgment (an IEEE requirement).

---

## 10. Gotchas

1. **Class list = sorted `config/instruments/` file names (47).** Every dataset and model uses this order. Adding, removing or renaming an instrument file shifts the indices: old models then report wrong names, soups break, and datasets must be rebuilt. If you must add one, do it at the start of a training round and retrain from the current model (Ultralytics re-makes the head).
2. **`data.yaml` files hold absolute paths.** After any copy or move, run `python -m tools.fix_dataset_paths`. The older round sets also hold absolute symbolic links; `pack_handover.sh` copies them as real files.
3. **YAML `off` must be quoted:** `type: "off"`. Bare `off` is read as `False`.
4. **Never name a script `profile.py`** (or anything else that shadows the standard library). It breaks `import torch`.
5. **Retention:** every start-up deletes session logs, records and audit files older than `privacy.retention_days` (30). `study_summary.csv` lives in `data/sessions/`, so copy study data out, or set the value to 0 during the study.
6. **Tray position memory:** `data/tray_position.json` is the last sure mat position.
   - After moving the camera or the mat, press **T** or delete the file.
   - Offline replays must not overwrite it: `analysis/system_metrics.py` sets `remember_tray: None`; do the same in new scripts.
7. **Camera indexes move** when cameras or the glasses are plugged in. The app logs the frame size it gets (`camera_frame` in the session log).
8. **macOS camera permission** belongs to the program that starts Python. Without it, the app silently uses the synthetic bench.
9. **Glasses as a display:** extended, not mirrored, with the MacBook as main.
10. **GPU (MPS) non-determinism:** scores move by about ±0.002 between runs. The rule's margins allow for it.
11. **Training and the app share one GPU.** Don't run both. Overnight jobs: `caffeinate -i`.
12. **Steel-trained checks** (fine classifier, open/closed, damage) misname or flag paper and plastic. Keep them off until steel.
13. **Claims:** every current result is for the paper kit, under an overhead iPhone, in one lab. Don't present it as steel, head-worn or clinical performance. The savings are scenarios until the pilot study is done.
14. **Ultralytics files** (`yolo26*.pt`, `yoloe-*.pt`, `mobile_sam.pt`, `mobileclip2_b.ts`) download into the project folder. `.gitignore` keeps them, `data/`, `weights/` and `runs/` out of git.

---

## 11. Hardware, accounts and people

**Hardware**

| Item | Used for | Now with |
|---|---|---|
| MacBook Pro (Apple M1 Pro) | everything: app, training | `[ ]` |
| iPhone 14 Pro Max + overhead mount | the development camera (Continuity Camera) | `[ ]` |
| XREAL One Pro glasses | the HUD (external display); glasses view | `[ ]` |
| XREAL Eye camera add-on | the target camera (through the Beam Pro) | `[ ]` |
| XREAL Beam Pro | runs the Android bridge | `[ ]` |
| 3D-printed instrument kit + M3 hardware | §8 and the pilot | `[ ]` |
| Printed paper kit + mat (A4 sheets) | current model's material | `[ ]` |

**Accounts:** the GitHub repository (owner `[ ]`), an LLM provider key (your own), a Roboflow account (optional,
your own).

**People**

| Role | Name | Contact |
|---|---|---|
| Previous owner (built everything) | `[ ]` | `[ ]` |
| Supervisor / mentor | `[ ]` | `[ ]` |
| Pilot partner: Baptist Hospital SPD | `[ ]` | `[ ]` |

**Working with an AI assistant.** The project was built with Claude Code. `CLAUDE.md` is written as its brief,
so the assistant picks it up when started in the project folder. It is not needed to run or change anything.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| SPD | Sterile Processing Department: cleans, inspects and packs surgical instruments |
| Count sheet | the list of what a tray must contain; here, `config/trays/*.yaml` |
| IFU | Instructions For Use, from the manufacturer (e.g. "sterilize with the ratchet open") |
| Slot / zone | where one instrument goes / a labelled area of the tray (A–G) |
| Mat | the printed true-size tray layout the camera recognizes |
| Single / mixed / empty / test session | one instrument type / a real tray / nothing on the mat / held-out recording |
| HandLock / Guide | which tool is in the hand / the one instruction shown and spoken (`app/focus.py`) |
| mAP50, mAP50-95 | detection accuracy: mean average precision at mask overlap 0.5, and averaged over 0.5–0.95 (stricter) |
| Soup | a weight-averaged blend of two models from the same training line |
| Hard pictures | training pictures given camera problems (blur, dark, low resolution) on purpose |
| Distractor | an instrument that is on the bench but must **not** go on the tray (Crile, Minnesota) |
| Beam Pro / Eye | XREAL's Android companion device / the camera add-on for the One Pro glasses |
| TLX | NASA Task Load Index: a 6-question workload score |
