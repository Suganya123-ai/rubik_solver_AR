# Project History — Everything Done So Far

*Last updated: 27 Nov 2026*

This document covers both projects in the repository:

1. **SPD Copilot / Surgical Tray Organizer** (main focus since 10 Nov 2026), in full detail.
2. **Rubik's Cube / Pyraminx AR Tutor** (Oct 2026), the earlier work this one builds on, as a summary.

> Research / demo prototype — **not a clinical device**.

---

## Contents

1. [Surgical tray project at a glance](#1-surgical-tray-project-at-a-glance)
2. [Timeline, day by day](#2-timeline-day-by-day)
3. [What the app does today (features)](#3-what-the-app-does-today-features)
4. [How it works (architecture)](#4-how-it-works-architecture)
5. [Trays and instruments](#5-trays-and-instruments)
6. [Data: public sources used and rejected](#6-data-public-sources-used-and-rejected)
7. [The physical test kit (3D print / buy / paper)](#7-the-physical-test-kit)
8. [Your recordings and how they were labelled](#8-your-recordings-and-how-they-were-labelled)
9. [Every model trained, with results](#9-every-model-trained-with-results)
10. [The HUD redesign (one instruction at a time)](#10-the-hud-redesign-one-instruction-at-a-time)
11. [Problems hit and how they were fixed](#11-problems-hit-and-how-they-were-fixed)
12. [Current settings and how to run it](#12-current-settings-and-how-to-run-it)
13. [Known weaknesses and next steps](#13-known-weaknesses-and-next-steps)
14. [Files and folders map](#14-files-and-folders-map)
15. [Earlier project: Rubik's Cube / Pyraminx AR tutor](#15-earlier-project-rubiks-cube--pyraminx-ar-tutor)
16. [Ground rules followed throughout](#16-ground-rules-followed-throughout)

---

## 1. Surgical tray project at a glance

| | |
|---|---|
| **What** | A real-time assistant for sterile processing (SPD) technicians. A camera looks down at a surgical tray. The app finds the tray and lays the template over it, recognises each instrument (including one held in the hand), and says where it goes, e.g. "top-right corner, A1, tips up". It guides setup one step at a time, checks missing and extra tools, and answers spoken or typed questions. |
| **Who for** | SPD technicians at the assembly bench. The planned pilot partner is Baptist Hospital SPD. The goal is a research paper. |
| **End hardware** | XREAL One Pro glasses (plus the Eye camera) and the Beam Pro. Today it runs on the laptop, with a glasses-mode window and a WebSocket state stream for a future glasses client. |
| **Where the code lives** | Orphan branch **`surgical-tray`**, folder **`~/rubik_solver_AR_surgical`** (its own `.venv`, Python 3.13), kept apart so the working cube demos are untouched. |
| **Commit status** | **Nothing committed or pushed yet.** Your instruction was "save it, don't commit it". All work is saved on disk. |
| **Tests** | 33 automated tests, all passing (last run 23 Nov, 06:12). |
| **Current model** | `weights/paper_v4.pt`, trained on your printed paper kit. Mask mAP50 is 0.866 on held-back frames. |
| **Source brief** | `CLAUDE.md` in the project folder (the full project brief), plus your research PDF "FPV + Agentic AI — SPD Copilot for Baptist". |

---

## 2. Timeline, day by day

### Mon 10 Nov — project start
- You asked for a new demo on a separate branch so the cube work stays safe. I created the orphan branch `surgical-tray` and its own worktree.
- Read the brief (`CLAUDE.md`). We agreed a two-week plan, with "as accurate as possible" and real labelled training data over a handful of photos.
- **Phase 1 built:**
  - PySide6 app with laptop and glasses modes.
  - Draggable **mock instruments**, so the demo works with no tools.
  - Tray / zone / slot config in YAML.
  - The guidance engine: Check, Guided setup and Fix-up modes.
  - A mock LLM.
  - Session logging and a user-study mode (participant, condition A/B/C, CSV export).
- Gave you the list of instruments to buy or 3D print.
- Checked the open-source resources listed in the brief:
  - Downloaded HOSPI-Tools and the dental dataset.
  - Tested YOLOE zero-shot finding, MobileSAM outlines and DINOv2 photo matching.
- Started the **public pre-training** run: YOLO26s-seg, 30 passes, 7.8 h on the M1 Pro.

### Tue 11 Nov — public model, Copilot, tray following
- **public** model result: 85.5% found with the right name.
- I found **21% of the dental dataset's labels were broken at the source**. I fixed the importer, rescued 757 images and dropped 428, then fine-tuned to **public_v2**: **95.1%** named correctly, mask mAP50 0.930.
- Trained a **look-alike classifier** (`fine_cls.pt`, 99.5% on crops). In the cascade it raised accuracy from 98.1% to 98.7%.
- Connected the **Azure LLM**, using the same Azure account as the cube tutor, configured in `~/.cube_tutor_llm.env`.
- Built the Copilot agent layer:
  - a state machine: idle → assembling → awaiting sign-off → released;
  - voice: push-to-talk with faster-whisper, plus spoken replies;
  - case start ("start tray for case 4471");
  - mock inventory and substitutions;
  - policy and IFU answers **with citations**;
  - a safety gate at sign-off, assembly records and an audit log.
- Added the **damage check**: PatchCore-style on DINOv2. On synthetic damage it gives 3.6% false alarms, 68% of stains caught and 42% of bent tips caught.
- Added a **second procedure** (pump lockout/tagout) to show the agent core is reusable.
- Added **knowledge capture**: it drafts a work instruction from a finished job.
- Added **privacy** (face blur, 30-day retention).
- **Markerless tray finder**: SIFT matching of the printed mat, with an outline fallback.
  - Printed-mat test: 40/40 found, 0.6 px median error.
- **Held tools** get a slot arrow and a spoken hint.
- **Questions:** answers use the documents plus clearly labelled general knowledge.
- Added **UDI / DataMatrix** code reading.
- Added consented **session recording** for training data. There were 29 tests at this point.
- Loaded real manufacturer IFUs (Integra, Miltex/Padgett, instruMED) for cited answers.
- Added an **open/closed check** (`hinge_cls.pt`, 96.8%) from an MIT-licensed dataset.
- Added `make_tray.py`: it turns any published count sheet into a tray. Used it to add Minor General Set (24) and Organ Procurement Set (127).
- You said: **"save it dont commit it."**

### Wed 12 Nov — more public data
- You asked about scraping Yandex or Google. I **did not scrape search engines** (copyright and terms of service) and used only openly licensed data.
- You created a free Roboflow key, kept in the git-ignored `.env`. I imported 3 Roboflow Universe sets (1,487 photos, 23 classes) and rejected one made of renders.
- **public_v3** = HOSPI + dental + Roboflow, 52 classes:
  - 95.1% on the old test, so nothing lost;
  - **37/38** vs 4/38 on Roboflow photos of shared classes;
  - with the retrained classifier `fine_cls_v3.pt`: **98.8%**.
- Helped with a laggy Mac: the Prime Video app was stuck using 5 CPU cores.

### Thu 13 Nov — buy / 3D-print list for your mentor
- Made `SPD_Copilot_Instrument_Kit.pdf` (on your Desktop): which tools can be 3D printed, with **direct links to trusted model sites**, and which to buy. Revised to contain **no claude.ai links**, as you asked.
- Recommendation: **buy** real stainless instruments (cheap student/vet kits). Print only flat tools and defect samples.

### Mon 17 Nov — the paper kit
- You proposed printing **true-size photos** of every instrument and the tray mat on A4, cutting them out and taping the mat together.
- Built `tools/make_paper_kit.py`. It uses true-size photo cut-outs from Wikimedia Commons (openly licensed) and tiles each tray mat across several A4 sheets with alignment marks.
- Kits for **all 4 trays (46 instruments)** are in `~/Desktop/SPD_Paper_Kits/`:
  - Basic + Oral: 14 pages
  - Minor General: 17 pages
  - Organ Procurement: 65 pages
- 18 of the instruments use stand-in photos. Count-sheet "stub" instruments got typical catalogue sizes, marked *unverified*.
- **Audit:**
  - slots can now carry a required length or variant (e.g. 8"/7"/6", curved/straight);
  - fixed a knife-handle name swap (#3L vs #7);
  - added spares to the Basic kit (Crile, curved Mayo, Seldin) to test substitutions.
- `size_check` now names look-alikes of the same length (Kelly and Crile are both 140 mm).

### Tue 18 Nov — first live test with the B&W print
- You printed the kit in **black and white**. I checked it:
  - Mat finding works fine in grayscale: 150–230 SIFT matches, ≤ 2 px error.
  - **public_v3 named the paper tools wrongly** (Kelly → Allis, mosquito → Babcock, scissors → dressing). Only the towel clip and needle holder were right. Conclusion: the model needs training on recordings of the printouts.
- **Webcam failed:** macOS camera permission. Fixed by allowing the terminal in System Settings → Privacy → Camera.
- You wanted it to behave **like the cube solver**: find the tray, put the template on it automatically, recognise the tool in your hand and say where it goes. Added:
  - `where_on_tray()` → plain phrases like "top-right corner of the tray";
  - an "✋ In your hand: <tool> → <place>" instruction bar.
- **Case 4471:** the template locked onto the tray correctly. Tool naming was still wrong, which led to the recording plan.

### Sat 22 Nov — iPhone camera, recordings, first paper models
- **Camera:** iPhone 14 Pro Max via Continuity Camera = OpenCV **index 1**.
  - Added a `camera.flip` setting (`both`, because the phone is mounted upside down), a longer warm-up and auto-reconnect.
  - **Center Stage** must be off (it was zooming).
  - 0.5× ultra-wide isn't available through Continuity Camera.
- **Recording session** (`tools/record_paper_kit.sh`):
  - one empty-mat clip;
  - **one clip per instrument type** (16 types);
  - one **mixed** clip of the Basic tray with mistakes.
- We discussed by photo which cut-out is which (Kelly, mosquito, army-navy, periosteal elevator, …). You re-recorded the Metzenbaum clip.
- **Labelling** (details in §8): empty-mat difference + YOLOE proposals → outlines; bad clips moved aside.
- **paper_v1** trained (12 passes, 3.25 h): mAP50 0.635. It found every tool but often named ring-handled tools "Mayo scissors".
- **Found a real mistake in the data:** the Kelly and mosquito clips had **swapped cut-outs** (by printed length: Kelly 140 mm, mosquito ≈125 mm). Fixed the labels, with a backup kept.
- You agreed to the plan "retrain on the mixed recording". I labelled 44 mixed frames from tool placements and trained **paper_v2** (4 passes): mAP50 **0.84**, scalpel 0.26 → 0.82.
- You tested it live:
  - **naming is better**, but the scalpel, mosquito and especially Metzenbaum were unsure;
  - **the screen was cluttered** (every tool's description at once, big text boxes);
  - placed tools' cut-out shapes should disappear.

  → **HUD redesign** (§10). You recorded a **second mixed clip**.
- You asked for overnight training without needing to approve each step.

### Sun 23 Nov (overnight) — paper_v3 and paper_v4
- **00:5x:** labelled **68 frames** from the 2nd mixed clip.
- **01:36:** started the unattended chain:
  1. paper_v3 (4 passes) finishes at 02:38.
  2. paper_v3 re-labels the single-tool clips: **+107 outlines, 31 frames newly usable**.
  3. Built dataset paper_v4: 4,484 training images.
  4. Trained paper_v4: 8 passes, 3.5 h.
  5. Scored v2, v3 and v4 on the same held-back frames and **switched the app to the best (v4)**.
  6. Tests: 33 pass.
- **06:12:** done. Spot-checked the guide on real frames: tools named correctly, one instruction at a time.

### Sun 23 Nov (day) — held-tool fix, robustness test, conference talk
- **Held-tool fix:** a tool already in its slot is never "in your hand". Skin now counts only if it touches a thin band around the tool's own outline, so a hand reaching past it, or the wooden table at the mat's edge, no longer counts.
- **Robustness test:** paper_v4 was fine at one-third resolution but weak on blurred and dark pictures. Motion blur scored 0.45 and dark/noisy 0.55 mask mAP50. You said the glasses camera resolution is poor, so we decided to **train on hard cases**.
- Drafted the conference talk: title, flow, overview and the business-case slide (no Indian government sources, at your request).

### Mon 24 Nov (overnight) — hard-case models, weight averaging, study prep
- **00:21–00:39:** you recorded new clips. These were the empty mat, the Crile, the mosquito, the Metzenbaum (in dim light), the Minnesota, and a mixed clip.
  - The last 40% of the mixed clip became the **fresh test**: 20 frames and 231 tools, never trained on.
- **Hard-case training:**
  - **paper_v5h:** started from v4, half of the training pictures made hard (motion blur, out of focus, dark + noise + heavy JPEG, low resolution). 5 passes, 2.5 h.
  - **paper_v6h:** started from v5h, adds the new clips. 6 passes, 3.0 h.
  - **paper_v6m:** started from v6h, only 30% of pictures made hard. 4 passes, 2.0 h.
- **Result:** the hard-case models are far better on blurred and dark pictures (fresh test with motion blur: 0.49 → 0.995). On clean frames, though, their outlines matched the reference outlines slightly less closely.
- **Why the selection rule changed (04:45, before the last results were in):**
  - Most reference outlines on the clean held-back frames were drawn by earlier models, so "matches the reference outline" partly rewards copying the old models.
  - Measured tool lengths vs the printed sizes are equally good for every model.
  - New rule: a model may not **find/name** tools worse (mask mAP50) or **place** them worse (box mAP50-95) than v4 on clean frames. The overall score is (clean + fresh + mean of five hard sets) / 3.
- **Weight averaging ("soups"):** averaging v4 with a hard-case model keeps v4's clean accuracy *and* the new robustness. This beat every single model (§9).
- **06:53:** round 3 done. The app switched to the best blend (§9). Tests: 36 pass.
- **Study prep for 24–25 Nov** (§12):
  - Conditions A and B are now **blind**: no guide, speech or alerts, but the camera still measures the result.
  - Condition B has an on-request **station check** (K key).
  - New printable study kit and a results script.

### Mon 24 Nov (evening) — live tests, fixes, Beam Pro bridge, round 4
- **Glasses test with the iPhone overhead**, then a series of fixes from your screenshots:
  - one tool at a time (hand lock + guide);
  - tray tracking (no paper-outline fallback, remembered position);
  - about 3× faster;
  - towel clamps touching each other;
  - scalpel read as an explorer.

  Details in §3.
- **Beam Pro app started ("SPD Copilot Bridge", `android_bridge/`).** It's built from the cube tutor's bridge.
  - The glasses' own camera → `ws://<laptop>:8766/feed` (the whole view, 1280 px).
  - The laptop draws the glasses view → `ws://<laptop>:8766/view` → shown on the glasses (guide only, or with the camera picture).
  - Each frame's reply carries the current instruction for the phone screen.
  - Laptop: `python main.py --source bridge`. With the head-mounted camera the tray tracker follows every frame.
  - Status: built and checked with a simulated phone. **Not yet run on the Beam Pro.**
- **Round 4 training (overnight):**
  - New synthetic scenes of tools held in a real hand: hands cut out of your recordings with the hand tracker, tools bigger/tilted/blurred, partly hidden by fingers.
  - Overlapping tools.
  - A held-out test of the same kind, built only from material training never sees.
  - Two candidates and blends, with a strict rule written before the results: switch only if better on the real test sets (or level there and clearly better on the hand-held test), never worse on clean or fresh frames.
  - **Result (03:23):** the app now uses **`soup_v4_v7a_08.pt`**, a blend of 0.2 × v4 + 0.8 × paper_v7a (paper_v7a was trained 4 passes from the previous model).

    | Measure | Previous model | New model |
    |---|---|---|
    | Hand-held / overlap test, mask mAP50 | 0.818 | **0.893** |
    | Hand-held / overlap test, mAP50-95 | 0.667 | **0.730** |
    | Real-frame overall score | 0.684 | 0.687 |
    | Clean mask mAP50 | 0.881 | 0.888 |
    | Fresh test (mAP50) | 0.995 | 0.995 |

    Resting tools on the hand-checked frames are still all named right. The un-blended models were better on the hand-held test (0.736–0.740) but worse on blurred real frames, so they were not allowed. Three other blends also passed; this one scored best.

### Tue 25 Nov — 3D-printable study kit
- **The models:** `tools/make_print_models.py` → `data/print_models/` (copy on the Desktop: `SPD_3D_Print_Models/` + `.zip`).
  - 11 STL models: the 9 tray instrument types plus the Crile and Minnesota distractors; 14 pieces to print, about 76 g of PLA.
  - Outlines are traced from the paper kit's true-size instrument photos, so each print matches its cut-out and its slot. The finger rings and jaw gaps are open.
  - Each is 3 mm thick and flat, with no supports and no hinge.
- **Checks:** every file was checked twice, when written and after reading it back from disk. All 11 passed.
  - Watertight and solid, one piece, no zero-area triangles.
  - No neck under 1 mm.
  - Length within 2 % of the catalogue size.
  - The Army-Navy needs a 220 mm bed.
- **Online models:** no complete openly licensed set exists that could be checked for these instruments, only single unverified models, so the kit was built from our own outlines.
- **Working versions** (`tools/make_functional_models.py` → `data/print_models_functional/`, now the main Desktop set; the flat ones are kept in `simple_flat_versions/`):
  - **Hinged instruments:** two halves with a lap joint and an M3 screw.
    - Scissors: blades one above the other, so they shear.
    - Hemostats, needle holder, towel clamp: full-thickness serrated jaws that clamp, plus a real-style ratchet (overlapping blocks with sawtooth ridges; 3 clicks, Crile 2; released by twisting the rings).
  - **Adson:** spring tweezers printed on their side.
  - **Army-Navy:** a 3D side profile.
  - **Totals:** 24 parts, about 126 g PLA, 10 M3 × 8 screws + nyloc nuts.
  - **Checks (simulated):** every hinge swings closed → fully open with no contact; the ratchets mesh, lock, click and release; every STL is clean as a slicer reads it; nothing prints in mid-air.

### Wed 26 Nov — paper draft, reproducible numbers, ready for the printed tools
- **The 3D-printed instruments are being printed.** The print README's filament total was corrected to about 132 g if printed solid (less with infill).
- **Pilot study: not run yet.** No trials or NASA-TLX sheets are recorded, so the paper's results section is left as marked gaps.
- **Paper draft** in Claude Docs, "SPD Copilot – Research Paper Draft": abstract, introduction, related work (sources checked online), system, recognition, hand-aware guidance (state diagram), agent layer, study kit, technical evaluation (robustness chart), study design, discussion, conclusion, 20 references.
- **Every number re-measured with the deployed model** (`soup_v4_v7a_08.pt`), by scripts now in the project:

  | Measure | Result |
  |---|---|
  | Fresh clip (231 instruments never trained on) | 227 found (98.3%), all 227 named right, 0 false alarms |
  | Mask mAP50: clean / fresh / fresh motion-blurred / hand-held | 0.888 / 0.995 / 0.995 / 0.893 |
  | Whole pipeline / detector / hand tracker / mat re-match | 97 / 85 / 33 / 296 ms per frame |
  | Tray overlay, camera still (1080p) | median 1.4 px (~1 mm), 95th percentile 3.3 px, 5 of 124 frames > 10 px |
  | Same at 960 × 540 | median 1.4 px, max 5.5 px |
  | Guided replay of the 24 Nov clip (with and without hands) | step never went backwards; 10 of 12 slots done |

- **New files:**
  - `analysis/system_metrics.py`, `analysis/naming_check.py`, `analysis/README.md` (which command gives which paper number);
  - `training/soup.py` and `training/select_model.py`: the weight averaging and the model-selection rule, moved out of the temporary folder. `select_model.py` also uses a printed-instrument test set (`data/datasets/prints_test`) once it exists;
  - `data/datasets/robust/`: the blurred / dark test copies, moved out of the temporary folder;
  - `tools/record_prints.sh`: recording session for the printed instruments (empty mat, 11 types open and closed, mixed tray, a held-out test clip in different light);
  - `training/autolabel.py --lightness`: grey plastic on the white parts of the mat differs mostly in brightness; try ~0.8 for the prints.
- Tests: 59 pass.

### Thu 27 Nov — handover
- **The original developer stopped here.** `docs/HANDOVER.md` is the starting point for whoever continues: setup, reading order, file-by-file guide, data and models, and the full runbook for training on the 3D prints (§8).
- **Moved out of the temporary folder:**
  - `training/recipes/`: the exact scripts of training rounds 1–4, with a README;
  - `docs/study/make_kit.py`: the study-kit generator.
- **New helpers:**
  - `training/prepare_round.py`: the round recipe (exclude clean val, mixed 8×, hand-held scenes, 30% hard);
  - `training/make_test_set.py`: makes `prints_test`;
  - `tools/pack_handover.sh` + `tools/fix_dataset_paths.py`: move the data and models (about 5 GB) to a new machine;
  - `analysis/naming_check.py --data`: works on any test set.
- **Environment:**
  - `requirements.txt` now lists every package the code imports;
  - `requirements-lock.txt` pins the exact working versions;
  - `.gitignore` also keeps out `runs/` (695 MB of training output).
- **Checked on a clean copy:** code only, a fresh virtual environment and the handover package. 59 tests pass; the naming check gives 227/231, all named right; the app runs on the synthetic bench and on the 24 Nov recording.
- Not committed yet.

---

## 3. What the app does today (features)

### Vision
- **Tray finding, no markers:** the printed mat is matched with SIFT + RANSAC homography every other frame. The template (zones, slots, ghost outlines) follows the tray as it moves. If the mat isn't found, it falls back to the largest tray-shaped outline. A sudden jump is only accepted when seen twice. **24 Nov fix (overlay shifting):** matching now runs at full HD (smaller camera pictures are enlarged first: matched points 34 → 90 at 1080p, 25 → 63 for a 960×540 camera), the outline fallback is no longer used once the printed mat has been found (on the paper kit it locks onto the white sheet, ~125 px off), weak fits are dropped and a move is followed only when 3 fits agree; standing still, the median of the last 5. On the 24 Nov clip the overlay now stays within 1.4 px (median) of its true place. The session log records the camera's real resolution (`camera_frame`). **Later on 24 Nov (overlay on the paper sheet again):** a slightly soft camera picture defeats the mat match (2 px blur: matched points 89 → 10), and before the mat had ever been matched the app fell back to the paper outline. Now: the outline fallback is off for the paper kit (`layout.outline_fallback`); blurred copies of the mat are matched too; the last sure position of the mat is remembered (`layout.remember_tray` → `data/tray_position.json`, camera and mat taped down) and used at the next start until sharp fits agree on a new one; with no position at all the guide waits ("Looking for the tray mat…") instead of judging against a made-up tray. The laptop view shows the tray status top-right (and the session log every 5 s); **T** searches afresh after moving the camera.
- **Instrument detection:** YOLO26s-seg outlines (masks) and ByteTrack IDs.
  - Each tool's name is a vote over the last 8 frames (no flicker).
  - A briefly missed tool is kept for 4 frames.
  - Runs on the Mac GPU (`mps`) on a background thread, always on the newest frame.
- **Orientation and tip direction** from the mask, with a rule per instrument.
- **Size check:** real length in mm on the tracked tray. It warns when a "Kelly" measures like a mosquito.
- **Guided setup: one step at a time (24 Nov).** The current step stays until its tool has been **put down in its slot and left there**: in place, still (< 6 mm) and no hand on it for 0.8 s. Holding it over the slot ("right over G1 ✓ put it down"), readings flickering past the tolerance, picking up another tool ("✋ Mayo in your hand – first the Kelly (B1)") or losing it from view never move the guide on. A wrong put-down gets its correction spoken once ("Not quite. Slide up about 40 millimetres"). Placed slots stay done through flicker; one only comes back after its tool has been gone 3 s, and then after the current step. On the 24 Nov clip replayed in guided mode the step never went backwards (`app/focus.py` GuidedLock).
- **Position = middle of the tool (24 Nov):** real tools are located by the centre of their outline's box, not their centre of mass, which the ring handles pull 20–30 mm off. Median error of placed paper tools 24 → 11 mm; readings over the 30 mm tolerance 22% → 6%.
- **Hand lock (24 Nov, your idea):** MediaPipe hand tracking (as in the cube tutor, `weights/hand_landmarker.task`, ~30 ms a frame). Fingers on a tool + the tool moves = picked up. From then on the app follows *that* tool by where it and your hand are, not by the tracker's id (which changed every few seconds in your live runs) or the detector's name for it (lifted paper gets renamed): its name is frozen to what it was called while lying flat, and its target slot is fixed at pickup. It stays the focus until it is put down in its slot and your hand is off it; hidden in the fingers, the arrow starts at your hand. Whatever you pick up becomes the focus; nothing in the hand → the next guided step. The app now starts in guided mode (`guidance.start_mode`). Laptop view shows cyan dots on tracked fingertips (`app/focus.py` HandLock + Guide, `app/hands.py`). **Fix (needle holder / mosquito swapped):** the frozen name is used only while the tool is in the hand; once it has lain still with no hand on it for 0.6 s, the detector's own reading wins again (on the 20 hand-checked fresh-test frames the detector names every resting tool right, 229/229). The name at pickup is that tool's own, not a neighbour's in the pile, and a carried tool is never re-found among tools lying still in the pile. A size-based renaming was tried and dropped (it made 6 of those 229 wrong). Size warnings now show only when steady (8 of the last 10 frames) and only between look-alikes ≥ 10 % apart in size: false warnings 16 → 2 of 229.
- **Speed and tweaks (24 Nov evening):** about 3× faster: whole pipeline 276 → ~90 ms a frame (~10 fps). Masks are taken at the model's resolution, thresholded on the GPU and enlarged only inside each tool's box; orientation and outlines are computed on the box, not the whole 1920×1080 frame (inference itself is only 9 ms on the GPU); the hand tracker runs alongside the detector; the printed mat is re-matched twice a second once found instead of nonstop. Same accuracy (229/229 resting tools named right; length error 2.8 mm median). Tools touching a neighbour (the two towel clamps in Draping) get a 35° rotation tolerance instead of 20° (their outline is cut where they overlap). Size warnings are off for the paper kit (`detector.size_warnings`). A scalpel on the wooden floor read as a "dental explorer" (not on this bench) is taken as the scalpel handle while the Basic tray is loaded (`detector.out_of_tray_names`).
- **Held tools:** a tool being carried gets its slot highlighted, an arrow and a spoken "→ top-right corner, A1, tips up". If it isn't in this tray, you hear "isn't needed in this tray". If its slot is already filled: "slot C1 already has one".
- **Look-alike classifier** (steel models; off for paper): may only rename within a family (Kelly ↔ mosquito, never scissors ↔ retractor).
- **Open/closed check** (steel; off for paper): "open the ratchet" blocks release.
- **Damage check** (steel; off for paper): magenta "⚠ INSPECT" blocks release until "it's fine" or "it's damaged".
- **UDI / DataMatrix** codes read about once a second and matched to the tool they sit on.

### Guidance
- **Modes:**
  - **Check:** green/red, missing/extra.
  - **Guided setup:** one slot at a time, in order.
  - **Fix-up:** corrections in order (wrong zone → misaligned → extras → missing).
- **Hints:** "slide right ~25 mm · rotate ~30° clockwise", "turn it around (tips up)".
- **Tolerances:** 30 mm and 20° for the loosely laid paper kit (15 mm for real trays).

### Copilot (agent)
- Voice (push-to-talk: F2 on the laptop, Space in the glasses window) or typing.
- Commands: "start tray for case 4471", "I can't find the Kelly", "can I substitute?", "sign off", "confirm" / "cancel".
- Answers are grounded in the live tray state, the instrument knowledge files and the policy/IFU documents, **with citations**. General knowledge is allowed but always labelled.
- LLM providers: Azure OpenAI (used) → OpenAI → Claude → Gemini → local Ollama → built-in offline answers. If the network drops, it falls back automatically.
- The safety gate checks every slot, extras, tray identity, confidence, damage and open/closed before release.
- **Assembly record** (`data/records/`), **audit log** (`data/audit/`), evidence photo with faces blurred.
- **Second procedure:** 8-step pump lockout/tagout (shows the agent core is reusable).
- **Knowledge capture:** drafts a work instruction from what was actually done.

### Output and logging
- Laptop window (developer UI) and **glasses window** (black = transparent on see-through lenses).
- `python main.py --serve` → `ws://<laptop>:8765/state` stream for a future Unity / Android glasses client.
- JSONL session logs, user-study mode with CSV, consented dataset recording ("● REC dataset").

---

## 4. How it works (architecture)

```
camera (iPhone, index 1, flip both)
   │
   ▼
TrayFinder / MatMatcher ── SIFT homography: pixels ↔ tray mm (480×320 mm mat)
   │
   ▼
YOLO26s-seg detector (weights/paper_v4.pt) ─ ByteTrack ─ class vote (8 frames)
   │                                         pose: angle + tip end
   ▼
GuidanceEngine (app/guidance.py) ─ match tools to slots, status, hints, steps
   │
   ▼
TrayState (JSON) ──► overlay painter (laptop + glasses HUD)
                 ──► Copilot orchestrator (LLM, voice, safety gate, records)
                 ──► WebSocket :8765 (future AR client)
```

- Tray corners are ordered TL, TR, BR, BL and map to mm `[[0,0],[480,0],[480,320],[0,320]]`.
- Coordinates: mm, x right, y down; angle 90 = tips toward the top of the tray.
- **Config-driven:** adding a tray or instrument is just a YAML file in `config/trays/` or `config/instruments/`.
- The detector, LLM and defect checker each sit behind a small interface, so they can be swapped.

---

## 5. Trays and instruments

| Tray | Slots | Source |
|---|---|---|
| **Basic General Surgery** (the one you test with, Case 4471) | 12 | Project brief |
| Oral Surgery | 7 | Project brief |
| Minor General Set | 24 | Surgical Holdings published list |
| Organ Procurement Set | 127 | Real published count sheet (stress test; too big for one camera view) |

- **47 instrument files** in `config/instruments/`. They hold the name, family, uses, handling notes, size and tip rule.
- Instruments added from count sheets are **stubs**: no invented facts, sizes marked unverified.
- **Basic tray zones:** A Sharps, B Clamping, C Cutting, D Grasping, E Suturing, F Draping, G Retraction.

**Printed sizes on your paper kit (mm):**

| Instrument | Size |
|---|---|
| Kelly hemostat | 140 × 76 |
| Mosquito hemostat | ~125 × 48 |
| Crile hemostat | 140 × 47 |
| Needle holder | ~148 × 81 |
| Mayo scissors | ~147 × 45 |
| Metzenbaum scissors | ~143 × 70 |
| Scalpel handle #3 | 124 × 14 |
| Adson forceps | 121 × 16 |
| Towel clip | 102–117 |
| Army-navy retractor | 209–219 |

---

## 6. Data: public sources used and rejected

**Used** (all openly licensed; attribution listed in `training/PUBLIC_DATA.md`):

| Source | Licence | What it gave |
|---|---|---|
| HOSPI-Tools (Univ. of Waikato, Zenodo 6796559) | CC BY 4.0 | 13,471 hospital photos of 18 steel instrument types |
| Annotated Dental Instrument Dataset (Mendeley mh6zpc7y9g) | CC BY 4.0 | 2,178 photos, 22 types. 21% broken labels at the source, which I fixed |
| Roboflow Universe: Suturing Kit Tools, surgical-subset | CC BY 4.0 | Kelly, mosquito, Mayo-Hegar, Adson, towel clamp, … |
| Roboflow Universe: Surgical Tools (st-lab) | MIT | Babcock, scissors, needle holders |
| Hugging Face hinged-state-classifier-crops | MIT | Open vs closed crops |
| Wikimedia Commons | CC (per file) | True-size instrument photos for the paper kit |
| Integra, Miltex/Padgett, instruMED IFUs | Public PDFs (kept locally, not redistributed) | Cited care and handling answers |
| YOLOE-26, MobileSAM, DINOv2 | AGPL / Apache-2.0 | Auto-labelling, outlines, photo matching |

**Checked and not used:**
- SURGICAL TOOLS (Mendeley): licence forbids derivatives.
- DocCheck: dataset not published.
- 3D-COSI: 5+ GB of 3D files; later work.
- PWISeg: no download available.
- Roboflow "ur5": renders, not photos.
- **Search-engine scraping:** deliberately not done.

---

## 7. The physical test kit

- **3D print vs buy** (13 Nov PDF, `~/Desktop/SPD_Copilot_Instrument_Kit.pdf`): only a few flat tools print well. Hinged steel instruments are cheaper and far more realistic bought as student or vet kits.
- **Paper kit** (17 Nov), which you printed in B&W and cut out:
  - `~/Desktop/SPD_Paper_Kits/`: Basic+Oral, Minor General, Organ Procurement;
  - the mat tiles onto several A4 sheets and is taped together;
  - mat images are also in `data/mats/`.
- **Camera rig:** iPhone 14 Pro Max taped overhead above a box, Continuity Camera, Center Stage off, image rotated 180°. The camera drifted up to ~190 px during recordings, which the mat-tracking handles.

---

## 8. Your recordings and how they were labelled

**Recorded 22–23 Nov** (`data/captures/`, 1920×1080):
- 1 empty-mat clip;
- 16 single-instrument clips: towel clip, needle holder, Kelly, mosquito, Metzenbaum, Adson, scalpel #3, army-navy, Minnesota, periosteal elevator, dental mirror, explorer, Crile, Seldin, Mayo ×2;
- **2 mixed clips** of the Basic tray: 22 Nov 18:55 and 23 Nov 00:59;
- 3 bad clips moved to `data/captures_discarded/`.

**How labels were made** (no hand-drawing needed):
1. **Single-tool clips:** each clip holds one tool type, so the name is certain. Outlines come from:
   - the **difference from the empty mat**, warped by the mat homography so camera drift doesn't matter;
   - brighter-than-mat paper only, skin removed, zone lines filtered;
   - YOLOE + MobileSAM proposals.
2. **Mixed clips (placement labelling):**
   - The model's detections are grouped across frames by position on the tray (mm), length and width.
   - Each group is **named by eye** from top-down crops and its printed size.
   - A frame is kept only if **every** confident detection is named **and** no unexplained paper is left on the mat.
   - Results: 1st clip 44 frames, 2nd clip 68 frames. The 2nd clip's lighting differed, so the background check got a local-median baseline.
3. **Overnight re-labelling:** paper_v3 added 107 missing outlines (mostly tools held in the hand) to single-tool frames, since the clip's class is certain.
4. **Synthetic scenes:** cut-and-paste of labelled tools onto empty-mat frames (3,000 for v4).

**Totals now:** 981 reviewed frames, 272 rejected.

**Data fix:** the Kelly and mosquito clips had their cut-outs swapped (caught by printed length). The labels were corrected; the backup is in the session scratchpad.

---

## 9. Every model trained, with results

| Model | Started from | Data | Training | Result |
|---|---|---|---|---|
| `public.pt` | YOLO26s-seg | HOSPI + dental (5,541 imgs, 36 classes) | 30 passes, 7.8 h | 85.5% named correctly |
| `public_v2.pt` | public | dental labels fixed | 10 passes, 2.0 h | **95.1%**, mask mAP50 0.930 |
| `fine_cls.pt` | YOLO26s-cls | 10,773 crops | 30 passes, 75 min | 98.1 → 98.7% in cascade |
| `hinge_cls.pt` | — | 1,512 open/closed crops | — | 96.8% |
| `public_v3.pt` | public_v2 | + Roboflow (6,293 imgs, 52 classes) | 10 passes | 95.1% old test; 37/38 Roboflow; **98.8%** with `fine_cls_v3.pt` |
| `anomaly.npz` | DINOv2 | good instruments only | — | 3.6% false alarms on synthetic damage |
| `paper_v1.pt` | public_v3 | your paper recordings (2,729 train) | 12 passes, 3.25 h | mAP50 0.635 |
| `paper_v2.pt` | paper_v1 | + 44 mixed frames ×8 | 4 passes | mAP50 0.84 |
| `paper_v3.pt` | paper_v2 | + 68 frames from 2nd mixed clip | 4 passes, ~1 h | mask mAP50 0.855 |
| `paper_v4.pt` | paper_v3 | + 107 re-labelled outlines, 3,000 synthetic, 4,484 train imgs | 8 passes, 3.5 h | mask mAP50 0.866, mAP50-95 0.668 |
| `paper_v5h.pt` | paper_v4 | v4 data, 50% of pictures made hard (blur, motion, dark + noise + JPEG, low-res) | 5 passes, 2.5 h | blur/dark ≈ 0.83; clean 0.849 |
| `paper_v6h.pt` | paper_v5h | + 24 Nov clips (Crile, mosquito, Metzenbaum, Minnesota, mixed), 50% hard | 6 passes, 3.0 h | clean 0.852 |
| `paper_v6m.pt` | paper_v6h | same, 30% hard (4,935 train imgs, 1,472 hard) | 4 passes, 2.0 h | clean 0.872 |
| **`soup_v4_v6m_07.pt`** ✅ | — | weight average: 0.3 × v4 + 0.7 × v6m (no training) | seconds | **best overall**, see below |

**Final comparison on the same 129 held-back frames:**

| | paper_v2 | paper_v3 | paper_v4 |
|---|---|---|---|
| Mask mAP50-95 | 0.603 | 0.651 | **0.668** |
| Mask mAP50 | 0.837 | 0.855 | **0.866** |
| Box mAP50 | 0.848 | 0.865 | **0.876** |

**Per tool, paper_v2 → paper_v4:**

| Tool | paper_v2 | paper_v4 |
|---|---|---|
| Metzenbaum scissors: share found | 18% | **56%** (when named, always right) |
| Mosquito hemostat: share found | 50% | **81%** (score 0.77 → 0.88) |
| Scalpel handle | 0.68 | **0.81** |
| Minnesota retractor | 0.56 | **0.70** |
| Kelly hemostat | 0.95 | **0.99** |
| Mayo scissors / needle holder | 0.99 | 0.99 |
| Crile hemostat | 0.76 | **0.61** (worse; it looks like the mosquito and there are few examples) |

### Round 3 (24 Nov): hard-case training and weight averaging

**Why:** the glasses camera has low resolution, and heads and hands move, so the model must cope with blurred, dark and low-quality pictures. paper_v4 could not: on the fresh test with motion blur it scored only 0.49.

**Test sets** (mask mAP50):
- **Clean:** the 129 held-back frames.
- **Hard:** blurred, motion-blurred and dark copies of the clean frames.
- **Fresh:** 20 frames from the 24 Nov mixed clip that no model ever trained on, plus motion-blurred and dark copies.

| Model | Clean | Blur | Motion | Dark | **Fresh** | Fresh + motion | Fresh + dark | Overall* |
|---|---|---|---|---|---|---|---|---|
| paper_v4 | 0.866 | 0.760 | 0.447 | 0.552 | 0.984 | 0.489 | 0.836 | 0.591 |
| paper_v6h | 0.852 | 0.847 | 0.832 | 0.834 | 0.995 | 0.995 | 0.995 | 0.659 ✗ |
| paper_v6m | 0.872 | 0.853 | 0.827 | 0.828 | 0.995 | 0.995 | 0.995 | 0.668 |
| soup v4 + v6h (0.7) | 0.864 | 0.863 | 0.839 | 0.828 | 0.995 | 0.995 | 0.986 | 0.675 |
| soup v4 + v6m (0.6) | 0.884 | 0.876 | 0.835 | 0.815 | 0.995 | 0.995 | 0.978 | 0.684 |
| **soup v4 + v6m (0.7)** ✅ | **0.882** | 0.872 | 0.844 | 0.824 | **0.995** | **0.995** | 0.991 | **0.685** |
| soup v4 + v6m (0.8) | 0.880 | 0.867 | 0.845 | 0.823 | 0.995 | 0.995 | 0.995 | 0.683 |
| soup v4 + v6h + v6m | 0.869 | 0.874 | 0.846 | 0.830 | 0.995 | 0.995 | 0.988 | 0.680 |

\* Overall = (clean + fresh + mean of the five hard sets) / 3, scored with the stricter mask mAP50-95. ✗ = not allowed, because it found or placed tools worse than v4 on clean frames.

**The chosen blend compared with v4 on clean frames:**

| Measure | v4 | Blend |
|---|---|---|
| Mask mAP50 | 0.866 | 0.882 |
| Box mAP50-95 | 0.795 | 0.805 |
| Mask mAP50-95 | 0.668 | 0.667 |

So it would also have passed the old, stricter rule.

**Measured tool lengths vs the printed sizes** (111 frames):

| | Blend | v4 |
|---|---|---|
| Median error | 2.5 mm | 2.7 mm |
| Within 10 mm | 88% | 83% |

**Per tool, on clean frames (v4 → blend):**
- **Up:**
  - Crile 0.61 → **0.76**
  - dental mirror 0.94 → **0.995**
  - Adson 0.97 → **0.995**
  - explorer 0.71 → 0.74
  - periosteal elevator 0.65 → 0.68
  - Metzenbaum 0.87 → 0.88
- **Slightly down:**
  - Minnesota 0.70 → 0.67
  - Army-Navy 0.90 → 0.86
- **Outlines:** the scalpel's thin outline is looser (mAP50-95 0.45 → 0.38).

**Fresh test with motion blur, per tool (v4 → blend):**

| Tool | v4 | Blend |
|---|---|---|
| Mayo scissors | 0.01 | 0.995 |
| Needle holder | 0.09 | 0.995 |
| Metzenbaum | 0.18 | 0.995 |
| Towel clip | 0.47 | 0.995 |
| Adson | 0.48 | 0.995 |

Every tool is now found.

**Guide check on fresh frames (offscreen render):**
- All 12 tools are found; held tools get their arrow; "Step 1 of 3" works.
- With motion blur, measured positions drift by about 5–10 mm, so tools near the 30 mm tolerance can be flagged "slide ~30 mm". Keep the overhead camera steady.

---

## 10. The HUD redesign (one instruction at a time)

**Your complaint:** every tool showed its name and placement at once in large text boxes, and placed tools' cut-out shapes stayed on screen.

**Now** (`app/ui/overlay_painter.py`, `focus_of()`):
- **One focus at a time**, in priority order: the tool in your hand → a tool you clicked → the next guided step → the first correction.
- Only the focus tool gets a fill, a label and a cyan arrow to its slot, which glows with "A1 Scalpel handle".
- **Filled slots disappear.** Correct tools get a thin green line only. Other tools get a faint outline only. Empty slots are a faint dashed shape with no text.
- Bottom bar: one line, like the cube solver:
  - "Step 1 of 9: Move the Scalpel handle to slot A1 (Sharps zone), tips up";
  - "✋ In your hand: …";
  - "✓ Tray complete".
- No zone labels or summary clutter. Alerts are hidden while you hold a tool.

---

## 11. Problems hit and how they were fixed

| Problem | Fix |
|---|---|
| Dental dataset: 21% broken labels | Re-imported: kept good labels, rescued single-tool images, dropped the rest |
| Old look-alike classifier hurt on new photos | Retrained on public_v3 crops (`fine_cls_v3.pt`) |
| Laptop closed / network dropped during training | Resumed the runs |
| Mac lagging | Prime Video stuck at 5 cores; quit it |
| Webcam not opening | macOS camera permission for the terminal |
| Template not on the tray | Auto tray-finding on by default; Case 4471 flow |
| iPhone picture mirrored or upside down, zoomed | `camera.flip: both`; Center Stage off |
| Out of focus on the cardboard box | Re-framed the shot |
| Public model names paper tools wrongly | Recorded the paper kit and fine-tuned (paper_v1 → v4) |
| Kelly / mosquito clips swapped | Caught by printed length; labels fixed |
| Slot-position labelling unusable (deliberate mistakes in the mixed clip) | Named tools by eye from placement groups instead |
| Duplicate overlapping detections | Merged when masks overlap > 50% |
| 2nd mixed clip: 0 frames kept at first | Named the partial towel clips; local-median lighting baseline |
| Tools correctly placed shown as "misaligned" | Position tolerance 15 → 30 mm for the loose paper kit |
| "INSPECT" warnings on paper | Damage check off. The YAML needed `"off"` in quotes, because bare `off` reads as false |
| Cluttered HUD | One-focus redesign (§10) |
| Training watcher woke on a harmless GPU message | Watch only for real errors or completion |

---

## 12. Current settings and how to run it

**Run (phone reconnected, Center Stage off):**
```bash
cd ~/rubik_solver_AR_surgical
source .venv/bin/activate
python main.py
```
Then **Case 4471 → Start**. Hold a tool over the mat to hear where it goes.

Other ways to run:
- `python main.py --mode glasses`: glasses window.
- `python main.py --serve`: state stream on port 8765.
- `python main.py --source data/captures/<session>/frames`: replay a recording.
- `python main.py --weights weights/paper_v2.pt`: try another model.

**Key settings** (`config/settings.yaml`):

| Setting | Value |
|---|---|
| camera | index 1, 1920×1080, flip both |
| detector.weights | `weights/soup_v4_v7a_08.pt` (conf 0.4, imgsz 1024, 8-frame vote). Previous: `soup_v4_v6m_07.pt`, `paper_v4.pt` |
| fine / hinge / defects | off for the paper kit (turn back on for real steel) |
| guidance | position 30 mm, angle 20° |
| llm.provider | auto (Azure) |
| voice | faster-whisper base.en |

**Retrain yourself:**
```bash
python -m training.capture --camera 1 --kind mixed --tray basic_general_surgery --seconds 180
python -m training.build_dataset --name <name>
python -m training.train_yolo --data <name> --model weights/paper_v6m.pt --epochs 4 --imgsz 1024 --batch 4
# then average with v4 (keeps clean accuracy + robustness); script used: soup.py A B alpha out
```

### Pilot study (24–25 Nov)

**Design:** each person does every condition (within-subjects). The bench has 12 tools plus 2 distractors (Crile, Minnesota) that should not end up on the tray. The order alternates: A, C for odd participants and C, A for even. After each trial the person fills in a NASA-TLX sheet.

| Condition | What the person has | What the app shows |
|---|---|---|
| **A** Paper | count sheet + layout diagram | nothing (blind). The camera only measures |
| **B** Station check (optional) | as A, and may ask for a check | blind, except a check panel when K is pressed |
| **C** AR glasses | the glasses HUD | full guidance, speech and alerts |

**Kit:** `docs/study/SPD_Study_Kit.pdf` (copy on the Desktop), 6 pages:
1. Count sheet
2. Layout diagram
3. NASA-TLX
4. NASA-TLX (second copy)
5. End-of-session questionnaire
6. Experimenter protocol with the order table for P01–P10

**Run a trial:**
1. **Study** tab: enter the participant ID (P01…), choose the condition and click **Start trial**.
2. Click **Stop trial** when the person says "done".

Each trial adds a row to `data/sessions/study_summary.csv` with:
- the time;
- what was missing, extra or in the wrong section at the end;
- the number of station checks.

**Results:**
1. Type the TLX sheets into `docs/study/tlx_entry.csv`.
2. Run:
   ```bash
   python -m app.logging.study_report     # → data/study_results/results.md, results.png, results.json
   ```

The report gives per-condition medians, per-person differences and an exact Wilcoxon signed-rank test. Present it as a pilot.

---

## 13. Known weaknesses and next steps

**Weak now:**
- **Minnesota retractor** (0.67) and **periosteal elevator** (0.68): few examples. The Minnesota is a distractor in the study, so a miss there shows up as "extra not flagged".
- **Scalpel handle outline** is loose (thin tool). It is still found and named.
- **Crile vs mosquito:** better (0.76) but still the most confusable pair.
- Under motion blur the measured position drifts 5–10 mm. Correctly placed paper tools already sit 20–29 mm from the slot centre, close to the 30 mm tolerance.
- Most clean held-back outlines were drawn by earlier models, not by hand. A small **hand-checked test set** would make scores more trustworthy.
- The model is trained on **paper** cut-outs. Real steel instruments need their own recordings; the steel models (public_v3, fine_cls_v3, hinge, anomaly) are ready for that.

**Recommended next:**
1. A short clip of the **Minnesota, periosteal elevator and scalpel**, and 30 hand-checked frames as a trusted test set. Then fine-tune v6m 2–4 passes and re-average with v4.
2. When the **real instruments** arrive: record with the same script, fine-tune from public_v3/paper_v4, and turn the steel classifier, open/closed and damage checks back on. Measure real lengths into `config/instruments/`.
3. **Glasses:** run the HUD on the XREAL One Pro (glasses mode works as an external display). Then a native client using the `:8765` state stream and the Eye camera route proven in the cube project.
4. **Pilot study** 24–25 Nov: A paper vs C AR glasses (B optional). Kit, blind mode and report are ready (§12).
5. **Commit and push** the `surgical-tray` branch when you say so. Recordings and weights must stay out of git.

---

## 14. Files and folders map

```
~/rubik_solver_AR_surgical/
  main.py                      start the app (--source bridge: the glasses' camera via the Beam Pro)
  android_bridge/              SPD Copilot Bridge, the Beam Pro app (XREAL libs fetched by get_xreal_libs.sh)
  CLAUDE.md                    project brief
  README.md                    run + feature guide
  docs/PROJECT_HISTORY.md      this file
  docs/study/                  SPD_Study_Kit.pdf (count sheet, layout, NASA-TLX, questionnaire, protocol),
                               tlx_entry.csv (type the TLX sheets in here)
  config/settings.yaml         live settings
  config/trays/                4 trays
  config/instruments/          47 instruments
  config/docs/                 sample policies / IFU / LOTO (fictional samples)
  config/procedures/, config/mock/   lockout procedure, mock cases/inventory/UDI/work orders
  app/                         pipeline, guidance, tray finder, detectors, agent, LLM, voice, UI
  training/                    capture, autolabel, review, build_dataset, train_yolo, eval, importers
                               PUBLIC_DATA.md (sources + licences), RECORDING_GUIDE.md
  tools/                       make_paper_kit.py, record_paper_kit.sh, record_demo.py, make_stl.py
  tests/                       59 tests
  weights/                     all models (paper_v1–v6m, soup_* averaged blends, public–v3, classifiers, anomaly)
  data/captures/               your recordings          (git-ignored)
  data/labels/                 labels per frame         (git-ignored)
  data/datasets/               built datasets           (git-ignored)
  data/train_*.log, overnight.log   training logs
  data/records/, data/audit/, data/sessions/   assembly records, audit, session logs, study_summary.csv
  data/study_results/          pilot-study report (results.md / .png / .json)
  data/datasets/fresh_test/    20 frames never trained on (the honest test)
  .env                         Roboflow key (git-ignored, never shared)
~/Desktop/SPD_Copilot_Instrument_Kit.pdf   buy / 3D-print list for the mentor
~/Desktop/SPD_Paper_Kits/                  printable paper kits (all trays)
~/Desktop/SPD_Basic_Tray_Correct_Layout.png  picture of the correctly laid-out Basic tray
```

---

## 15. Earlier project: Rubik's Cube / Pyraminx AR tutor

A live camera tutor that scans a puzzle, solves it and guides each move with arrows on the real cube. All of it is in the GitHub repo `rubik_solver_AR`, one folder per branch.

| Date | Branch | What |
|---|---|---|
| 9 Oct | `live-solver` (tag demo-v1) | Laptop webcam + Python server + browser. Two-view scan, kociemba solver, YOLO pose cube finder, colour reading, live move tracking with re-plan, undo-the-mistake guidance, hand tracking. Frozen original demo (port 8000) |
| 12–13 Oct | `xreal-glasses` | Proved the **XREAL Eye camera** can be read on the Beam Pro (XRCam method, H.265 2048×1512). It isn't visible to browsers or as a Mac webcam. Built the **Cube Tutor Bridge** Android app: Eye camera → laptop → tutor shown on the glasses |
| 14 Oct | `ar-webcam` | Webcam AR app: x1/x2 arrows, ghost cube (port 5173) |
| 14 Oct | `phone-standalone` | **Runs entirely on the Beam Pro**: ONNX cube finder, Python via Chaquopy, min2phase. 8–11 fps on the real glasses. Demoed 15 Oct |
| 15 Oct | `webcam-anyside` | Any-side scan + retrained cube finder v3 (finds 99% vs 80%) |
| 16–17 Oct | `pyraminx` | Pyraminx tutor: own full solver (933,120 positions), edge-on two-view scan, pyramid finder v3 |
| 17 Oct | `auto-learn` | Self-improving loop: auto-labels demo frames, retrains weekly, switches only if better |
| 17 Oct | `glasses-fast`, `voice` | Cube Tutor Fast app (8-bit model, 11–16 fps on glasses); spoken steps + voice commands |
| 19 Oct | `laptop-voice`, `assistant` | Voice on the laptop; **LLM assistant** (Azure) answers spoken questions + end-of-solve report |
| 22 Oct | `latest`, `any-hold` | Everything in one branch; follows the cube held corner-, edge- or face-on; guided holds |
| 28 Oct | `living-lab-camera` | Living Lab Lumens VC-B10U cameras; recovers from lost frames; stricter solved check |

All of these branches are pushed to GitHub. The **surgical-tray** project reuses the lessons: the find-and-overlay approach, held-object guidance, the LLM through Azure, voice, and the Eye-camera route for the glasses.

---

## 16. Ground rules followed throughout

- Surgical work stays on its own branch and folder, so the cube demos are untouched.
- **No commits or pushes unless you ask** ("save it, don't commit it").
- API keys stay in git-ignored files (`.env`, `~/.cube_tutor_llm.env`) and are never printed or shared.
- Only openly licensed data. No search-engine scraping. Attribution is recorded.
- No claude.ai links in documents meant for others.
- The UI always says "Research prototype – not a clinical device".
