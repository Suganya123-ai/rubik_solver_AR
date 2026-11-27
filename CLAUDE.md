# Surgical Tray Organizer — Project Brief for Claude Code

> Put this file in the root of an empty project folder as `CLAUDE.md`. Claude Code reads it automatically.
> Then start Claude Code there and type the kickoff message at the bottom of this file.

---

## 1. What we are building

A **real-time surgical tray assistant**. The end goal is AR glasses. For now it is a **laptop-webcam prototype**.

The camera looks down at a tray, and the app:

1. **Works for any surgical tray** (general surgery, orthopaedics, oral/maxillofacial, ENT, etc.), not one specialty. It recognizes **which tray/set** it is looking at, e.g. "Basic Laparotomy Set" or "Oral Surgery Extraction Set", and loads that set's expected contents and layout.
2. **Detects and identifies** each instrument in view, at the instrument-type level (and later at the size/variant level).
3. **Checks placement and completeness.** It knows which zone each tool belongs in for the current tray and marks it **green** (correct zone) or **red** (wrong zone, with the zone it should be in). It also lists **missing** and **extra** instruments against the tray's count sheet.
4. **Actively guides the user to place each tool in its correct spot** (see section 4A). It doesn't just mark errors: it shows *where* each tool should go (a ghost outline in its exact slot), points from a misplaced tool to its target, and can walk the user through setting up the whole tray step by step.
3. **Answers questions** through an LLM, e.g. "What is this tool used for?" or "Does this tool have more than one purpose?" The answer is grounded in what the camera currently sees.
4. **(Future work) Flags defective tools and says why**, e.g. bent tip, rust, worn serrations, misaligned jaws.

This is a research/demo prototype, not a clinical device. Keep that wording in the UI.

**Goal of the demo:** show convincingly that AR-guided tray setup is faster, less error-prone and less effortful than the current manual method (paper count sheet) and than fixed-station verification systems (Veris, Censis, Scalpel AI style). The results should support a **research paper**, so measurement and logging are first-class features (section 9).

**Primary user and setting:** a **sterile processing (SPD) technician** assembling and verifying trays at the assembly bench. Planned pilot partner: **Baptist Hospital SPD** (no patient in view, which simplifies privacy). The OR scrub nurse is a later phase.

**Target hardware:** **XREAL One Pro** glasses (display only, 3DoF; optional XREAL Eye camera). Defect detection is future work, not part of this demo.

## 1A. Hardware setup for XREAL One Pro

The One Pro is essentially a wearable display connected over USB-C. It has no built-in camera for our app, and the XREAL Eye add-on is designed for photo/video capture. So:

- **Vision runs on the laptop.** Camera: a USB webcam mounted **overhead looking down at the tray** (most reliable), or a chest/head-mounted USB camera for a first-person view. Abstract the camera behind `FrameSource` so the XREAL Eye can be tried later if its SDK gives us live frames.
- **The glasses show the HUD.** The One Pro appears as an external monitor. Provide a **"glasses mode"** window: full-screen, black background (black = transparent on the optical see-through lenses), large high-contrast text and outlines, minimal clutter. It shows the camera view of the tray with the overlay, plus the current instruction ("Step 3/12: Kelly hemostat → Clamping zone, slot B1").
- **Laptop mode** keeps the normal developer UI (debug panels, JSON state, controls).
- **Limitation to state in the paper:** with 3DoF and no on-glasses camera, overlays are not world-locked onto the physical tray; the user sees a "mirror" of the tray in the glasses. Future work: world-locked holograms on 6DoF Android XR glasses with cameras (e.g. XREAL AURA) using the same backend.
- Keep the pipeline backend separate from the UI so a Unity/Android XR client can later talk to it over a local WebSocket (`/state` stream of `TrayState` JSON).

## 2. Design principles (please follow)

- **Modular and swappable.** The detector, the LLM provider and the defect checker each sit behind a small interface, so I can swap YOLO ↔ DEIMv2, or OpenAI ↔ Gemini ↔ Claude, without touching the rest.
- **The UI is separate from the logic.** The HUD only draws what the pipeline gives it. Later the HUD will move to AR glasses, so keep the rendering layer thin.
- **Config-driven.** Tool classes, tray zones and tool knowledge live in YAML/JSON files, not hard-coded.
- **Built to scale to hundreds of instrument types.** Adding a new instrument or a new tray must not require changing code, and ideally not a full retrain (see section 5A).
- **Grounded LLM answers.** The LLM must answer from a local tool knowledge base plus the live tray state. It should not rely on its own memory for medical facts.
- **Runs locally on my laptop.** If the laptop is a Mac (Apple Silicon), use the `mps` device for PyTorch; otherwise use CUDA if available, then CPU. Don't assume a GPU.
- **Python 3.11+**, type hints, small files, a `requirements.txt`, and a short README with run instructions.

## 3. Tech stack

| Part | Choice |
|---|---|
| Video capture | OpenCV (`cv2.VideoCapture`), run on a worker thread (`QThread`) so the UI never freezes |
| UI / HUD | PySide6: video view plus semi-transparent overlay (boxes, masks, zone grid, labels), a side panel listing the detected tools, and a text box for questions |
| Detection, baseline | **Ultralytics YOLO26** (newest family; fall back to YOLO11 if needed): the `-seg` instance-segmentation model preferred, detection model acceptable. Note: Ultralytics is AGPL-3.0 |
| Zero-shot / auto-labeling | **YOLOE-26** (text-prompted, open-vocabulary detection + masks) for day-one demos before training; **SAM 3** to auto-label masks from text prompts like "dental mirror" |
| Detection, comparison | **DEIMv2** (github.com/Intellindust-AI-Lab/DEIMv2), a real-time DETR detector (boxes only, no masks) |
| Fine-grained classifier (optional stage 2) | Small classifier on the cropped tool, for look-alike pairs (hemostat vs needle holder) |
| LLM | Provider-agnostic interface; implementations for OpenAI, Gemini and Anthropic Claude; API keys from a `.env` file |
| Voice (later) | Hook for speech-to-text (e.g. Whisper) feeding the same question box |

## 3A. Open-source tools to use (full list)

| Part | Tool | Use it for |
|---|---|---|
| Video & geometry | **OpenCV** | Capture, tray outline/corner detection, homography (tray mm ↔ pixels), orientation via `minAreaRect`/PCA |
| UI | **PySide6** | Laptop mode + full-screen glasses mode |
| Detection / segmentation | **Ultralytics YOLO26** (`-seg`) | Main trained detector/segmenter (AGPL-3.0, fine for academic use) |
| Zero-shot demo | **YOLOE-26** | Text-prompted open-vocabulary boxes + masks, for a working demo before training |
| Comparison detector | **DEIMv2** (github.com/Intellindust-AI-Lab/DEIMv2) | Benchmark against YOLO26 in the paper |
| Auto-labeling | **SAM 3** (Meta) | Masks from text prompts ("surgical scissors") on our own videos, then human correction |
| Instrument identification at scale | **DINOv2 / DINOv3** embeddings + **FAISS** | Gallery matching of crops to reference instruments; add new instruments without retraining |
| Tracking / drawing | **Roboflow `supervision`** + **ByteTrack** | Stable IDs across frames (no flicker), annotation helpers |
| Labeling | **CVAT** or **Label Studio** | Annotation tools exporting YOLO / COCO |
| Synthetic data | **Blender + BlenderProc** | Randomized renders of 3D instrument models with automatic labels |
| Tray identification (extra evidence) | **PaddleOCR** or **EasyOCR** | Read printed set names on trays |
| Voice (hands-free) | **faster-whisper** (speech-to-text), **Piper** (text-to-speech) | Spoken questions and spoken step instructions |
| LLM | OpenAI / Gemini / Claude APIs, or **Ollama** (local model) | Grounded Q&A; local model allows offline demos |
| Experiment analysis | **pandas**, **scipy/statsmodels**, **matplotlib** | Analyse study logs (time, errors, NASA-TLX, SUS) for the paper |
| Future: defects | **anomalib** (PatchCore, AnomalyDINO) | Unsupervised defect detection trained on good tools only |
| Future: AR client | **XREAL SDK (Unity)**, later **Android XR** | World-locked holograms on 6DoF glasses, talking to our backend over WebSocket |

## 4. Architecture

```
Webcam ─► FrameGrabber (QThread)
            │
            ▼
        Detector (interface) ── YOLOAdapter | DEIMv2Adapter | MockDetector
            │   returns list[Detection]: class_name, confidence, bbox, mask(optional), crop
            ▼
        (optional) FineClassifier on crops ── resolves look-alike classes
            ▼
        Tracker / smoother ── keeps IDs stable and averages labels over ~5–10 frames to stop flicker
            ▼
        TrayLayout ── maps each tool centroid to a zone, compares to its expected zone
            ▼
        TrayState (JSON) ─────────────┬──► HUD (PySide6 overlay)
                                      ├──► LLM QA (TrayState + ToolKnowledge → answer)
                                      └──► DefectChecker (interface; stub now, PatchCore / VLM later)
```

### Key data structures

```python
@dataclass
class Detection:
    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2 in frame pixels
    mask: np.ndarray | None           # from segmentation models
    crop: np.ndarray                  # cropped image of the tool, kept for the defect / VLM stage
```

`TrayState` is the JSON passed to the LLM and the HUD, for example:

```json
{
  "timestamp": "...",
  "tools": [
    {"id": 3, "name": "needle_holder", "confidence": 0.91,
     "current_zone": "A", "expected_zone": "B", "correctly_placed": false,
     "defect_status": "not_checked"}
  ],
  "missing_tools": ["scalpel_handle_3"],
  "summary": {"total": 4, "correct": 3, "misplaced": 1}
}
```

### Tray zones

- Defined per tray in `config/trays/<tray_name>.yaml` as rectangles in **tray coordinates**, together with that tray's expected instruments and counts.
- **Phase 1:** a fixed paper grid under the webcam with zone corners stored in pixels. Include a simple **calibration mode** where I click the 4 tray corners.
- **Phase 2:** detect 4 **ArUco markers** on the tray corners and compute a homography each frame, so the tray can move. This is also what the AR-glasses version needs.
- A tool's zone is decided by its **mask centroid** (or bbox centroid if there is no mask). If the tool straddles two zones, use the zone that holds most of the mask's area.

## 4A. Placement guidance (helping the user put tools in the right place)

Zones are not precise enough to guide someone. Each tray YAML therefore defines **slots**: one per expected instrument, with an exact position, orientation and footprint inside its zone.

```yaml
# config/trays/basic_general_surgery.yaml (excerpt)
name: Basic General Surgery Tray
size_mm: [480, 320]
zones:
  clamping: {rect: [0, 0, 160, 320], color: "#4aa3ff"}
slots:
  - id: B1
    instrument: kelly_hemostat
    zone: clamping
    center_mm: [40, 80]
    angle_deg: 90          # tips pointing toward the top of the tray
    order: 3               # position in guided setup sequence
```

Guidance features (all drawn in the HUD, and later as AR holograms):

- **Ghost outlines:** each empty slot shows a faint silhouette of the instrument it expects, rotated to the right angle and labelled ("Kelly hemostat"). Filled correctly = solid green; empty = ghost; wrong tool in slot = red.
- **"Where does this go?"** When a tool is picked up or detected out of place, its target slot pulses and an **arrow** is drawn from the tool to the slot, with a short label ("→ B1, Clamping zone, tips up").
- **Fine alignment feedback:** once the tool is in the right slot, check position and rotation against the slot. Show "rotate ~30° clockwise" or "slide left" until it's within tolerance, then snap to green.
- **Guided setup mode:** a checklist that goes through the tray in `order`. It highlights one slot at a time ("Step 3 of 12: place the Kelly hemostat here"), advances automatically when the tool is detected correctly in place, and shows progress (e.g. 7/12).
- **Fix-up mode:** for a partly filled tray, list the corrections in a sensible order (wrong-zone tools first, then missing ones) and guide them one by one.
- **Voice / text prompts:** each step has a short spoken-style instruction (text-to-speech hook), so it works hands-free on glasses. The user can ask "where does this go?" or "what's next?" and the LLM answers from the tray state.
- **Orientation needs the mask or a keypoint:** use the segmentation mask's principal axis (PCA/minAreaRect) to estimate the tool's angle, and a tip/handle cue (or a later keypoint model) to tell which end is which.
- **Coordinates:** all slots are in tray millimetres. The ArUco homography maps them to screen pixels, so the ghosts stay on the tray when the camera (or the user's head) moves.

`TrayState` gains per-tool `target_slot`, `position_error_mm`, `angle_error_deg`, `placement_status` (`correct | wrong_zone | misaligned | missing | extra`), plus `next_step` for guided mode.

## 4B. Agent layer ("SPD Copilot"): beyond Q&A

The LLM is not only a chatbot. It sits on top of the perception + guidance pipeline as an **agent that can look things up, act and document, with a human always approving**. Rule: the **procedure (tray build) is a deterministic state machine** that cannot be skipped; the LLM understands speech, explains deviations, retrieves rules, drafts records and chooses among *allowed* tools, but never invents the procedure.

```
Perception (TrayState JSON) ─► Orchestrator (state machine + LLM)
                                 ├─► Planner: case → required tray list (mock case schedule / preference card / count sheet)
                                 ├─► Rules/RAG: answers with citations from IFUs, AAMI ST79-style policy excerpts, hospital policy (sample docs)
                                 ├─► Tools: mock inventory/loaner lookup ("instrument missing → is a replacement available?"), mock notifications/work orders
                                 ├─► Documentation: assembly record with timestamps, image evidence, exceptions, technician voice sign-off
                                 └─► Safety gate: confidence thresholds, refuses to act on low confidence; human confirms every consequential action
                               ─► Output: voice + glasses overlay; audit log; supervisor notification for exceptions
```

Demo story (~5 min): technician says "start tray for case 4471" → planner loads the required tray → perception ticks off instruments as they are laid out, guidance shows where each goes → a missing item triggers an inventory lookup and a suggested substitute, and "can I substitute?" is answered with a cited policy/IFU snippet → the documentation agent writes the assembly record → the tray is never released without human confirmation.

Implementation notes:
- `app/agent/`: `orchestrator.py` (state machine + LLM tool calling), `planner.py`, `rag.py` (local vector index over `data/docs/`, answers must cite the source), `tools/` (mock inventory, mock notifications), `documentation.py`, `safety_gate.py`, `audit_log.py`.
- **Proactive alerts:** the agent may speak up unprompted for high-value events ("Needle holder is in the clamping zone", "Tray incomplete: 2 instruments missing") but rate-limit them.
- Everything real vs mock: perception, count reconciliation, guidance, RAG with citations and documentation are **real**; case schedule, inventory, notifications and tracking-system integration are **mocked**.
- **Privacy:** visible recording indicator in the HUD, no faces stored, configurable retention. Record sessions (with consent) as first-person video to grow our own dataset from day 1.
- Later: read **laser-etched codes / UDI** on instruments (OCR/DataMatrix) as extra identification evidence.

## 5. Tool classes, zones and knowledge (v1 demo set)

The v1 set mixes **general surgery** and **oral surgery** to prove the system works across specialties. It is a starting set, not the scope. Keep it in `config/instruments/` and `config/trays/`. The LLM uses it as ground truth.

**Demo tray A: Basic General Surgery Tray**

| class_name | Tool | Visual cues | Uses (multi-purpose info for the LLM) | Zone |
|---|---|---|---|---|
| `scalpel_handle_3` | Scalpel handle #3 | Flat, straight, slotted blade mount | Holds #10/#11/#15 blades; not useful without a blade | **Sharps** |
| `mayo_scissors` | Mayo scissors | Heavy, blunt tips, straight or curved | Cutting heavy tissue (curved); cutting sutures (straight) | **Cutting** |
| `metzenbaum_scissors` | Metzenbaum scissors | Long thin handles, short delicate blades | Cutting and blunt-dissecting delicate tissue (should not be used on sutures) | **Cutting** |
| `adson_forceps` | Adson tissue forceps (with/without teeth) | Small thumb forceps, wide handle, narrow tip | Holding skin edges during suturing; toothed vs non-toothed is a fine-grained test | **Grasping** |
| `kelly_hemostat` | Kelly hemostat | Ring handles, ratchet, jaws serrated halfway | Clamping larger vessels, blunt dissection, holding tissue | **Clamping** |
| `mosquito_hemostat` | Mosquito hemostat | Like Kelly but smaller, fully serrated fine jaws | Clamping small vessels, holding sutures, grasping small fragments | **Clamping** |
| `needle_holder` | Mayo-Hegar needle holder | Ring handles, ratchet, **short thick cross-hatched jaws** | Holding and driving suture needles only | **Suturing** |
| `towel_clip` | Backhaus towel clamp | Small, curved pointed tips | Securing drapes; sometimes used to grasp bone or tissue | **Draping** |
| `army_navy_retractor` | Army-Navy retractor | Double-ended flat L-shaped blades | Retracting superficial tissue/wound edges | **Retraction** |

**Demo tray B: Oral Surgery Tray**

| class_name | Tool | Visual cues | Uses (multi-purpose info for the LLM) | Zone |
|---|---|---|---|---|
| `dental_mirror` | Mouth mirror | Thin handle, small round angled head | Indirect vision, reflecting light into the mouth, retracting cheek/tongue | **A: Examination** |
| `explorer` *(optional)* | Dental explorer / probe | Thin handle, sharp curved wire tip | Detecting caries and calculus, checking margins | **A: Examination** |
| `hemostat` | Mosquito hemostat | Ring handles, ratchet lock, long thin serrated jaws | Clamping vessels, holding small tissue, grasping tooth/root fragments or debris | **B: Grasping** |
| `needle_holder` | Needle holder | Ring handles, ratchet, **short thick jaws with cross-hatched grip** | Holding and driving suture needles (should not be used as a clamp) | **B: Grasping** |
| `minnesota_retractor` | Minnesota retractor | Flat, offset/curved blade ends | Retracting cheek, lip and flap; also shields the tongue/soft tissue while drilling | **C: Retraction/Access** |
| `periosteal_elevator` *(optional)* | Molt #9 periosteal elevator | Double-ended, one pointed and one broad rounded end | Lifting mucoperiosteal flaps, also used as a light retractor and to loosen tissue around teeth | **C: Retraction/Access** |
| `scalpel_handle_3` | Scalpel handle #3 | Flat straight textured handle with a slotted blade mount | Holds blades (e.g. #15 in oral surgery); not useful without a blade; needs safe blade removal | **D: Sharps** |

Zone names and letters are **per tray**, defined in each tray's YAML. The same instrument (e.g. scalpel handle, needle holder) can appear in several trays with different zones.

**Look-alike groups are the key test:** hemostat vs needle holder, Kelly vs mosquito, Mayo vs Metzenbaum scissors, toothed vs non-toothed Adson forceps. They differ in small details (jaws, tips, size). Plan for it: higher input resolution, a crop-based fine classifier/embedding match on the tip region, a scale reference (the ArUco markers give real-world size, which separates Kelly from mosquito), and a per-class confusion matrix in evaluation.

## 5A. Scaling to every surgical tray

A real hospital has thousands of instrument types, and many look almost the same (hemostat variants, scissors types, forceps with/without teeth). A single fixed-class detector will not scale. Design for this from the start:

- **Two-stage recognition:**
  1. **Class-agnostic instrument detector/segmenter**: finds "a surgical instrument" plus its mask, whatever the type.
  2. **Instrument identifier**: embeds each crop (e.g. DINOv2/DINOv3 features) and matches it against a **gallery** of reference embeddings (nearest neighbour). Adding a new instrument = photographing it from ~20–50 angles and adding the embeddings to the gallery, with **no retraining**. Train a fine-tuned classifier later for the hardest look-alike groups.
- **Hierarchical labels** (as in HOSPI-Tools): `specialty → tray/set → instrument family → instrument type → size/variant`, e.g. `general → basic_laparotomy → clamp → hemostat_kelly → 14cm`. The UI can show the confident level when the fine level is uncertain ("clamp, likely Kelly").
- **Tray definitions as data:** `config/trays/<tray_name>.yaml` lists expected instruments with counts, the zone layout and each instrument's zone.
- **Tray identification without markers (required):** the system must work out which tray it is looking at by itself.
  1. **From contents:** compare the detected instruments with each tray definition (weighted set matching: distinctive instruments like a Minnesota retractor count more than common ones like a scalpel handle). Keep a running belief over frames and lock in once confident.
  2. **From the container:** tray size/shape/colour and any printed set name (OCR) as extra evidence.
  3. **Empty or nearly empty tray:** contents give no clue, so ask the user ("Which set are you assembling?", by voice or a quick pick) and show the top guesses.
  4. Always show the identified tray and its confidence, and allow a one-tap correction.
- **Finding the tray without markers:** detect the tray outline (segmentation or rectangle/contour detection) and compute the homography from its 4 corners each frame. ArUco markers are allowed only as a development fallback, not in the final demo.
- **Knowledge base per instrument** in `config/instruments/*.yaml` (name, aliases, family, specialty, uses, multi-purpose notes, handling/safety notes, common defects). The LLM answers from this.
- **Fixed-class detector is still allowed** for the first demo (YOLO26-seg trained on the v1 classes below), but behind the same `Detector` interface so the two-stage version can replace it.

## 6. Data plan

### Public datasets (for pre-training / mixing in)

| Dataset | What it gives us | Notes |
|---|---|---|
| **HOSPI-Tools** (Zenodo) | 360 tool classes in a hierarchy (specialty → pack → set → tool), general surgery + orthopaedics, DSLR + webcam, cluttered/occluded images | **Main dataset for the "every tray" goal**: widest class coverage, and its hierarchy matches our tray/set design |
| **PWISeg surgical instrument dataset** (arXiv 2311.09819) | >10,000 annotated instruments, photographed in trays from multiple angles and in a real OR, COCO format | Tray-style clutter and lighting; good for the class-agnostic detector |
| **SURGICAL TOOLS** (Mendeley, 2025) | 9 classes (forceps, hemostats, scalpels, scissors…), overlapping and cluttered scenes, blur, artificial blood, varied lighting | General surgery tools and clutter robustness |
| **DocCheck Rona** (GitHub `DocCheck/Surgical-Instrument-Detector`) | YOLOv5 setup + dataset, 12 instrument classes | YOLO-format labels; convert as needed |
| **OSI26** (Baidu AI Studio, from the improved-YOLOv7x paper, Sensors 2023) | 26 commonly used surgical instruments | Extra general-surgery classes; check access/license |
| **3D-COSI** (Zenodo, Sci Data 2023) | 103 3D-scanned STL instrument models (retractors, forceps, clamps…, strongest in dental/maxillofacial), plus a Blender add-on for variants | **Synthetic rendering and 3D printing**. License CC BY-NC 4.0 (non-commercial). ~130 GB total; fetch only the STL archive. Also on MedShapeNet |
| **Annotated Dental Instrument Dataset** (Mendeley, 2026) | 847 images, 22 dental instrument types, YOLO boxes, white background | Oral/dental tray coverage |
| **SurgScan defect dataset** (arXiv 2510.14525) | 11 instrument types, 5 defect types (crack, cut, pore, scratch, corrosion) | Future defect stage; availability unconfirmed, contact the authors |
| **Roboflow Universe dental sets** (e.g. `dental-detect-2`) | Small sets with classes like mouth mirror, explorer, blade holder | Oral tray extras; check label quality and license first |
| **Purdue unsupervised defect method** (arXiv 2509.21561) | Method + evaluation set for surgical-instrument defects, trained on defect-free images | Future defect stage; reference method |
| **MVTec AD** (built into anomalib) | Standard industrial anomaly benchmark | Sanity-check the defect pipeline before using our own tools |

Not useful for this project: laparoscopic/robotic video datasets (Cholec80, EndoVis, CholecInstanceSeg, ROBUST-MIS). They show instruments inside the body, not on a tray.

### Our own data (most important)

Public data will not match our exact tools, tray or webcam. Plan for:

1. **Real captures:** record short webcam videos of our physical tools on the tray (different lighting, angles, overlap, partly out of frame). Extract frames, label them with **Roboflow, CVAT or Label Studio**, and use **SAM 3** (text prompts like "surgical scissors") to auto-label masks, then correct them.
   For the gallery approach (section 5A), also capture each instrument alone from ~20–50 angles.
2. **Synthetic data:** a Blender script (BlenderProc is fine) that loads STLs from 3D-COSI (or our own print files), randomizes **metallic vs matte materials**, lighting, camera angle, background and clutter, and exports **COCO / YOLO-seg labels automatically**.
3. **Mix:** train on synthetic + public data, then fine-tune on our real captures. **Always evaluate on real images only.**

## 7. Physical test kit

- **Buy where possible.** Basic stainless general-surgery and dental instrument kits (student/veterinary kits) are cheap, and real metal reflections are what the final model has to handle. Start with the two demo trays in section 5.
- **3D print** for extra copies and for **defect samples** (bent tips, chipped jaws, missing serrations). Print in matte grey PLA first to test the logic, then silver/metallic PLA or paint to test reflections.
- Print files: use 3D-COSI STLs where the tool exists there.
- **Tray:** a printed paper grid with thick high-contrast zone borders, and 4 ArUco markers in the corners (generate them with OpenCV).

## 8. Build phases

**Phase 1: skeleton (do this first, no ML yet)**
- Project structure, `requirements.txt`, README, `.env.example`.
- PySide6 window with a live webcam feed on a worker thread and an FPS counter.
- Zone grid overlay from the selected tray's YAML (a dropdown to switch between the two demo trays), plus a 4-corner calibration click mode.
- Missing/extra instrument list against the selected tray's count sheet.
- Placement guidance with mock detections: ghost outlines in empty slots, an arrow from a misplaced (draggable) fake tool to its target slot, rotation/offset hints, and a guided setup mode that steps through the slots and advances when a fake tool is dropped in the right place.
- `MockDetector` that returns fake moving detections (or lets me drag fake boxes with the mouse), so I can test the green/red zone logic now.
- `TrayLayout` zone logic + `TrayState` JSON shown in a side panel.
- Question box wired to an `LLMClient` interface with a `MockLLM` that echoes the JSON context.
- **Done when:** I run `python main.py`, see my webcam, see the zones, see fake tools turn green/red when they move between zones, and can type a question and get a mock reply.

**Phase 2: real detector**
- `YOLOAdapter` that loads my trained weights from a path in config.
- Training scripts: dataset YAML, `train_yolo.py`, `eval.py` (mAP + confusion matrix + per-class precision/recall).
- Data utilities: video → frames, COCO ↔ YOLO conversion, train/val/test split.
- Temporal smoothing / tracking so labels don't flicker.

**Phase 3: real LLM**
- OpenAI / Gemini / Claude clients behind the same interface.
- System prompt: "Answer only using the provided TOOL_KNOWLEDGE and TRAY_STATE. If the user says 'this tool', it means the tool closest to the frame centre, or the one I clicked. If unsure, say so."
- Clicking a tool in the HUD selects it as "this tool."
- Streaming answer shown in the HUD.

**Phase 4: DEIMv2 + comparison**
- `DEIMv2Adapter` + a benchmark script comparing YOLO11 and DEIMv2 on our real test set (mAP, FPS on my laptop, hemostat/needle-holder confusion).

**Phase 5: scale-out (every tray)**
- Class-agnostic instrument segmenter + embedding gallery identifier (section 5A), behind the `Detector` interface.
- Script to enroll a new instrument from a short video (auto-crop with SAM 3, embed, add to gallery).
- Hierarchical labels and tray recognition from tray ID marker/QR.
- Train/evaluate on HOSPI-Tools to measure how it handles hundreds of classes.

**Phase 6: agent layer (section 4B)**
- Orchestrator state machine + LLM tool calling, planner with mock case/tray data, RAG with citations over sample IFU/policy docs, mock inventory tool, documentation record, safety gate, audit log, voice sign-off.

**Phase 7: synthetic data pipeline**
- Blender/BlenderProc script as described in section 6.

**Future: defect detection**
- `DefectChecker` interface that receives `Detection.crop`.
- Option A: **PatchCore** or **AnomalyDINO** (via `anomalib`) per tool class, trained only on good tools; outputs an anomaly score + heatmap. Mask out the background with the segmentation mask before scoring (this is what the Purdue surgical-defect paper, arXiv 2509.21561, found important).
- Option B: send the crop to a **vision-language model** with the prompt "Inspect this <tool> for defects: bent tip, corrosion, worn serrations, misaligned jaws, cracks. Explain."
- HUD shows a warning icon and the reason.

## 9. Evaluation and logging (for the paper)

The demo has to *prove* the value, so build measurement in from Phase 1.

**Session logger** (`app/logging/session_log.py`): every session writes a JSONL file with timestamps for each event: tray identified, each instrument placed, correct/incorrect placement, corrections, guidance steps shown, questions asked to the LLM, completion. Add a simple **study mode** with a participant ID, condition name, start/stop button, and a CSV export.

**User study design (within-subjects, counterbalanced order):**

| Condition | What the participant uses |
|---|---|
| A. Manual baseline | Paper count sheet + printed tray layout picture |
| B. Fixed-station verification | Laptop screen next to the tray that only checks the tray when asked (green/red + missing list), no step-by-step guidance (approximates competitor systems) |
| C. Our system | XREAL One Pro glasses with live guidance, placement arrows, and Q&A |

Run with novices (e.g. students) and, if possible, a few experienced staff. Use the two demo trays.

**Metrics:**
- **Time:** total assembly time per tray; time per instrument.
- **Errors:** missing, extra, wrong-zone and misaligned instruments in the finished tray (checked by a human against ground truth), and errors caught vs missed.
- **Effort:** NASA-TLX workload questionnaire, System Usability Scale (SUS), and the number of times the participant had to look away or consult the sheet.
- **Learning:** novices' performance on the second tray / second trial.
- **Documentation:** completeness and time to produce the assembly record (manual vs automatic).
- **Detection quality per tray:** missed-item detection rate, false alarms per tray.
- **System metrics:** detection mAP and per-class accuracy (especially look-alike groups), tray-identification accuracy and time-to-identify, end-to-end latency/FPS, and time to enroll a new instrument.

**Comparison with competitors:** we can't test their products, so compare features and published claims in a table (fixed station vs wearable, guidance vs check-only, explanation/Q&A, hardware cost), and use condition B as the measured stand-in.

**Licensing note:** this is academic work, so CC BY-NC data (3D-COSI) and AGPL code (Ultralytics) are fine; cite them.

## 9A. Related work, evidence and claims (for the paper)

**Closest prior work to cite and compare against:**
- **Multi-Camera AR Guidance for Surgical Instrument Handling and Assembly** (arXiv 2606.04992, TUM-led): marker-free 6D pose trained on synthetic data, AR head-mounted display; 29 scrub nurses in a simulated knee arthroplasty were **21.3% (4.76 min) faster** than with a paper manual, with lower workload and comparable errors. This is our main baseline study; our difference is SPD tray assembly, every tray type, placement guidance, and the agent layer. Note it is an OR result, not SPD.
- **Towards Autonomous Instrument Tray Assembly for SPD** (arXiv 2602.01679): robotic tray packing with YOLO12 detection + cascaded ResNet fine-grained classifier; 31 instruments, 6,975 annotated images. Useful sizing guide and architecture reference (dataset release not confirmed).
- **Purdue / PRF** lab prototypes (tech nos. 2026-QIU-71307, 2026-QIU-71308, 2026-ZHU-71303): fine-grained instrument identification and unsupervised defect detection; benchtop only.
- **Mayo Clinic** instrument detection/counting proof-of-concept (PMC11265075).
- **RIF Robotics** (Wellstar pilot): robot that autonomously assembled a minor general surgery tray, which is a different approach (robot vs guided human).
- Agentic + first-person systems: **MICA** (arXiv 2509.15237, multi-agent industrial assistant with a safety-checker agent, offline), **ContextAgent** (arXiv 2505.14668, proactive wearable agent), **VisionClaw** (arXiv 2604.03486, glasses + Gemini Live + agent, reactive), **Egocentric Co-Pilot** (arXiv 2603.01104), smart-glasses survey (arXiv 2609.19793).
- Mistake detection from first-person video: **IndustReal** (WACV 2024), **HoloAssist** mistake-detection challenge.
- Later OR phase datasets: **EgoSurgery-Phase / EgoSurgery-HTS**, **EgoExOR** (arXiv 2505.24287).

**Problem evidence:** BMJ Quality & Safety (qualitysafety.bmj.com/content/30/4/271): most of 3,900 tray defects arose during **assembly**, affecting ~5% of surgical cases; missing instruments were the most common defect. Becker's ASC: 86 errors in 17,348 trays over 30 days.

**Do not quote:** VisionClaw "37% faster", Egocentric Co-Pilot "98.5% completion", "AR cut SPD errors 70% at Michigan/Cleveland/Johns Hopkins", and vendor claims (iFactory etc.). These are unverified.

**IP note:** patents exist on AR highlighting of instruments (Zimmer US 12,444,141), wearable AR in sterilization units (US 12,453,606) and image-based instrument inventory (US 12,505,914). Fine for academic research; frame our contribution around guided placement, tray identification and the agentic workflow, and get legal review before any commercial step.

## 10. Folder layout (suggested)

```
surgical-tray-organizer/
├── main.py                 --mode laptop | glasses
├── config/                 settings.yaml
│   ├── trays/              basic_general_surgery.yaml, oral_surgery.yaml, ...
│   └── instruments/        one YAML per instrument (knowledge base)
├── app/
│   ├── capture.py          FrameSource interface + webcam implementation (QThread)
│   ├── ui/                 laptop_window.py, glasses_window.py, overlay_painter.py
│   ├── layout.py           TrayLayout, tray outline/corner detection, homography, slots
│   ├── tray_id.py          tray identification from contents (+ container, OCR later)
│   ├── guidance.py         ghost slots, arrows, alignment hints, guided/fix-up modes
│   ├── state.py            Detection, TrayState
│   ├── tracking.py         smoothing / IDs (supervision + ByteTrack)
│   ├── detectors/          base.py, mock.py, yolo.py, yoloe.py, deimv2.py, gallery.py
│   ├── llm/                base.py, mock.py, openai_client.py, gemini_client.py, claude_client.py, ollama_client.py
│   ├── agent/              orchestrator.py, planner.py, rag.py, tools/, documentation.py, safety_gate.py, audit_log.py
│   ├── voice/              stt.py (faster-whisper), tts.py (Piper)   [later]
│   ├── server.py           WebSocket stream of TrayState for a future AR client
│   ├── logging/            session_log.py, study_mode.py
│   └── defects/            base.py, stub.py   (patchcore.py, vlm.py later)
├── training/               prepare_data.py, autolabel_sam3.py, train_yolo.py, eval.py, enroll_instrument.py
├── synthetic/              blender_render.py
├── analysis/               study_analysis.ipynb (time, errors, NASA-TLX, SUS)
├── data/                   (gitignored; data/docs/ holds sample IFU/policy PDFs for RAG, data/mock/ holds cases + inventory)
└── weights/                (gitignored)
```

---

## Kickoff message to type in Claude Code

> Read CLAUDE.md. Build **Phase 1 only**: a laptop mode and a glasses mode for the XREAL One Pro (section 1A), the session logger from section 9, the PySide6 webcam app with the zone overlay, calibration mode, MockDetector (draggable fake tools), TrayLayout/TrayState logic, the placement guidance from section 4A (ghost slots, arrows, alignment hints, guided setup mode), and the MockLLM question box. No real ML models yet, but keep the Detector and LLM interfaces ready for me to plug in trained weights and API keys. Before writing code, show me the file plan in a few lines. When done, tell me how to run it and what to test.
