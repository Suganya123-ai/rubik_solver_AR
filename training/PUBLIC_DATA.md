# Open-source data and models: what we checked and what we use

Checked on 2026-11-10 against the list in CLAUDE.md §3A and §6. Licences are from the hosting pages.

## Used

| Resource | What it gave us | Licence | How |
|---|---|---|---|
| **HOSPI-Tools** (small YOLO version, 170 MB) [zenodo.org/records/6796559](https://zenodo.org/records/6796559) | 13,471 real hospital photos of 18 steel instrument types, top-down, plain background. Matches ours: **Mayo needle holder, Metzenbaum, curved Mayo scissors, No.3 BP (scalpel) handle**; look-alikes: No.4 handle, Bonney toothed vs non-toothed, Crile hemostat | CC BY 4.0 | `training/import_hospi.py`: boxes → outlines with MobileSAM → `data/datasets/hospi` |
| **Annotated Dental Instrument Dataset** (YOLO26 export, 44 MB of the 343 MB file) [data.mendeley.com/datasets/mh6zpc7y9g](https://data.mendeley.com/datasets/mh6zpc7y9g) | 2,178 top-down photos, 22 types incl. **Mayo-Hegar needle holder vs straight artery forceps** (hemostat), curved scissors, tweezers, elevators | CC BY 4.0 | `training/import_dental.py`: rough polygons → MobileSAM outlines → `data/datasets/dental` |
| **YOLOE-26** (Ultralytics) | Zero-shot "instrument finder". With prompts *scissors, tweezers, knife, pliers, tool, metal tool* it found **99% (198/201)** of HOSPI test instruments, 0.07 false boxes per image. Prompt "surgical instrument" found **0%**. It can't name them (4% zero-shot naming) | AGPL-3.0 | `training/autolabel.py`: proposes outlines for mixed/test recordings (with MobileSAM) |
| **MobileSAM** (via Ultralytics; the brief's SAM 3 needs gated access) | Sharp outlines from a box: thin tips and finger rings, where OpenCV GrabCut bleeds into the background | Apache-2.0 | importers above + "add outline by box" in `training/review.py` |
| **DINOv2 ViT-S/14** | Photo matching (brief §5A gallery). On 15 HOSPI types never trained on: **75.7%** correct with 30 photos per type, **88.6%** with 100. Weak spots: No.3 vs No.4 handle (size), toothed vs non-toothed | Apache-2.0 | `app/identify/gallery.py`, `training/gallery_eval.py` |

Pre-training: `python -m training.merge_datasets --out public hospi dental`, then
`python -m training.train_yolo --data public --imgsz 640 --batch 8 --name public --no-app`
(batch 16 swaps on a 16 GB Mac and runs ~150x slower).

### Result of the public pre-training (2026-11-11)

YOLO26s-seg, 640 px, 30 passes, 7.8 h on the M1 Pro. 5,541 training images, 36 instrument types.
Held-out test set: 794 photos / 1,377 instruments **from the same two datasets** (same cameras and
backgrounds as training, so real-bench accuracy will be lower until fine-tuned on our recordings).

| | Result |
|---|---|
| Instruments found with the right name | **85.5%** (box mAP50 0.900, mask mAP50 0.847) |
| Our instruments: needle holder / Metzenbaum / Mayo scissors / scalpel handle #3 | recall 0.94 / 1.00 / 0.95 / 1.00, precision 0.95 / 1.00 / 0.95 / 0.98 |
| No.3 vs No.4 scalpel handle | 1 mix-up of 80 (photo matching: 24-33 of 120) |
| Bonney toothed vs non-toothed | 3 mix-ups of 80 (photo matching: 9-28 of 113) |
| Mayo vs Metzenbaum scissors | 0 of 122 |
| Needle holder vs hemostats (Crile, straight artery forceps) | 0 |
| Weakest | the 14 dental extraction-forceps types (missed 30-60%); not in our trays |

**Correction (2026-11-11 afternoon):** 21% of the dental labels turned out to be broken at the source
(rotated rectangles collapsed into lines, in 55% of images), so the result above is partly graded against
wrong labels. `import_dental.py` now keeps 989 good images, rescues 757 single-instrument ones (class from
the label, outline from the YOLOE + MobileSAM finder) and drops 428. Fine-tuned 10 passes from
`weights/public.pt` on the corrected set (`public_v2`, 2.0 h):

| | public (broken labels) | **public_v2 (corrected)** |
|---|---|---|
| Instruments found with the right name | 85.5% of 1,377 | **95.1% of 1,115** |
| Mask mAP50 | 0.847 | **0.930** |
| Needle holder recall / precision | 0.94 / 0.95 | **0.99 / 1.00** |
| Toothed vs non-toothed Bonney | 3 of 80 | 5 of 80 |

Caveats: the test set shrank (broken tray photos dropped); the 757 rescued outlines are machine-drawn and
only spot-checked; test photos come from the same datasets as training.

Weights: `weights/public_v2.pt` (current best) and `weights/public.pt` (not used by the app automatically). Try it: `python main.py --weights weights/public.pt`. Fine-tune on our own recordings
with `--model weights/public.pt` (the class head is rebuilt for our classes; what the model learned about
steel instruments carries over).

## Checked, not used (for now)

| Resource | Why not |
|---|---|
| **SURGICAL TOOLS** (Mendeley, 2025) [data.mendeley.com/datasets/cyghvmjrt3](https://data.mendeley.com/datasets/cyghvmjrt3/1) | Licence **CC BY-ND 4.0** (no derivatives: relabelling to our classes is a derivative), and the download contains images only, no label files |
| **DocCheck Rona** dataset | Not actually published: Hugging Face only has the trained YOLOv5 model ([DocCheck/medical-instrument-detection](https://huggingface.co/DocCheck/medical-instrument-detection), **CC BY-NC 4.0**). They also have an *orientation estimation* model worth a look later |
| **3D-COSI** [zenodo.org/records/8379918](https://zenodo.org/record/8379918) | Licence is **CC BY 4.0** (the brief says BY-NC). The instrument STL archive alone is 5.2 GB (Blender parts up to 11 GB each); for Phase 7 (synthetic renders), out of scope for the two weeks |
| **PWISeg** dataset (arXiv 2311.09819) | No public download link found in the paper or project pages |
| HOSPI-Tools full DSLR set (2.2 GB) | The small set already covers the classes we need |

## Not checked yet

OSI26 (Baidu AI Studio, account needed), SurgScan defect data (availability unconfirmed), Roboflow
dental sets, MVTec AD (defects are future work).

## Attribution (CC BY 4.0 requires it)

- HOSPI-Tools Dataset, University of Waikato, Zenodo record 6796559 (take the author list and citation
  from the record page before publishing).
- Annotated Dental Instrument Dataset for YOLO Object Detection, Mendeley Data mh6zpc7y9g (Roboflow
  project "dental-surgical-tools" v3).
- Roboflow Universe: "Suturing Kit Tools Final 2" v2 (workspace practicum-ii-iii), "surgical-subset" v10
  (workspace surgical-instruments-ryzjp), both CC BY 4.0; "Surgical Tools" v2 (workspace st-lab), MIT.

## Look-alike classifier (second stage), 2026-11-11

YOLO26s-cls on 10,773 instrument crops (320 px) from public_v2, 30 passes, ~75 min on the M1 Pro.
Crop accuracy on validation: 99.5% (crops from true outlines: an upper bound). In the cascade, on the
detector's own outlines (1,083 detected test instruments; threshold chosen on validation = 0.95):

| | Detector alone | Detector + classifier |
|---|---|---|
| Named correctly | 98.1% | **98.7%** (8 fixed, 1 broken) |
| Bonney toothed vs non-toothed | 5 mix-ups | 3 |
| No.3 vs No.4 scalpel handle | 2 | 0 |

Small gain here because the detector is already strong on these photos; the classifier matters more on
our own bench images, where fine details (teeth, jaw length) are smaller in the frame.

## Real manufacturer IFUs (2026-11-11)

Loaded for cited answers (`training/ingest_docs.py`; PDFs kept locally in git-ignored `data/docs/pdf/`):
- Integra "Care and Handling of Surgical and Dental Instruments" (via valuemed.ca)
- Miltex / Padgett instruments IFU example (via cpsa.ca)
- instruMED IFU001 care, handling and reprocessing of re-usable surgical instruments (instrumed.com.au)
Not usable: Altomed and 3M (direct download blocked), Surgical Holdings (PDF text extracts as gibberish).

## Tray lists and the open/closed dataset (2026-11-12)

Search engines were NOT scraped (Yandex/Google image results are mostly copyrighted and automated
scraping breaks their terms); only openly licensed data and published instrument lists are used.

| Source | What it gave | Licence / basis | Used for |
|---|---|---|---|
| [hinged-state-classifier-crops](https://huggingface.co/datasets/joonhaim/hinged-state-classifier-crops) (Hugging Face) | 1,512 crops of clamps, needle holders, scissors: open vs closed | MIT | `weights/hinge_cls.pt` (96.8% on 157 held-out crops): "sterilize in the open position" check |
| [Surgical Holdings minor general set](https://www.surgicalholdings.co.uk/minor-general-set.html) | Published instrument list (24 items) | Facts (an instrument list) | `config/trays/minor_general_set.yaml` via `training/make_tray.py` |
| [Organ procurement instrument checklist](https://www.organdonationalliance.org/wp-content/uploads/2020/10/Major-INSTRUMENT-INVENTORY-CHECKLIST.pdf) | Real count sheet with quantities (127 instruments, stringers) | Facts | `config/trays/organ_procurement_set.yaml` (stress test: too big for one camera view) |
| Wikimedia Commons | Searched: only a handful of genuine photos per instrument, noisy results | CC (per file) | Not used: too few to matter |
| Roboflow Universe sets | 4 downloaded, 3 used (below) | CC BY 4.0 / MIT | `data/datasets/roboflow` via `training/import_roboflow.py` |

New instruments from count sheets are STUBS (`stub: true`): name, family, silhouette, length if stated.
No uses or handling facts are invented; fill them from IFUs or teaching material.

## Roboflow Universe sets (2026-11-12)

Downloaded with the team's free API key (kept in git-ignored `.env`), checked by eye
(`data/previews/rf_*.jpg`) before use, imported by `training/import_roboflow.py`.

| Set | Licence | Photos | Verdict |
|---|---|---|---|
| [Suturing Kit Tools](https://universe.roboflow.com/practicum-ii-iii/suturing-kit-tools-final-2/dataset/2) (practicum-ii-iii) | CC BY 4.0 | 1,037, boxes | Used: Kelly, mosquito, Mayo-Hegar, No.3/No.4 handles, dissecting forceps. One full-frame bad box and unlabelled instruments seen -> filtered |
| [surgical-subset](https://universe.roboflow.com/surgical-instruments-ryzjp/surgical-subset/dataset/10) (surgical-instruments-ryzjp) | CC BY 4.0 | 450 (170 unique), outlines | Used: Adson, towel clamp, Mayo-Hegar, Pean. Augmented copies collapsed to one per photo |
| [Surgical Tools](https://universe.roboflow.com/st-lab/surgical-tools-yotlv/dataset/2) (st-lab) | MIT | 1,193 (502 unique), boxes | Used: Babcock, Mayo/Metzenbaum/dressing scissors, needle holders, dissectors. "BP Handle" (No.3 or No.4?) and "Curved Needle holder" (pictures are curved hemostats) dropped |
| [ur5](https://universe.roboflow.com/doedsum24/ur5-tazti/dataset/4) (doedsum24) | CC BY 4.0 | 447 | Not used: rendered grey silhouettes, not photos |

### Result: public_v3 = HOSPI + dental + Roboflow (2026-11-12)

Fine-tuned `weights/public_v3.pt` from public_v2 (10 epochs, 640 px; 6,293 train photos, 52 classes).
Held-out test photos, "named correctly" = found (mask overlap >= 0.5) with the right name:

| Test set | public_v2 (old) | public_v3 (new) |
|---|---|---|
| Old test (HOSPI + dental, 1,115 instruments) | 95.1% | **95.1%** (no loss) |
| Roboflow test, instruments both models know (38) | 4 / 38 | **37 / 38** |
| Roboflow test, all 23 classes (140) | 2.9% | **83.6%** |
| Merged test with look-alike classifier (1,207 detected) | - | 97.7% -> **98.8%** with `fine_cls_v3.pt` (14 fixed, 0 broken) |

The old model failed on photos unlike its training photos: more varied photos matter more than more
epochs. The old classifier (`fine_cls.pt`) made things slightly worse on the new photos (97.5%), so it
was retrained on public_v3 crops (`fine_cls_v3.pt`), and the new classes were added to their families in
`config/lookalike_groups.yaml` (the classifier may only rename within a family). Mosquito vs Kelly: 2 -> 0
mix-ups; toothed vs non-toothed dissecting forceps: 4 -> 2 of 15, the main remaining weakness.
