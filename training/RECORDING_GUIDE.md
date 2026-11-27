# Recording day: from instruments to a trained model

Goal: about 1,000–1,500 reviewed real frames covering every instrument, plus a held-out test set.
Budget: about 1 hour of recording, 2–3 hours of review, then train overnight.

Tip: during real work, the app itself can record (Setup tab → consent → "Record this session"); those
sessions land in `data/captures/` and go through the same steps below.

## 0. Setup (once)

0. **Measure your instruments** (ruler, tip to end of the rings/handle) and put the lengths in
   `config/instruments/<id>.yaml` (`length_mm`). The size check separates Kelly from mosquito with them.

1. Print the mat: `python -m training.make_mat --tray basic_general_surgery` (and `oral_surgery`).
   Print at **100% / actual size**, tape the sheets together, and lay the mat flat. Matte paper is best.
2. Mount the webcam **overhead, looking straight down**, high enough to see the whole mat plus a
   hand-width around it. Don't move it during a lighting block.
3. Light: diffuse and even (LED panel or ring light with a diffuser, angled away from the lens).
   Avoid direct sun and hard spotlights: steel throws glare.
4. Start the app (`python main.py --camera 1`) and **Calibrate** (click the 4 mat corners). Recordings
   store this calibration, which gives real sizes in mm.

All commands run from the project folder with the venv active. Add `--camera 1` (or whichever index)
if your overhead camera isn't camera 0.

## 1. Training recordings (per lighting block)

Do this block twice, with two different lightings (for example `--lighting desk` and `--lighting ring`).

| Step | Command | How long | What to do |
|---|---|---|---|
| Empty mat | `python -m training.capture --kind empty --lighting desk` | 10 s, automatic | Nothing on the mat, no hands |
| Each instrument type | `python -m training.capture --kind single --cls kelly_hemostat --lighting desk` | ~2 min each | See below |
| Mixed trays | `python -m training.capture --kind mixed --tray basic_general_surgery --lighting desk` | ~5 min per tray | See below |

**Single-type recordings** (13 types, run `python -m training.capture --help` for the ids):
- Only that one type on the mat: all your copies of it (1–4), **not touching each other**.
- Every 3–4 seconds change something: move, rotate, flip it over, open/close the ratchet, put one
  partly off the mat. Include both sides of hinged instruments.
- Keep hands out of the picture where you can (the recorder only saves frames that changed).
- Adson: record **toothed and non-toothed** as separate sessions *only if* you want the model to tell them
  apart (add an instrument file for each first); otherwise both under `adson_forceps`.

**Picked-up instruments:** also record each type *in hand*: picked up, carried across, held tilted over
the mat, partly hidden by fingers. Otherwise the model only knows instruments lying flat and loses them
the moment they're lifted.

**Mixed recordings:** the real thing. Lay out a tray, make mistakes on purpose (wrong zones, rotated),
overlap tools, reach in with your hands, take tools out and put them back. These teach the model the
hard cases. Their labels need a class for each outline during review (numbers 1–9).

## 2. Test recording (held out, never trained on)

On **another day or with lighting you didn't train with**, record 2–3 minutes of realistic trays:

```
python -m training.capture --kind empty --lighting window
python -m training.capture --kind test --tray basic_general_surgery --lighting window
python -m training.capture --kind test --tray oral_surgery --lighting window
```

This is the only honest accuracy number. Never train on it.

## 3. Auto-label and review

```
python -m training.autolabel        # proposes outlines for every new session
python -m training.review           # check and fix
```

Mixed and test recordings are proposed by the zero-shot instrument finder (YOLOE + MobileSAM), so outlines
are usually right and only need a name. In the review tool: **Space** accepts and moves on. Click an outline and press **1–9** to change its
class. **Delete** removes a bad outline. **B**, then drag a box, adds a missed one.
For single-type sessions, look through ~30 frames; if they're all right, **Accept ALL remaining**.
Mixed and test sessions: review every frame.

Two instruments touching become one outline: delete it and add each with **B**.

## 4. Build, train, evaluate

```
python -m training.build_dataset --name v1 --synthetic 2000
python -m training.train_yolo --data v1 --model weights/public.pt   # start from the public pre-training
# (no weights/public.pt yet? leave out --model; see PUBLIC_DATA.md)
python -m training.eval --weights weights/v1.pt --data v1
python main.py --camera 1                            # the app now uses weights/best.pt
```

Read `runs/eval/v1/report.md`: per-instrument precision/recall and which look-alikes get confused.

## 5. Round 2 (fix the weak spots)

1. Record more of whatever the report shows as weak (usually the look-alike pairs).
2. Let v1 pre-label the new mixed sessions: `python -m training.autolabel --model weights/v1.pt`.
   Review is now mostly checking the model's guesses.
3. `build_dataset --name v2`, then fine-tune: `train_yolo --data v2 --model weights/v1.pt --epochs 40`.
