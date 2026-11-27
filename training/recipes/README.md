# Training recipes: the exact scripts behind each model round

These are the one-off scripts that labelled the paper-kit recordings and built, trained and picked every model
from `paper_v4` to the one the app uses now (`weights/soup_v4_v7a_08.pt`), 22–25 Nov 2026. They were run from a
temporary folder, shown as `<scratch>` in the `.sh` chains. They are kept **as they were run**, for the record and
so a round can be repeated. They are not maintained like the rest of `training/`:

- Run them from the project folder with the venv active: `python training/recipes/<file>.py`.
- Dataset and session names are written at the top of each script (`SRC`, `DST`, `SESS`, …). Change them to reuse a script.
- The `.sh` chains call scripts by their old `<scratch>/…` paths. Read them as a log of what ran in what order.

**For new work, use the maintained versions:**

| Old one-off scripts | Use now |
|---|---|
| `r1_pick_best.py`, `r2_score.py`, `r3b_score_only.py`, `r4_score.py` | `python -m training.select_model` (the same rule as `r4_score.py`, plus an optional prints test set) |
| `<scratch>/round3b/soup.py` | `python -m training.soup` |
| `r1_prep_v4.py`, `r2_prep_v6.py`, `r2_make_hard_*.py`, `r3b_make_hard_v6m.py` | `python -m training.prepare_round` |
| `r2_make_fresh_testset.py` | `python -m training.make_test_set --sessions … --status test` |

## What each round did

| Round (date) | Scripts | What they did | Result |
|---|---|---|---|
| Paper clips labelled (22–23 Nov) | `mixed_placements_23nov.py`, `mixed_label_23nov.py` (and `_24nov` for the 24 Nov clip) | Label a mixed-tray session from **where tools were put down**. Detections are grouped into placements (same spot and size), each placement is shown once as a top-down crop to be named by hand, and every frame is labelled from those names. A frame is kept only if every tool in it is named. Run with `SESSION=<session name>`. | 44 + 68 reviewed mixed frames → `paper_v2`, `paper_v3` |
| Round 1 (night of 23 Nov) | `r1_relabel_single.py`, `r1_prep_v4.py`, `r1_pick_best.py`, `r1_run.sh` | Add outlines the newest model finds in the single-tool clips, labelled with the clip's class (one type per clip, so the name is certain). Keep `paper_v3`'s validation frames out of training. Use real mixed frames 8×. | `paper_v4` |
| Round 2 (24 Nov) | `r2_label_new_single.py`, `r2_clean_single.py`, `r2_make_fresh_testset.py`, `r2_make_hard_v5h.py`, `r2_prep_v6.py`, `r2_make_hard_v6h.py`, `r2_robust_sets.py`, `r2_score.py`, `r2_run.sh` | Label the 24 Nov single clips: model outlines plus a difference against the empty mat, warped by the mat's homography so a moved camera still lines up. Remove static clutter and outlines too long for the tool. Turn the last 40% of the 24 Nov mixed clip into `fresh_test`. Train on 50% hard (`v5h`), then on new clips plus hard (`v6h`). `r2_score.py` builds the degraded test sets in `data/datasets/robust/`. | Hard-case models very robust (fresh_motion 0.49 → 0.995) but slightly worse on clean frames |
| Round 3 (planned, not run) | `r3_*` | Replaced by 3b before it ran. | – |
| Round 3b (morning of 24 Nov) | `r3b_make_hard_v6m.py`, `r3b_score_only.py`, `r3b_lengths.py`, `r3b_run.sh`, `r3b_after.sh` | Polish round: 30% hard (`v6m`), then weight-averaged "soups" with `paper_v4`. `r3b_lengths.py` checks outline quality without model-drawn references: the measured length of each tool against its printed length (median error about 2.5 mm). | `soup_v4_v6m_07.pt` |
| Round 4 (night of 24–25 Nov) | `r4_make_v7.py`, `r4_score.py`, `r4_run.sh` | 1,600 synthetic scenes of tools in **real hands**, cut out of the recordings with MediaPipe, plus overlapping tools. `held_test` holds 200 such scenes built only from material that training never saw. Two candidates (`v7a` from the current model, `v7b` from `v6m`), blends, and the rule written down before the results. | **`soup_v4_v7a_08.pt`** = 0.2 × `paper_v4` + 0.8 × `paper_v7a` (the app's model) |

Every round's console output is in `data/overnight*.log` and `data/train_*.log`. The numbers are also in
`docs/PROJECT_HISTORY.md` §9.

**Note on `r4_make_v7.py`:** it identifies real (not synthetic) training pictures as the *symbolic links* in
`paper_v6m`. A copy made by `tools/pack_handover.sh` holds real files instead, so to rerun it on another
machine, change that test (the `os.path.islink(p)` line in `main()`) to "name does not start with `synth`".
