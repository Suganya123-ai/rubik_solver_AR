# Reproducing the paper's numbers

Every number in the paper draft ("SPD Copilot: Hand-Aware Augmented-Reality Guidance for Surgical
Instrument Tray Assembly") comes from one of these commands. Run them from the project folder with the
venv active. They read recordings and datasets in `data/` (git-ignored) and never change the app's settings.

| Paper section | What | Command | Output |
|---|---|---|---|
| 8 Detection and robustness | mask/box mAP of the models on the 8 test sets, per class | `python -m training.select_model --report --per-class weights/paper_v4.pt weights/soup_v4_v6m_07.pt weights/paper_v7a.pt weights/soup_v4_v7a_08.pt --json data/paper/detector_scores.json` | `data/paper/detector_scores.json` (~10 min) |
| 8 Speed, tray overlay, guide replay | time per stage, overlay stability at 1080p and 540p, guided replay of the 24 Nov clip with and without hands | `python -m analysis.system_metrics` | `data/paper/system_metrics.json` (~5 min) |
| 4.4 Model selection | the rule that admits a new model; `--switch` applies it | `python -m training.select_model <candidates> [--switch]` | printed verdicts |
| 4.4 Weight averaging | blend two models | `python -m training.soup A.pt B.pt 0.8 out.pt` | a `.pt` file |
| 7.2 Printed instruments | build + simulated checks of the functional models | `python -m tools.make_functional_models` | `data/print_models_functional/` |
| 10 Pilot results | per-condition medians, paired differences, exact Wilcoxon | `python -m app.logging.study_report` | `data/study_results/results.md` |

Test sets (all in `data/datasets/`):

- `paper_v3` val: 129 held-back frames ("clean"; most outlines drawn by earlier models, then reviewed).
- `fresh_test`: 20 frames from the 24 Nov mixed clip, never trained on (231 instruments).
- `held_test`: 200 synthetic scenes of instruments in real hands / overlapping, from material training never saw.
- `robust/`: motion-blurred, blurred and dark copies of the clean and fresh sets.
- `prints_test` (to come): the held-out clip of the 3D-printed instruments (`tools/record_prints.sh`, step 4), made with
  `python -m training.make_test_set --data prints_v1 --out prints_test` (docs/HANDOVER.md §8). Per-instrument count:
  `python -m analysis.naming_check --data data/datasets/prints_test`.

Small differences (±0.002) between runs come from GPU (MPS) non-determinism.
