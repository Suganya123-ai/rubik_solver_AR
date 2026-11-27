#!/bin/zsh
# Round 3 (after night 2): relabel all single clips with the best model, retrain paper_v7h, compare all. Stops by ~9 am.
cd ~/rubik_solver_AR_surgical
R=<scratch>/round3
N=<scratch>/night2
PY=.venv/bin/python
echo "== $(date) waiting for night 2"
until grep -q DONE data/overnight2.log || ! pgrep -f night2/run.sh >/dev/null; do sleep 60; done
BEST=$(grep -E "^  weights:" config/settings.yaml | awk '{print $2}')
echo "== $(date) best so far: $BEST"
# time check: 4 passes take ~2.3 h; skip if it would run past ~9:30 am
H=$(date +%H); if (( 10#$H >= 7 && 10#$H < 20 )); then echo "== too late to train again; stopping"; echo "== $(date) DONE"; exit 0; fi
echo "== relabel single clips with $BEST"; $PY -u $R/relabel_r3.py $BEST 2>&1 | grep -v -i warn
echo "== $(date) build paper_v7"; $PY -m training.build_dataset --name paper_v7 --synthetic 3000 2>&1 | grep -E "^images|Saved|rror"
$PY $R/prep_v7.py; $PY $R/make_hard_v7.py
echo "== $(date) train paper_v7h (4 epochs)"
$PY -m training.train_yolo --data paper_v7h --model $BEST --epochs 4 --imgsz 1024 --batch 4 --no-app > data/train_paper_v7h.log 2>&1
tail -c 3000 data/train_paper_v7h.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -4
echo "== $(date) compare"; ROBUST_DIR=$N/robust $PY -u $N/score.py weights/paper_v4.pt weights/paper_v5h.pt weights/paper_v6h.pt weights/paper_v7h.pt 2>&1 | grep -E "weights/|overall|APP NOW|mAP50 shown|rror"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
