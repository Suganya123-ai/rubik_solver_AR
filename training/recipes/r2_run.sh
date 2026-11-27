#!/bin/zsh
# Night 2: wait for paper_v5h, build paper_v6h (new clips + hard cases), train, compare on clean/hard/fresh frames.
cd ~/rubik_solver_AR_surgical
N=<scratch>/night2
PY=.venv/bin/python
echo "== $(date) waiting for paper_v5h"
while pgrep -f "train_yolo --data paper_v5h" >/dev/null; do sleep 60; done
START=weights/paper_v5h.pt; [[ -f $START ]] || START=weights/paper_v4.pt
echo "== $(date) start weights: $START"
$PY $N/make_fresh_test.py
echo "== $(date) build paper_v6"; $PY -m training.build_dataset --name paper_v6 --synthetic 3000 2>&1 | grep -E "^images|Saved|rror"
$PY $N/prep_v6.py
$PY $N/make_hard_v6.py
echo "== $(date) train paper_v6h (6 epochs)"
$PY -m training.train_yolo --data paper_v6h --model $START --epochs 6 --imgsz 1024 --batch 4 --no-app > data/train_paper_v6h.log 2>&1
tail -c 3000 data/train_paper_v6h.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -4
echo "== $(date) compare"; ROBUST_DIR=$N/robust $PY -u $N/score.py weights/paper_v4.pt weights/paper_v5h.pt weights/paper_v6h.pt 2>&1 | grep -E "weights/|overall|APP NOW|mAP50 shown|rror"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
