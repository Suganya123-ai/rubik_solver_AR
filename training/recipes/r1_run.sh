#!/bin/zsh
# Overnight: wait for paper_v3, add data, train paper_v4, pick the best model. Log: data/overnight.log
cd ~/rubik_solver_AR_surgical
O=<scratch>/overnight
PY=.venv/bin/python
echo "== $(date) waiting for paper_v3"
while pgrep -f "train_yolo --data paper_v3" >/dev/null; do sleep 60; done
START=weights/paper_v3.pt; [[ -f $START ]] || START=weights/paper_v2.pt
echo "== $(date) start weights: $START"
echo "== relabel single clips"; $PY -u $O/relabel_single.py $START 2>&1 | grep -v Warning
echo "== $(date) build paper_v4"; $PY -m training.build_dataset --name paper_v4 --synthetic 3000 2>&1 | grep -E "^images|Saved|rror"
$PY $O/prep_v4.py
echo "== $(date) train paper_v4 (8 epochs)"
$PY -m training.train_yolo --data paper_v4 --model $START --epochs 8 --imgsz 1024 --batch 4 > data/train_paper_v4.log 2>&1
tail -c 3000 data/train_paper_v4.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -5
echo "== $(date) pick best"; $PY -u $O/pick_best.py 2>&1 | grep -E "weights/|APP NOW"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
