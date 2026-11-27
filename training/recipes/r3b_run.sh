#!/bin/zsh
# Round 3b: polish v6h on paper_v6 with 30% hard pictures (4 epochs), then compare everything. Done before ~8 am.
cd ~/rubik_solver_AR_surgical
N=<scratch>/night2; R=<scratch>/round3b; PY=.venv/bin/python
echo "== $(date) make paper_v6m"; $PY $R/make_hard_v6m.py
echo "== $(date) train paper_v6m from paper_v6h (4 epochs)"
$PY -m training.train_yolo --data paper_v6m --model weights/paper_v6h.pt --epochs 4 --imgsz 1024 --batch 4 --no-app > data/train_paper_v6m.log 2>&1
tail -c 3000 data/train_paper_v6m.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -4
echo "== $(date) compare"; ROBUST_DIR=$N/robust $PY -u $N/score.py weights/paper_v4.pt weights/paper_v5h.pt weights/paper_v6h.pt weights/paper_v6m.pt weights/soup_*.pt 2>&1 | grep -E "weights/|overall|APP NOW|mAP50 shown|rror"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
