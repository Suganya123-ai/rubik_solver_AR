#!/bin/zsh
# Round 4 (night 24-25 Nov): hand-held / overlapping-tool data, two candidates, blends, strict selection.
cd ~/rubik_solver_AR_surgical
S=<scratch>
R=$S/round4; PY=.venv/bin/python
echo "== $(date) make paper_v7 + held_test"
$PY $R/make_v7.py 2>&1 | grep -v -E "^W0000|^I0000|INFO|absl|inference_feedback"
echo "== $(date) train paper_v7a from the current model (soup_v4_v6m_07), 4 epochs"
$PY -m training.train_yolo --data paper_v7 --name paper_v7a --model weights/soup_v4_v6m_07.pt --epochs 4 --imgsz 1024 --batch 4 --no-app > data/train_paper_v7a.log 2>&1
LC_ALL=C tail -c 3000 data/train_paper_v7a.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -3
if [[ $(date +%H) -lt 4 || $(date +%H) -ge 20 ]]; then
  echo "== $(date) train paper_v7b from paper_v6m, 4 epochs"
  $PY -m training.train_yolo --data paper_v7 --name paper_v7b --model weights/paper_v6m.pt --epochs 4 --imgsz 1024 --batch 4 --no-app > data/train_paper_v7b.log 2>&1
  LC_ALL=C tail -c 3000 data/train_paper_v7b.log | tr '\r' '\n' | grep -E "all |Saved|rror|completed" | tail -3
else
  echo "== $(date) too late for paper_v7b: skipped (GPU must be free in the morning)"
fi
echo "== $(date) blends"
for a in 0.6 0.7 0.8; do [[ -f weights/paper_v7a.pt ]] && $PY $S/round3b/soup.py weights/paper_v4.pt weights/paper_v7a.pt $a weights/soup_v4_v7a_${a/./}.pt; done
[[ -f weights/paper_v7a.pt ]] && $PY $S/round3b/soup.py weights/soup_v4_v6m_07.pt weights/paper_v7a.pt 0.5 weights/soup_cur_v7a_05.pt
if [[ -f weights/paper_v7b.pt ]]; then
  $PY $S/round3b/soup.py weights/paper_v4.pt weights/paper_v7b.pt 0.7 weights/soup_v4_v7b_07.pt
  $PY $S/round3b/soup.py weights/soup_v4_v6m_07.pt weights/paper_v7b.pt 0.5 weights/soup_cur_v7b_05.pt
fi
echo "== $(date) compare (rule in score4.py)"
ROBUST_DIR=$S/night2/robust $PY -u $R/score4.py weights/paper_v7a.pt weights/paper_v7b.pt weights/soup_v4_v7a_06.pt weights/soup_v4_v7a_07.pt weights/soup_v4_v7a_08.pt weights/soup_cur_v7a_05.pt weights/soup_v4_v7b_07.pt weights/soup_cur_v7b_05.pt 2>&1 | grep -E "weights/|baseline|overall|APP |rror"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
