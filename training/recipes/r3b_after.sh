#!/bin/zsh
# Round 3c: once paper_v6m is trained and scored, also average it with v4, then score everything once more.
cd ~/rubik_solver_AR_surgical
N=<scratch>/night2; R=<scratch>/round3b; PY=.venv/bin/python
until grep -q DONE data/overnight3.log || ! pgrep -f round3b/run.sh >/dev/null; do sleep 60; done
echo "== $(date) round 3c"
if [[ -f weights/paper_v6m.pt ]]; then
  for a in 0.5 0.7; do $PY $R/soup.py weights/paper_v4.pt weights/paper_v6m.pt $a weights/soup_v4_v6m_${a/./}.pt; done
fi
echo "== $(date) compare all"
ROBUST_DIR=$N/robust $PY -u $N/score.py weights/paper_v4.pt weights/paper_v6h.pt weights/paper_v6m.pt weights/soup_v4_v6h_05.pt weights/soup_v4_v6h_07.pt weights/soup_v4_v6m_05.pt weights/soup_v4_v6m_07.pt 2>&1 | grep -E "weights/|overall|APP NOW|mAP50 shown|rror"
echo "== lengths"; $PY $R/lengths.py $(grep -E "^  weights:" config/settings.yaml | awk '{print $2}') weights/paper_v4.pt 2>&1 | grep -E "weights/|frames"
echo "== tests"; $PY -m pytest -q 2>&1 | tail -1
echo "== $(date) DONE"
