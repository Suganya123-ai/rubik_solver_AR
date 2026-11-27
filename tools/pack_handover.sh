#!/bin/zsh
# Packs everything a new machine needs besides the code: the models, the recordings and their labels, the test sets
# and the printed kits. Git holds the code only (data/ and weights/ are git-ignored).
#
#   zsh tools/pack_handover.sh /Volumes/<drive>/SPD_Copilot_handover          # essentials, about 6 GB
#   zsh tools/pack_handover.sh /Volumes/<drive>/SPD_Copilot_handover --all    # the whole data/ folder too (~15 GB)
#
# Symbolic links are copied as real files, so the copy works anywhere. On the new machine, from the project folder:
#   rsync -a /Volumes/<drive>/SPD_Copilot_handover/ ./        then   python -m tools.fix_dataset_paths
# Never packed: .env (API keys) and data/captures_discarded.
set -e
cd "$(dirname "$0")/.."
DEST=${1:?usage: zsh tools/pack_handover.sh <destination folder> [--all]}
mkdir -p "$DEST/data/datasets"

copy() { [[ -e "$1" ]] && { mkdir -p "$DEST/$(dirname "$1")"; rsync -aL --exclude .DS_Store "$1" "$DEST/$(dirname "$1")/"; echo "  $1"; } || echo "  (missing: $1)"; }

echo "Models"
copy weights
echo "Recordings and labels"
copy data/captures
copy data/labels
echo "Test sets (training/select_model.py) and the round-4 training set"
for d in paper_v3 fresh_test held_test robust paper_v7; do copy data/datasets/$d; done
echo "Kits, measurements, logs"
for d in data/paper data/paper_kit data/mats data/print_models data/print_models_functional data/stl data/docs \
         data/sessions data/records data/audit data/demo data/tray_position.json; do copy $d; done
for f in data/*.log; do copy $f; done

if [[ "$2" == "--all" ]]; then
  echo "Everything else in data/ (public datasets, older round datasets)"
  rsync -aL --exclude .DS_Store --exclude captures_discarded data/ "$DEST/data/"
fi

cat > "$DEST/README.txt" <<'EOF'
SPD Copilot - data and models (not in git)

1. Get the code: git clone <repo>, git checkout surgical-tray (see docs/HANDOVER.md, section 3).
2. Copy this folder's contents INTO the project folder:   rsync -a <this folder>/ <project folder>/
3. In the project folder, with the venv active:           python -m tools.fix_dataset_paths
4. Check:   python -m analysis.naming_check   -> 227 of 231 found, all named right, 0 false alarms

weights/        all trained models; the app uses weights/soup_v4_v7a_08.pt (config/settings.yaml)
data/captures   the recordings (paper kit, 22-24 Nov 2026); data/labels = their outlines
data/datasets   test sets: paper_v3 (clean val), fresh_test, held_test, robust/*; paper_v7 = round-4 training set
data/paper      the paper's measured numbers; data/paper_kit, data/mats = printable kit; data/print_models* = STLs
data/docs       public manufacturer IFUs turned into citable passages (keep internal, do not redistribute)
EOF
echo "Done: $(du -sh "$DEST" | cut -f1) in $DEST"
