#!/bin/zsh
# Records the paper cut-outs so the detector can be trained on them.
# Run from the project folder with the venv active:   zsh tools/record_paper_kit.sh [camera_index]
# Keep the camera and the mat still for the whole run. Press Q in the preview window to end a clip early.
CAM=${1:-1}
LIGHT=${LIGHT:-desk}
SECS=${SECS:-90}

rec() { python -m training.capture --camera $CAM --lighting $LIGHT "$@" }

echo "\n=== 1/3  EMPTY MAT: clear the mat, hands away. Press Enter to start (10 s)."; read
rec --kind empty --seconds 10

for cls in towel_clip needle_holder kelly_hemostat mosquito_hemostat mayo_scissors metzenbaum_scissors \
           adson_forceps scalpel_handle_3 army_navy_retractor \
           minnesota_retractor periosteal_elevator dental_mirror explorer crile_hemostat seldin_retractor; do
  echo "\n=== 2/3  $cls  ($SECS s)"
  echo "    Put ALL your $cls cut-outs on the mat (not touching). Every few seconds: move / rotate them,"
  echo "    slide one partly off the mat; for the last ~30 s pick one up and hold it over the mat in your hand."
  echo "    Press Enter to start (or type s + Enter to skip)."; read ans
  [[ $ans == s ]] && continue
  rec --kind single --cls $cls --seconds $SECS
done

echo "\n=== 3/3  MIXED: lay out the Basic tray with mistakes, move tools around, pick them up (3 min)."
echo "    Press Enter to start."; read
rec --kind mixed --tray basic_general_surgery --seconds 180

echo "\nDone. Tell Claude 'recordings done' - it will label, train and switch the app to the new model."
