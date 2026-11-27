#!/bin/zsh
# Records the 3D-printed instruments so the detector can learn them (same steps as the paper kit, ~30 min).
# Run from the project folder with the venv active:   zsh tools/record_prints.sh [camera_index]
# Keep the camera and the mat still for the whole run (the empty-mat clip is the reference for labelling).
# Press Q in the preview window to end a clip early. Every clip is tagged "3d-print" in its session notes.
CAM=${1:-2}            # overhead camera index: the iPhone was 1 in all recordings, 2 during the 24 Nov glasses test. Check, then pass it
LIGHT=${LIGHT:-desk}
SECS=${SECS:-90}

rec() { python -m training.capture --camera $CAM --lighting $LIGHT --notes 3d-print "$@" }

echo "\n=== 1/4  EMPTY MAT: clear the mat, hands away. Press Enter to start (10 s)."; read
rec --kind empty --seconds 10

for cls in kelly_hemostat mosquito_hemostat crile_hemostat needle_holder towel_clip \
           mayo_scissors metzenbaum_scissors adson_forceps army_navy_retractor \
           minnesota_retractor scalpel_handle_3; do
  echo "\n=== 2/4  $cls  ($SECS s)"
  echo "    Put ALL your printed $cls on the mat, not touching. Hinged ones: half of them closed"
  echo "    (ratchet clicked), half open. Every few seconds move / rotate them, open or close one, slide one"
  echo "    partly off the mat; for the last ~30 s pick one up and hold it over the mat in your hand."
  echo "    Press Enter to start (or type s + Enter to skip)."; read ans
  [[ $ans == s ]] && continue
  rec --kind single --cls $cls --seconds $SECS
done

echo "\n=== 3/4  MIXED: lay out the Basic tray with the prints, with mistakes; move tools, pick them up (3 min)."
echo "    Put the Crile and the Minnesota on the mat too. Press Enter to start."; read
rec --kind mixed --tray basic_general_surgery --seconds 180

echo "\n=== 4/4  TEST (never trained on): change the light (lamp on/off, curtain), then assemble the whole"
echo "    tray once from a shuffled pile, as a participant would (2 min). Press Enter to start."; read
LIGHT=${TEST_LIGHT:-changed} rec --kind test --tray basic_general_surgery --seconds 120

echo "\nDone. Next: label, review, build, train and select - docs/HANDOVER.md section 8 has every command."
echo "The app switches to a new model only if it passes training/select_model.py (with the prints test set added)."
