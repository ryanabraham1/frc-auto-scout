#!/usr/bin/env bash
# Render sim matches and grade the scouter on them, one command per batch.
#   usage (from a checkout, AUTOSCOUT_DATA and TBA_API_KEY set; the sim's dev server running on :5199):
#     bash scripts/sim/run.sh OUT_DIR 25:31 25:32 26:14 ...      (YEAR:SEED; seeds pick the robots and profiles)
#   EVEN=1 for robots that all drive alike. Each sim lands in OUT_DIR/sYY-SEED (video + truth.json) and its
#   grade in OUT_DIR/sYY-SEED/out/grade_sYY-SEED.json; already rendered or graded sims are skipped.
#   Seeds must be two digits (they become the fake match number qm9NN). Cameras: 2025casj and 2026cc.
set -e
out="$1"; shift
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python}"
for job in "$@"; do
  yr="${job%%:*}"; seed="${job##*:}"; d="$out/s$yr-$seed"
  case $yr in 25) season=2025-reefscape; ev=2025casj;; 26) season=2026-rebuilt; ev=2026cc;; *) echo "year must be 25 or 26"; exit 1;; esac
  [ -f "$out/cams$yr.json" ] || "$py" "$here/cameras.py" "$ev" "$out/cams$yr.json"
  if [ ! -f "$d/truth.json" ]; then
    echo "== render s$yr-$seed"
    (cd "$here" && SEED=$seed node simcap.mjs "$out/cams$yr.json" "$d" "$season" 30 | grep -v "^frame [0-9]*[1-9]00 ")
  fi
  [ -f "$d/out/grade_s$yr-$seed.json" ] && continue
  echo "== grade s$yr-$seed"
  "$py" -u "$here/match20$yr.py" "$d" "$d/out" 2>&1 | grep -v "NMS time limit"
done
