#!/usr/bin/env bash
# Grade the scouter on broadcast-studio renders (scripts/sim/broadcastcap.mjs) set up as a new real event:
# calibrate from the picture (scripts/sim/calibrate2025.py, AprilTags plus clicked tag centres), process every
# match, then the event's second pass (close-up homographies from the processed matches, REEF model fit,
# foot depth, reanalyze), and grade both passes.
#   usage (from a checkout, AUTOSCOUT_DATA and TBA_API_KEY set):
#     bash scripts/sim/event2025.sh EVENT OUT_DIR SIM_DIR... -- [calibrate2025.py clicks]
#   The first SIM_DIR is the calibration match. EVENT's files go to configs/events/ (keep them out of git).
#   The sim draws its AprilTags turned 180 degrees from the real field (2026-12-12): pass --tag-flip after --.
#   Grades: SIM_DIR/out/grade_<name>.json (first pass) and SIM_DIR/out2/grade_<name>.json (second pass).
set -e
ev="$1"; out="$2"; shift 2
sims=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do sims+=("$1"); shift; done
[ "$1" = "--" ] && shift
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python}"
"$py" "$here/calibrate2025.py" "${sims[0]}" "$ev" --write "$@"
mkdir -p "$out/results"
for d in "${sims[@]}"; do
  echo "== process $(basename "$d")"
  SIM_EVENT="$ev" "$py" -u "$here/match2025.py" "$d" "$d/out" 2>&1 | grep -v "NMS time limit"
  cp "$d/out/results/${ev}_qm9${d: -2}"*.json "$out/results/"
done
echo "== second pass: first, how far floor points sit short of the robots, from FMS-timed placements"
"$py" "$here/../fit_foot_depth.py" "$ev" --results "$out/results" --write || echo "(too few placements: foot depth stays 0)"
# the close-ups are fitted to wide-shot positions at that depth, so it goes first
echo "== second pass: close-up homographies and REEF model from the processed matches"
"$py" - "$ev" "$out/results" <<'EOF'
import sys, json
from pathlib import Path
from autoscout import pipeline
ev, res = sys.argv[1], Path(sys.argv[2])
pipeline.RESULTS_DIR = res
for view, v in pipeline.calibrate_closeups(ev).items():
    print(f"{view}: {v['inliers']}/{v['pairs']} robot sightings agree with the wide shot, median error {v['err_m']} m")
sys.argv = ["fit_reef_model.py", ev]
import runpy
runpy.run_path("scripts/fit_reef_model.py", run_name="__main__")
EOF
for d in "${sims[@]}"; do
  mkdir -p "$d/out2"; cp -r "$d/out/results" "$d/out/appearance" "$d/out2/" 2>/dev/null || true
  SIM_EVENT="$ev" "$py" -u "$here/match2025.py" "$d" "$d/out2" --reanalyze 2>&1 | grep -v "NMS time limit"
done
