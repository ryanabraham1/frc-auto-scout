# Kickoff checklist for a new season (e.g. 2027)

Day 1, after the game reveal:
1. Copy `configs/fields/2026.yaml` to `configs/fields/2027.yaml` and fill in:
   - field `length` and `width`, `auto_len` and `teleop_len` (seconds on the match clock)
   - `landmarks`: floor points that are easy to click in a broadcast (corners, center line ends, element bases)
   - `zones` (rectangles in meters) and `elements` (scoring locations with a `center` and a `size` or `radius`)
   - `game_pieces` HSV color ranges (check them on a frame with `scripts/grid.py`)
2. Copy `autoscout/games/template_new_season.py` to `autoscout/games/<game>2027.py`. Set `year = 2027` and add the
   import to `games/__init__.py`.
3. Implement `analyze(ctx)` with the shared recipe:
   - **Official totals:** read them from `ctx.match.breakdown`. Look at one TBA match JSON to learn the field names.
   - **Evidence:**
     - airborne pieces: `ctx.launches[piece]`, attributed with `self.attribute_launch`
     - robot positions near elements: `ctx.tracks` and `self.field.dist_to_element`
     - jumps in the live score: `ctx.timeline.deltas(alliance)`, where the point value identifies the action
   - **Split:** `self.proportional_split(official_total, evidence_weights, fallback_weights)`
   - **Per-station results** (climbs and the like) are exact. Also use them in `identity_evidence` to tell robots apart.
4. Add `metric_defs` for the dashboard columns.

Week 0 / week 1:
5. Calibrate one event (`autoscout calibrate <match>`, then the dashboard's Calibrate page).
6. Label about 150 frames of robots (dashboard → Label robots), then run `autoscout train-robots`. Robot appearance
   carries over between seasons, so start from the previous season's `autoscout-robots.pt` (`--base`).
7. Run a few matches with `--debug-video` and check that launches and robot boxes look right.
8. Check `autoscout report <event>`: the overlay score must match the official scores, and identity confidence
   should be high.

## If the game is pick and place

What 2025 taught, measured in `docs/2025_BENCHMARK.md`. Build the plugin around these from the start;
the 2025 plugin grew them late, on top of older logic that did worse.

- **Label every scoring spot for free from the official end states, and time pieces by their spot.**
  This was the single biggest gain of 2025 (coral 89.0% to 93.2%, L2-L4 91.2% to 95.9%; 88.4% to 94.6%
  on matches never used for tuning), and it needs
  no hand labels. If FMS publishes which spots are filled (2025: every REEF branch at the end of AUTO and
  at the end of the match), then before AUTO every spot is empty and at those two moments every spot's
  state is known. Project each spot into each fixed camera (3D cameras from AprilTags), cut a small patch
  there, and train a full/empty CNN on those labels (`vision/spot_state.py`; the 2025 driver is
  `scripts/spot_states.py`: `samples`, `train`, `scan`). Then fit each filled spot's one empty-to-full
  step through the match. Held-out patch accuracy was 98.9 to 99.0% in both views at every level.
  - It replaces timing pieces by detector boxes, which failed where two pieces shared a box (front and
    back branch), where a piece was only boxed after the robot left, and where nothing was boxed at all.
  - It decouples *when* from *who*: before it, a branch with no clean box was often chosen partly by
    which robot stood near it, so a hidden scorer made the timing wrong too.
  - Train with folds by match and score each match with a model that never saw it
    (`train --folds 3`), or the benchmark flatters itself.
  - It pays off almost at once. 2025 learning curve (`train --first N`, scored on the 19 never-tuned
    matches; coral credit, boxes only 88.4%): 5 matches 91.9%, 10 matches 91.9%, 20 matches 93.1%,
    about 41 matches 94.6% (patch accuracy 95.0, 97.2, 98.3, 98.9%). So train it after the first
    morning of an event and again as matches come in; it needs no labelling, only the FMS breakdowns.
  - Frames where a robot covers the patch (robot boxes in the same view) are left out of training and
    down-weighted in the step fit.
  - If FMS only counts a location (2025 trough), this does not apply directly; that is where 2025 is
    still weakest (L1 about 70%).
- **Credit the piece, not the score.** Scores entered by people post up to 20 s late and in bursts.
  Find when each piece came to rest on its scoring location in the video, and credit the robot standing
  at that location's scoring spot then. Use the score's jumps only to keep the counts right.
- **Check on kickoff day what FMS publishes per location.** A per-location map (2025's `teleopReef`
  node rows) is what makes this sharp: 91% right for the mapped levels against 75% for the trough,
  which FMS only counts.
- **The pieces that carry over:** `vision/camera3d.py` (cameras from AprilTags; add
  `configs/fields/<year>_tags.json`), `vision/reef3d.rests` (pieces that come to rest, from detector
  boxes), `Reefscape2025._spot_evidence` and `_credit_spot` (robot at the spot; hidden partner),
  `scripts/refine_reef_cams.py` (refit a fixed camera to scored pieces after about 15 matches) and
  `CREDIT_SHARPEN`. They are written for the REEF; lift them into shared code when the second game
  needs them.
- **The pieces to write:** the 3D position of every scoring location and of a robot scoring there
  (`reef3d.coral_ends`, `node_pose`), a detector for the new piece (needs real match footage), and
  the point values.
- **Keep the tracker's sure reads when re-solving identity.** Name changes found on a coarse grid
  can land seconds away from the real swap; spans where a tracklet clearly read its own team
  (`read_spans`, rebuilt from saved tracklets by `tracker.saved_read_spans`) pin them (2025 qm16).
- **Make sim robots uneven before grading credit on the sim.** With every bot driving alike, an equal
  three-way split already scored 80-93%, so the grade meant nothing. `scripts/sim/simcap.mjs` now gives
  each alliance a strong, a middling and a weak driver and sometimes a breakdown (`EVEN=1` turns it off);
  `bash scripts/sim/run.sh OUT 25:31 26:14` renders and grades. December 2026, uneven: 2026 teleop FUEL
  93-95% (equal split about 80%), 2025 coral 80-88% (equal split 70-72%). The 2025 sim is held back by
  our detectors on rendered robots and coral (right robot about 65% of the time, a third of filled
  branches read), not by the credit logic; real matches remain the measure.
- **Build the benchmark in week 1.** `scripts/bench2025.py` is the pattern: read the scoring
  locations with the score hidden and compare with FMS; use scout sheets only in cells where the
  scouts' sum equals the FMS count. Without it, constants get tuned to noise.
