# Kickoff checklist for a new season (e.g. 2027)

First check the field rules and official data. If pieces go into individual scoring locations,
start with the [placement playbook, failure log and tests](PLACEMENT_PLAYBOOK.md).
Use its placement events for robot credit. Keep the aggregate split below for categories with counts only.

Day 1, after the game reveal:
1. Copy `configs/fields/2026.yaml` to `configs/fields/2027.yaml` and fill in:
   - field `length` and `width`, `auto_len` and `teleop_len` (seconds on the match clock)
   - `landmarks`: floor points that are easy to click in a broadcast (corners, center line ends, element bases)
   - `zones` (rectangles in meters) and `elements` (scoring locations with a `center` and a `size` or `radius`)
   - `game_pieces` HSV color ranges (check them on a frame with `scripts/grid.py`)
2. Copy `autoscout/games/template_new_season.py` to `autoscout/games/<game>2027.py`. Set `year = 2027` and add the
   import to `games/__init__.py`. With the plugin and the field file in place, the bridge, the API and the dashboard
   accept the new season's events by themselves (`autoscout/seasons.py`).
3. Implement `analyze(ctx)` with the shared recipe:
   - **Official totals:** read them from `ctx.match.breakdown`. Look at one TBA match JSON to learn the field names.
   - **Evidence:**
     - airborne pieces: `ctx.launches[piece]`, attributed with `self.attribute_launch`
     - robot positions near elements: `ctx.tracks` and `self.field.dist_to_element`
     - jumps in the live score: `ctx.timeline.deltas(alliance)`, where the point value identifies the action
   - **Split:** `self.proportional_split(official_total, evidence_weights, fallback_weights)`
   - **Per-station results** (climbs and the like) are exact. Also use them in `identity_evidence` to tell robots apart.
4. Add `metric_defs` for the dashboard columns.
5. If the season has raised calibration points like 2026's hub tops, allow them in `bridge.field_points`.
   Add the season to `METRICS` in `autoscout/evaluation.py` to get accuracy against OPR.
6. Update the scouting app's Auto-Scout tab (`3256-apps/scouting`), which still draws 2026:
   - `src/dash/autoScoutGeometry.ts`: field size, landmark positions and the outline drawn over the picture.
     Landmark names must match `configs/fields/<year>.yaml`.
   - `src/dash/AutoScoutCalibration.tsx`: the points a lead taps, and which two settle the camera's side.
   - `src/dash/autoScoutStats.ts`, `autoScoutClient.ts`, `AutoScoutTab.tsx`, `AutoScoutCards.tsx`: the stat names shown
     (2026 reads `fuel_scored`, `fuel_scored_auto`, `fuel_scored_teleop`, `fuel_fed`).
7. Update the bridge computer: see `docs/SCOUTING_APP_INTEGRATION.md`.

Week 0 / week 1:
8. Calibrate one event (`autoscout calibrate <match>`, then the dashboard's Calibrate page).
9. Label about 150 frames of robots (dashboard → Label robots), then run `autoscout train-robots`. Robot appearance
   carries over between seasons, so start from the previous season's `autoscout-robots.pt` (`--base`).
10. Run a few matches with `--debug-video` and check that launches and robot boxes look right.
11. Check `autoscout report <event>`: the overlay score must match the official scores, and identity confidence
   should be high.

## If the game is pick and place

What 2025 taught, measured in `docs/2025_BENCHMARK.md`. Build the plugin around these from the start;
the 2025 plugin grew them late, on top of older logic that did worse.

- **Label every scoring spot for free from the official end states, and time pieces by their spot.**
  This was the single biggest gain of 2025 (coral 89.0% to 93.2%, L2-L4 91.2% to 95.9%; 88.4% to 94.6%
  on matches never used for tuning), and it needs
  no hand labels for occupancy. Check that the rules guarantee initially empty, single-fill spots
  and that FMS publishes the occupied spots at the end of AUTO and the match, as in 2025.
  Project each spot into each fixed camera (3D cameras from AprilTags), cut a small patch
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
    still weakest (L1 about 80%). What helped there: a piece seen landing on a counted-only location at
    the moment a mapped location beside it fills is the mapped one's piece; and a piece is often first
    seen only when its robot backs away, so credit the last robot that stood there, not who is there now.
  - Run the classifier on every spot, not only those the breakdown lists. In 2025 that alone read the whole REEF with no
    official data (98% found, 97% right on held-out matches; detector boxes managed 72% and 84%), and 20 matches of
    labels were enough for 96%. It is a check on the official map too, which people enter and sometimes get wrong.
  - Do not assume one piece per visit to the scoring element. On 2025 the best robots placed two coral
    3 to 4 s apart without leaving the REEF area, and a rule built on that cost 6 points.
- **Two cameras rarely agree on when a spot filled.** Something hides the spot in one of them. Take a candidate time from
  each view's own step and from the piece's resting box, and let a robot standing at the spot choose between them. A
  view that never saw the step says nothing; do not average it in.
- **Two actions worth the same points look alike on the score.** 2025's LEAVE and AUTO L1 are both 3. Let a piece seen
  landing claim any score of that value in AUTO, but only there: doing the same in TELEOP made L1 worse.
- **Tried, no gain:** crediting a piece to the robot last seen carrying it (50 of 156 right).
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
- **Grade on a sim that looks like the stream, set up like a new event.** December 2026: the same
  detectors on the sim's broadcast-studio render (stream camera layout, lens, blur, H.264) went from
  80-88% coral to 89-95% and from 62-66% to 70-72% of moments on the right robot, so most of the old
  gap was the old render's look. With the position and box-size fixes below, the right robot including
  coasting is 91-95% of the match and coral credit 87-92% (two matches: a play or two either way). `scripts/sim/broadcastcap.mjs` films it; `calibrate2025.py` calibrates
  it from the picture as a new event is (AprilTags plus clicked tag centres: only 2-4 decode per
  camera, as at 2025casj); `event2025.sh` processes and grades. Render from a frozen copy of the sim:
  an edit to the sim reloads the page and kills the capture.
- **Measure where the robot is, not where its box ends.** A box's bottom edge is the robot's near
  bumper, so its floor point sits short of the robot toward the camera. How far depends on the floor
  calibration (0.40 m on an AprilTag-only calibration, 0.15 m on 2025casj's hand-placed one), so
  measure it per event, where the official record pins a robot down: the robot at a scoring location
  when FMS says its piece landed (`scripts/fit_foot_depth.py`, `tracker.foot_depth`). On the sim that
  found the same 0.40 m the ground truth gives, and the median position error fell from 0.41 m to 0.12 m.
  Measure it before anything else is fitted to wide-shot positions: the close-up cameras' floor maps are
  fitted to them, and a map made before the change puts every close-up bumper read 0.4 m off its robot
  (`tracker.at_event_depth` moves saved positions to the current depth; `event2025.sh` has the order).
- **A box too big to be one robot is not one.** A low-confidence detector box round the refs,
  volunteers and scoring table at the near rail, cut off by the bottom of the view, got a team number
  (2/3 of the sim's wrongly placed positions). The 3D camera says how big a robot can look where a box
  stands (`tracker._robot_sized`); on 103,357 real 2025casj boxes none were 1.5x that, and two real
  matches reprocessed with the check came out identical.
- **Check a fixed camera's lens before trusting its 3D.** The REEF close-ups are action cameras with a
  strong barrel lens. Solved as pinholes they fit the tags to 1.7 px yet sit 1.6 m low, so anything
  well off the tags (coral height, robots at the panel edges) maps wrong. Fit the lens (k1, k2) for
  close-ups, or keep to what sits near the tags. On the sim, bumper reads placed through these
  close-ups' floor maps put more track on the wrong robot (2.2-3.3% of observations without them,
  3.9-4.2% with them).
- **Close-ups that never move: solve them once, together, and place robots on the wide shot's own map.**
  `scripts/calibrate_fixed_closeups.py EVENT` finds the AprilTags in frames of several matches, checks that the
  cameras hold still, and solves cameras of one make with a shared lens (one panel alone shows too few tags to
  fix its own). If the wide shot's floor map was clicked by hand, keep the close-ups on that map
  (`fusion.SolvedView`), even where it is wrong. The two views must agree, or one robot is tracked as two.
- **Grade tracking the way it is used, and find out which stage failed.** Count positions the tracker
  coasted through (right place, robot hidden) as well as seen ones: on the sim that is 91-95% of the
  match on the right robot, not 70%. Then split the misses by stage against the truth: no detection,
  a detection that is not a robot, a track piece that jumped robots, or a clean piece the labeller gave
  the wrong team. On the 2025 sim after the fixes above, nearly all of what is left is the last kind,
  between robots of one alliance 1-2 m apart.
- **Let one robot's track pieces overlap a little.** When the detector hands a robot from one box to
  the next, the two pieces can overlap by 0.2-0.4 s. With only 0.15 s allowed, the labeller could not
  give both pieces to the same robot. In one sim match that left 7338's path under 6833's label for
  4 s, even though 7338's bumper had been read clearly. At 0.35 s (`tracker.OVERLAP_TOL`) the sim's
  wrong labels fell from 4.2% to 2.5% of observations. Relabelling all 62 real 2025casj matches changed
  124 pieces in 25 matches and left every benchmark number the same.
- **When a fix makes accuracy drop, hold everything else fixed and find the step that moved.** The
  position fix above cost the sim 2-4 points of coral credit. Reanalyzing the same track labels with
  and without the position shift pinned it on a later step that re-decides identity per slot from
  close-up bumper reads, using the rule "the robot nearest the REEF is the one read". A robot hidden
  behind the REEF hands its reads to a teammate in view. That step was barely holding before (15.8
  against 18.6 for the wrong answer), and moving positions 0.4 m flipped two robots for a whole match.
  It now only times short swaps and can no longer overturn the tracker's labels, which used the same
  reads one track piece at a time. Real 2025casj stayed identical (it never overturned them there).
  Turning the step off entirely cost real matches about 2 plays, so it stays for short swaps. The
  general rule: a late, coarse step must not override an earlier step that saw more.
- **Grade credit per play as well as per team.** The sim grade compares per-team totals at each
  level, so a coral given to the wrong robot still counts as right if that robot scored another at
  that level. One "lost" coral was such a lucky call in the older run. Look at the plays that changed
  before believing a 1-2 coral difference.
- **Build the benchmark in week 1.** `scripts/bench2025.py` is the pattern: read the scoring
  locations with the score hidden and compare with FMS; use scout sheets only in cells where the
  scouts' sum equals the FMS count. Without it, constants get tuned to noise.
- **A new detector needs a fresh end-to-end run of last season before it ships.** December 2026: the
  YOLO26-L detector was judged on 2026 hand-tracked matches and only two 2025 matches. On 2025 it often
  boxes a robot's tall side (an elevator panel) as well as the whole robot; the tracker, written around
  the old detector, saw two robots 0.3 m apart, cut both tracks every frame, and a robot scoring at the
  REEF vanished for 17 s (2025casj qm58). The benchmark on saved results could not see it: it re-scores
  tracks saved before the change. Rule: anything that changes what the video pass produces gets a fresh
  run on a fixed set of last season's matches, with and without the change, compared play by play.
  The fix (`drop_part_boxes`): a thin box standing on the same floor line as a robot's box, mostly
  inside it, is part of that robot. 20 casj matches processed fresh: coral 91.8% (saved) -> 93.3%.
- **Filling a track's gaps from leftover boxes must obey the floor.** `RobotTracker.recover` once moved
  a robot 3 m through the REEF onto faint boxes 0.7 m from a teammate, and that teammate's coral went
  to it (2025casj qm2). A leftover box within a robot's width (0.9 m) of another tracked robot is that
  robot's, and a step that crosses a solid element is as long as the way round it.
- **Set up each new event fully before trusting its credit.** Einstein 2025 first ran with only the
  wide camera: no close-up REEF cameras means no branch-level credit, and every coral fell to whoever
  lingered at the REEF. Checklist: wide camera from tags (place the unread far tags by hand); each
  close-up camera, where only far tags are readable include REEF tags placed by hand (two far tags
  cannot tell a far long lens from a near wide one: the first Einstein solve put a BARGE-mounted
  camera 13 m away); run the branch classifier (casj's model read Einstein's end state 71/72 right).
- **Audit every scored piece, not just the ones scouts confirm.** For each L2-L4 coral: was its branch
  seen filling, and was exactly one robot at that branch then? On 20 casj matches 88% were clean; on
  Einstein F1 (fast cycling) only 64%. The biggest gap was robots scoring on the far side of the REEF:
  hidden from the wide shot, they had no box, so "who stood at the branch" found nobody and the coral
  went to a robot in view. The tracker already holds a hidden robot where it vanished; that held
  position now counts at the branch, but only when no robot is seen there (a seen robot outranks an
  assumed one: letting them compete cost casj 0.8%). A coral first seen after its robot backed away
  goes to the last robot at that branch up to 4 s earlier. Einstein clean 64% -> 81%; casj unchanged.
- **Protect fast cycles.** The combined 2025 version uses a soft spacing preference for ambiguous
  actions. A clear branch observation overrides it. The new season template places no limit on
  consecutive scores by the same robot. See the [combined benchmark](2025_BENCHMARK.md#2025-branch-attribution-comparison-december-12).
- **Credit a shot to the robot that let go of the piece, not to whoever stood closest.** Einstein 2025
  F1: three blue robots each raised an algae at the BARGE and shot within 0.6 s; the three NET scores
  posted 1-3 s later (people tap them in, sometimes two at once) and proximity gave all three to one
  robot. The old launch detector (new pixels minus the last frame) missed most NET flights: a big
  ball near the camera moves less than its own width per frame, so its pixels cancel out. What works
  (`vision/held_pieces.py`): sample round pieces of the piece's colour at the robot rate, drop
  scenery (teal that stays put 5 s: the crowd's shirts, pieces on the REEF, pieces already in the
  NET, and anything inside the goal's 3D box), give each blob to the one robot whose 3D vertical
  line it sits on at the right size for that robot's depth (pieces and robots pair one to one: a
  robot controls one piece), and call a robot empty only when nothing at all sits on its line, so an
  unsure frame is never read as a release. A release is the last sighting holding a piece up (>= 1
  m) before being seen without it; NET posts pair one to one with releases beside the BARGE.
  Einstein: 17 of 18 NET posts paired with a release, the first volley one each; casj NET agreement
  with scouts 66% -> 69%, no alliance worse. Lessons for a 2027 shooting game: a held piece is easy
  to see and robots are tracked, so possession is cheap evidence; the crowd and pieces at rest must
  be scenery; never turn "can't tell" into "empty".
- **Know every way a goal can be scored, and who can't have done it.** Half of casj's NET points (37 of
  70 by scout sheets) were human players throwing the algae the other alliance put in its PROCESSOR,
  and every one was credited to a robot. The rule caps it: a human player throws at most what the
  opponent processed, each after the PROCESSOR post that supplied it. Up to that many NET posts per
  alliance, those no robot was seen shooting first, are the human player's and come off the robots.
  casj robot NET counts vs scouts: absolute error 50 (proximity) -> 46 (releases) -> 19 (and human
  player). Read the manual for non-robot scorers (human players, auto-dispensed pieces) before
  splitting any official count among robots.
- **Follow a big piece to its goal; do not ask who was near when the score posted.** Scores post 1-14 s late.
  `vision/piece_paths.py` knows nothing of 2025: give it the goals and human player places as 3D boxes and it
  says which pieces went in and who had each. What mattered: split touching pieces into discs (a pile in a goal
  is one blob), count how steadily a piece stays above a robot's floor spot (one flying past does not), let a
  path that rests in a goal never go on as another, and pair a score only with a piece that went in before it.
- **Hand-check scores before looking at your own credit**, freeze the code, and look at the held-out half once.
  Scout sheets were too few and too rough to tell 90% from 95%.
