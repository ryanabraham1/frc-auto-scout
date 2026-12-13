# Pick-and-place kickoff playbook

## Decide which scoring model fits on day one

Read the rules and a real score breakdown. Draw a table of each piece, legal target, starting
state, capacity, whether pieces can leave, and the snapshots FMS provides.

- **An initially empty slot fills once and stays full.** Use the season template and the
  single-fill resolver below. The end map identifies occupied slots. An auto snapshot can
  identify phase. Neither identifies the robot or the exact time.
- **Pieces can move, be removed, stack or score repeatedly.** Log every transition with a
  distinct occurrence ID. Use a count or multi-state model and one-to-one event matching.
  A final snapshot alone cannot label the intermediate states. The single-fill resolver and
  its audit assume unique slots and are unsuitable for this case.
- **Only a total is available.** Track individual arrivals and departures, suppress double
  detections near mapped targets and report this category separately. In 2025 the trough
  reached 79.3% count agreement while mapped levels reached 97.7%.

## Wire the season adapter

1. Fit the wide and scoring cameras to the new field's AprilTags. Inspect projected target
   tips on both alliances at the start, middle and end. Refit after a camera move. Normalize
   panel crops and reject views with persistent projection error. Save the calibration revision.
2. In [the template](../autoscout/games/template_new_season.py), implement
   `occupied_targets(ctx)`. Supply one [Target](../autoscout/vision/placements.py) per occupied
   slot. Give it a stable location ID, level, phase, the piece center XYZ in metres, the
   robot's expected **floor** XY at release, and a legal window in source video seconds.
   Derive the approach from the robot's reach, not the piece's ground projection.
3. Build a season-specific scanner. Use `spot_state.spot_box` and `crop` with the new geometry.
   Adapt `branch_scan.py` and `scripts/spot_states.py` for the new camera names, levels, sample
   labels and model inputs. The 2025 scanner and its weights are REEF-specific. For calibrated
   matches the pipeline loads `data/results/<match>_spots.json` into `ctx.spot_states`. Produce
   this file before reanalysis, then integrate the new scanner into the fresh video pass.
   One record per view of a slot looks like this abbreviated example.

```json
{"times":[10.0,10.25,10.5,10.75],"spots":[
  {"alliance":"blue","location":"left","level":"high","view":"wide",
   "p":[0.01,0.03,0.95,0.98],"cover":[0,0,0.1,0]}
]}
```

4. Supply every camera on the same increasing video clock. Use probabilities and covered
   fractions from zero to one. Include clear pre-match and post-match samples. Train on
   unoccluded examples with known occupancy. Keep training, tuning and evaluation matches
   separate. Never substitute the model trained on an entire event for its held-out scans.
5. The starter uses `spot_state.resolved_fill` and `branch_visit` for occupancy changes and
   sustained robot visits. It records both the observed change and the estimated release,
   with alternatives and an interpolation flag. It preserves unresolved rows. Add point
   values, season-specific approach tolerances and dashboard definitions after kickoff.
   Do not turn a missing observation into a confident team credit. For a default view
   without independent evidence, inspect the video before changing its label.

## Failure log from 2025

| What went wrong | How to recognize it and what to do |
| --- | --- |
| Einstein F1 blue J L4 was given to 2910 instead of 4272 | One view reported full at 16.72 s. The other view and visit placed it near 11.21 s. Compare transitions independently and look back for sustained visits. Check both opening placements together, including F for 2910. |
| The right robot label appeared beside the wrong score | Scorekeepers post late or in batches. Keep source time, estimated placement, observed fill and paired post separate. Draw credit at estimated placement. |
| Einstein red I L4 used a different play | A close-up saw a filled neighbour. The wide shot changed near 55.5 s. Check for clear empty and full samples on both sides of the transition, and project the target into each view. |
| Blue low branches appeared to fill together near 50.6 s | An algae removal exposed several slots. Compare other views and resting detections before accepting coincident changes. The 2025-specific check is in `Reefscape2025._spot_times`. |
| A scoreboard read lost a placement or added a duplicate | Reconcile once per official occupied slot. Keep a missing post null. Check for missed, duplicate, unexpected and wrong-phase rows. |
| A hidden robot lost credit to a visible teammate | Prefer measured visits. Interpolate short bounded gaps only as secondary evidence. Check both partners' whereabouts. Keep ties unresolved. |
| Two fast scores were split between robots | Never impose one piece per visit or a hard cooldown. Replay fast placements and simultaneous posts. |
| SVR qm58 split one robot into two detections | Inspect overlapping side-panel and bumper boxes on the same floor line. Test with a fresh video pass. |
| SVR qm2 filled a track through the REEF | Check robot width, solid obstacles, speed and identity continuity. Compare raw boxes, tracks and scorer decisions independently. |
| Count agreement hid swapped plays | Independently label scorer and time on held-out footage. Include simultaneous placements, far-side views, late posts and multiple camera layouts. |

## Week-one checks

Run `python -m pytest -q tests/test_placements.py tests/test_branch_visit.py tests/test_spot_state.py`.
Use uneven simulation with known trajectories for diagnosis. Then replay a fixed set of real
broadcasts, keeping candidate and baseline inputs identical. Run fresh processing for tracking,
camera or detector changes. Save per-play differences even when totals agree.

For single-fill matches, put the complete reference map in a JSON object with `match_key` and a
`placements` list. Each row needs `alliance`, `location`, `level` and `phase`. Add `team` and
source-video `t` only when verified independently. Never fill truth from the predictions.
Run the included reference case against a processed Einstein result.

```sh
python scripts/audit_placements.py benchmarks/attribution/2025cmptx_f1m1.placements.json data/results/2025cmptx_f1m1.json
```

An exact replay matches 71 mapped slots and has zero independent scorer and time labels.
Zero labels means unmeasured. The optional `--tolerance` defaults to 1.5 seconds. Set the
timing tolerance before evaluation. Use the full scorer-label denominator, including missing
and unresolved predictions. Report false positives, timing, coverage, count agreement, sample
size and per-level results separately. The 95% scorer target needs independent plays on real
matches. [2025 count agreement](2025_BENCHMARK.md#2025-branch-attribution-comparison-december-12)
is a historical baseline.

After each failure, log match, video second, target, expected and actual team, evidence source,
first failing stage, fix, regression test and before/after results. Add a small replay fixture
when permitted. Recheck a different event before treating an improvement as transferable.
