# 2025 accuracy benchmark

`scripts/bench2025.py` measures how accurate the 2025 scouter is without grading it against its own
inputs.

```
.venv/Scripts/python.exe scripts/bench2025.py 2025casj --matches docs/2025_BENCH_MATCHES.json
.venv/Scripts/python.exe scripts/bench2025.py 2025casj --matches docs/2025_BENCH_MATCHES.json \
    --set autoscout.games.reefscape2025.NODE_CREDIT=False        # compare a changed constant
```

## Why not compare our score with the final score

The scouter decodes the broadcast score's jumps and splits the official FMS counts among the robots,
so its totals equal the final score by construction. The comparison only means something when the
score is hidden from the part being tested. That is the `reef` check below.

## Masked bumper-read identity (experimental)

Set `AUTOSCOUT_RIDGE_IDENTITY=1` before processing a **2025** video to try DINOv2 and a
ridge classifier over the match roster. The first use loads the existing torch.hub DINOv2
ViT-S/14 backbone (download required if not already cached). This does not retrain the detector.
The tracker pools crops after splitting conflicting reads, fits on strong direct reads, and uses
the margin over the next team as evidence alongside motion and bumper colour. A saved ridge
match retains that mode on relabel. Reprocess video with the flag unset for the legacy detector.
Earlier same-event qualification matches processed in this mode supply extra examples from
`results/ridge`. Future matches, the current match's saved bank, inferred labels and manual
corrections are not training examples. Process in qualification order for repeatability. Playoffs
use only their own reads. Keep separate data directories for independent experiments.

Replay on a frozen copy of the original detector-based tracklets, with experimental flags unset:

```
python -m scripts.reembed_appearance "2025casj_qm*" --backbone dinov2 --out data/replay_dino
python -m scripts.identity_holdout "2025casj_qm*" --compare-ridge --feature-dir data/replay_dino --dev-count 20 --workers 5
python -m scripts.identity_fms 2025casj --feature-dir data/replay_dino --dev-count 20 --video-dir data/videos
```

Recutting requires the original videos and result metadata. If only the tracklets and video
remain, use `crop_plan` and `cut_crops` with the verified video directly (done for QM64).
The comparison checks fragment IDs and observations before replacing only the embeddings.
Use `--local-only` on the holdout command for a separate run without earlier examples.

The first 20 available matches in numeric order (QM1–21 except QM19) were used to choose
settings. Evaluation uses QM22–64, **not** a new event or untouched blind set. Only the
development matches can supply earlier examples, even during evaluation. In each match,
shuffle qualifying fragments with seed 0 and hide one of four disjoint folds of reads at
a time. A qualifying fragment has at least two observations, a roster winner with read
weight at least 1.5, and total competing weight at most 30% of the winner. The other
three folds remain visible. Each original observation counts once; wrong team and no team
both fail. Recovered fragments never replace originals. The baseline uses the existing
same-match detector appearance scorer, **not** a populated production event bank.

| Silicon Valley 2025 | Observations | Baseline | DINOv2 + ridge | Matches ≥95% |
| --- | ---: | ---: | ---: | ---: |
| Development | 84,894 | 92.942% | 96.306% | 15/20 |
| Evaluation | 198,444 | 94.028% | 97.907% | 39/43 |

Evaluation: 194,291 correct, 2,118 teammate errors, 702 opponent errors and 1,333 drops.
The paired gain is 3.880 percentage points (95% interval +2.611 to +5.457, 4,000 whole-match
bootstrap draws, seed 0). This measures **agreement with hidden OCR**, not human-verified
tracking precision or recall. Track boundaries were already influenced by OCR before masking.
Recut crops can differ from live crops because saved times are rounded and sampling restarts
at splits. Unreadable or never detected robots are not represented. The FMS check instead
uses unmasked tracker slots before game-specific identity evidence, comparing movement and
end positions with official records only on alliances where robots had different outcomes.
Neither test measures scoring attribution.

| Unmasked FMS check, same 43 matches | Baseline agree / disagree / unseen | Ridge agree / disagree / unseen |
| --- | ---: | ---: |
| AUTO movement vs LEAVE (84 robots) | 47 / 27 / 10 | 49 / 23 / 12 |
| Late proximity vs successful cage climb (90 robots) | 39 / 17 / 34 | 34 / 20 / 36 |

These are indirect checks: movement does not prove crossing the line, nor does proximity
prove a climb. Endgame agreement and visibility got worse. Keep the mode experimental
pending independent, frame-level identities and scoring labels from other events.

## What each check measures

| Check | Truth | What it tests |
| --- | --- | --- |
| `reef` | FMS node map (branches A-L x L2-L4, end of AUTO and end of match) | The REEF read from vision alone: 3D cameras and CORAL detector. Precision, recall, and the REEF points the branches add up to against the official REEF points. |
| `fms` | FMS per-robot LEAVE and BARGE | AUTO coral credited to a robot that never left its line (provably wrong). Whether the robot we call team X moved in AUTO and ended at the BARGE as FMS says: identity and tracking. |
| `plays` | Scores a person checked on footage | `benchmarks/attribution/*.user_verified.json`, then AI-read footage checks, reported apart. |
| `scouts` | Scout sheets, only where FMS confirms them | See below. |
| `opr` | Official counts split by leave-one-match-out component OPR | Comparing two versions (paired bootstrap). Too noisy to grade one version. |
| `chance` | none (robots moved 20 s in time) | How often a branch finds a robot at its spot by luck. Only runs when named in `--only`: it reanalyses every match twice. |
| `timing` | none (a count) | Of L2-L4 scores: paired with a branch, timed by its own coral, robot seen at the spot. |
| `decode` | Official counts | Decoded score-jump actions against the official counts. |

### Scout sheets, and how far they are trusted

Team 1351 published its scout sheets for all 74 qualification matches of 2025casj. Scouts miscount,
so the sheets are never used as they are. For each alliance, phase and level, the three scouts' counts
are added up and compared with what FMS counted. Only cells where the sum is exactly right are kept
(201 of 357 on the 43 benchmark matches): two errors that cancel inside one cell are possible but
unlikely. The sheets are not in the repository (no licence, and the raw files carry student names);
`data/labels/scouting_2025casj.json` holds the numbers only.

A confirmed cell in which one robot scored everything pins the scorer of every play in it. That gives
about 320 L2-L4 plays with a known scorer, grouped by the evidence the credit rested on.

## What it found

**REEF scores are entered by people and can post late.** Most post within a second or two of the
coral landing. Some trail by 10 to 20 s, and a few arrive in a burst at the end of the match (qm23:
coral landed at 118.9 s and 128.7 s, both posted after 139 s). Looking for the scoring robot around
the post then finds whoever is at the REEF later. Credit now follows the moment vision saw the coral
come to rest.

**The 3D branch credit is worth 10 to 20 points.** On the 43 benchmark matches, coral credited to the
scouted robot (an equal three-way split scores 44%):

| Version | Coral | L2-L4 | L1 |
| --- | --- | --- | --- |
| No 3D branch credit | 67.6% | 69.2% | 57.6% |
| 3D branch credit as of 2026-11-12 | 77.8% | 80.5% | 61.2% |
| Shares sharpened | 84.2% | 88.0% | 61.2% |
| Late posts keep the coral's time, new REEF reader | 86.3% | 90.6% | 60.0% |
| Hidden robots, L1 trough credit | 89.0% | 91.2% | 75.3% |
| Close-up cameras refined, AUTO branches take AUTO coral | 88.8% | 91.2% | 74.1% |
| Branches timed by the branch-state classifier (2026-12-11, all 62 matches) | 93.2% | 95.9% | 75.9% |
| Trough: a low branch's coral is not an L1; credit the last robot at the face (2026-12-12, all 62, on current main: 93.5% before) | 94.2% | 96.4% | 80.2% |

Eighteen matches that were never used to tune anything (qm45 to qm62) score 88.1% (L2-L4 89.8%, L1
76.7%), and 99 of their 102 plays with a known scorer go to the right robot. On the first fourteen of
them, turning the 3D branch credit off drops 88.0% to 79.5%.

The last row is within noise of the one above it on this measure; those two changes were kept for what
they fixed directly (camera error at the branches from 15 and 21 px to 6 and 5 px, and the
user-verified qm1 L4 at 0:53).

**Timing each branch by its own picture was the biggest single gain.** `scripts/spot_states.py` cuts
every official branch out of the wide shot and the REEF close-up, labels those patches for free from
the official node maps (all empty before AUTO; `autoReef` just after AUTO; `teleopReef` just after the
match), trains a small full/empty CNN (`vision/spot_state.py`), and fits each filled branch's
empty-to-full step through the match. Matches are split in three folds and each is scanned by the
model that never saw it. Held-out patch accuracy is 98.9 to 99.0%, in both views and at every level.
The last table row is over all 62 matches (the rows above it are the 43-match set; on all 62 the row
before was 89.0% / 91.2% / 75.0%). On the 19 matches never used for tuning (qm45 to qm63): coral 88.4%
to 94.6%, L2-L4 89.9% to 96.9%. User-checked plays stay 6/6.
It fixed the failure behind most of the remaining L2-L4 misses: a branch with no clean detector box
was chosen partly by which robot stood near it, so a hidden scorer made the timing wrong as well
(qm1 blue L L3: boxes said 137.7 s; the close-up shows it empty at 145.5 s and full at 146.5 s).

How many matches it needs (`train --first N`, the same 19 matches; coral / L2-L4): none 88.4% / 89.9%;
first 5 matches 91.9% / 93.9%; first 10 91.9% / 93.9%; first 20 93.1% / 95.2%; fold models (about 41)
94.6% / 96.9%. Patch accuracy 95.0%, 97.2%, 98.3%, 98.9%.

Per team, the average coral a match now sits 0.45 from the scouts' average (0.62 before), and the top
scorers are no longer short: 1323 gets 22.9 a match (scouts 23.2, OPR 24.4; 21.1 before), 581 gets
15.3 (scouts 16.0; 13.9 before).

**Where a robot is seen at the branch as the coral lands, the call is right about 94% of the time**
(203 of 216). Where the coral was not timed by vision and the score's own time had to be used, 89%.
L1 is 74%.

**The old half-event OPR check misleads.** It flagged 766 as a robot that scores no L4, because one
dead match fell in the reference half. Leave-one-match-out OPR barely moves when credit clearly
improves, so it is kept only for paired comparisons.

**The REEF read with no node map** first used the detector's boxes: 74% of filled branches found, 83% of what
it reported real. It now uses the branch classifier on every branch, see
[the REEF from the video alone](#the-reef-from-the-video-alone-december-28). The scouter itself is given the node
map, so this is a check of the vision, not of the credit.

## What is still wrong

- **L1 (trough), about 80%.** FMS only counts trough coral, so there are no per-face labels for a
  trough classifier. Two fixes on 2026-12-12 took it from 75.9% to 80.2% (the 19 held-out matches 77.4% to
  80.6%): a trough arrival within 3 s of an official branch of the same face filling is that branch's
  coral, and a trough coral first seen after its robot backed away goes to the last robot at that face
  (looking back 2, 4, then 6 s). Of the 20 known-scorer L1 plays still wrong, about half have no arrival
  seen at all (mostly AUTO, where several robots stand at different faces at once), a few have a scorer
  the tracker never shows at the REEF, and on footage at least two look like the scouts' error, not ours.
  Tried and not kept: one coral per robot per REEF visit (93.9% to 87.3%: the fastest robots place two
  coral 3 to 4 s apart without leaving the REEF area), a cap on how late an L1 may post, a minimum fit,
  and letting a post come before its arrival by more than 1.5 s.
- **Two robots at the same face as a branch fills** (qm43 red A L3 at 41.8 s: 8048 and 2643 both at
  the spot): the credit is split.
- **Branches no view shows** (qm11 red H L2): never timed, so they fall back to the score's time.

- **Identity when robots are packed at the REEF.** Their tracklets are cut short there and the
  labelling has least to go on; several of the remaining wrong calls are a partner standing in for the
  scorer (qm4 blue: a box labelled 2643 whose bumper reads 581).
- **Coral that vision did not time** (a third of L2-L4 scores). Of all L2-L4 scores: 16% have a branch
  whose coral vision only dated long after the score, 9% a branch never seen filling, 5% are decoded
  scores with no official branch left for them. The first two are mostly a coral landing in front of
  or behind one already there: the two share one box and one track, so the second has no arrival of
  its own (qm14 blue: A4/H4 and B4/G4 are two tracks for four coral).
- **AUTO tracking.** Robots are often lost as they first drive off: of robots FMS says left their
  line, many are only seen standing at it.
- **Algae** is untouched by any of this; it has its own section, [each algae followed](#each-algae-followed-to-its-goal-december-28).

## Tried and not kept

- **With classifier-timed branches, judging the robot at the fill time instead of the score's time
  when a score is paired with a branch that filled after it posted:** 93.2% to 92.6% on all 62 (worse
  on the never-tuned matches too). The score's own moment still says something about its coral.

- **More bumper reading does not fix the identity errors.** Reading bumpers across each unread
  tracklet's best views (the 2026 fused reads) added 228 reads on the 43 matches and relabelled 124
  tracklets: no measurable change. Reading the bumper of the robot standing at the branch as the coral
  lands, and trusting that over the tracker's label, would be worse: where the two disagree the label
  is right about four times in five.
- **Constants.** The windows and spreads around the scoring spot, the trust in a score-timed pairing,
  the arrival step level and the trough geometry were all swept; every variant moved the result by
  less than a point.
- **Four attempts at the coral vision does not time**, none of which moved the result: letting a coral
  seen up to 8 s after its score count as timed; dating a second coral from the moment a track's box
  grows for good (timed 67% to 68%); refitting the wide camera to scored coral (only about 70 usable
  coral, and the focal length kept drifting); and discounting decoded scores left without a branch.
  Telling two coral apart inside one box needs a better picture of them (a detector trained to separate
  them, or one that classifies each branch as full or empty), not more arithmetic on the boxes.
- **Algae.** Crediting by time at the NET or PROCESSOR over the whole match, and by dwell instead of
  closeness, both scored worse than what is there.

## Limits of the benchmark

One event, one camera layout. The scout check covers the 56% of cells FMS confirms, which leans
toward alliances that are easier to scout. Differences under about one point are noise: the paired
bootstrap range printed with `--set` says how much a change can be trusted.

## Fine-tuning the bumper reader (not yet measured)

The bumper reader is PARSeq pretrained on street text. In 2025 extra reads changed nothing, and where the
reader and the tracker disagreed the tracker was right about 4 times in 5. So the aim is fewer wrong
reads as much as more reads. `scripts/train_bumper_reader.py` (`autoscout/train/bumper_digits.py`)
fine-tunes it on crops from our own matches:

- crops come from tracklets whose team is known (a dashboard label, or a clear bumper read), taking
  the window where that team scores best;
- synthetic bumpers make up 30% of each batch;
- 2025casj is held out, so the identity and credit benchmarks stay on matches it never trained on.

`promote` deploys it (`data/models/bumper_parseq.pt`) only if it reads more held-out crops right
(wrong reads no higher than the pretrained reader's or 0.5%), and also more whole bumper strips right
with no higher share wrong. The strips are every sampled box, readable or not, read as the pipeline reads
them, so they show new misreads that the crops cannot. Matches harvested before strips were kept are
harvested again. Then check end to end
(`scripts/identity_holdout.py`, `scripts/bench2025.py`).

A limit: harvested labels come from tracklets the system already identified. The "hard" crops,
where the pretrained reader declined, are the ones it can learn from, and dashboard labels are the
most trustworthy of those. Harvest other 2025 events too, because one event's 20-30 teams' fonts teach
little.

## 2025 branch attribution comparison, December 12

The comparison replays the same saved observations from 62 Silicon Valley qualification matches. The
scout comparison retains 276 of 502 nonempty alliance, phase and level counts that agree with the
official total. Agreement is one minus the number of credits that would need to move between teams,
divided by the official count. It cannot catch two errors that cancel. None of these percentages
measure scorer accuracy at Einstein.

| Attribution version | All coral (867) | L2-L4 (751) | L1 (116) |
| --- | ---: | ---: | ---: |
| caf67cd | 93.7% | 95.9% | 79.3% |
| Branch timing and trajectory changes alone | 94.7% | 97.1% | 79.3% |
| Combined with hidden positions and look-back | 95.3% | 97.7% | 79.3% |

The combined version moved 17 L2-L4 credits relative to scout sheets, compared with 31 at caf67cd.
For the 19-match qm45-qm63 subset the last two versions both scored 223/228 on L2-L4.
The combined version also credited the expected team on 421 of 431 decoded L2-L4 plays where
the matching scout total belonged to a single team. The earlier version emitted 436 such actions.
The denominators change because the new code reconciles missing and excess overlay actions against
the official branch map. Use the fixed-denominator comparison above for version selection.

Run `python scripts/bench2025.py 2025casj --only scouts,plays,decode --workers 6` against the
same saved detector and fold-specific branch scans. Add both
`--set autoscout.games.reefscape2025.NODE_HIDDEN=False` and
`--set autoscout.games.reefscape2025.NODE_LOOKBACK=0.0` to isolate the other changes.
Reanalysis tests attribution on frozen tracks. It cannot select a tracker change.

For Einstein Final 1, the official map contains 35 blue and 36 red L2-L4 placements. The combined
result covers all 71. The map is an input. It gives neither the scorer nor the timestamp.
Run `python scripts/branch_review.py RESULT.json review.csv` for the evidence behind each estimate.
The default render begins one second before auto. The CSV gives times for both that render and
the original broadcast. The question mark marks a placement timed only by score or without exactly
one matching team above the position-fit threshold. A single candidate can still be wrong.

For future fixed-target games, preserve independent view timings, check for a real change in each
patch, and distinguish a reveal from a placement. Keep scoreboard posts separate from estimated
placement times. Use measured robot visits first and predictions as secondary evidence. Retain the
official target ID and estimate the piece center from field geometry. Do not treat that geometry
as an independent measurement of a piece's actual orientation.

## Close-up positions, robots side by side and lowered algae, December 21 (credit measured December 27)

**Measured December 27 on the GPU PC: credit is as good as before, and robots are seen more of the time.**

| | Before | After |
| --- | ---: | ---: |
| qm45 to qm50 processed fresh by both: coral to the scouted robot (84) | 100% | 100% |
| The same: L2-L4 plays with a known scorer | 41/41 | 41/41 |
| qm45 to qm47: robot rows seen, not filled in | 76% | 86% |
| 62 matches saved in November, reanalysed: coral (867) | 95.3% | 95.3% |
| The same: L2-L4 plays with a known scorer | 421/431 | 421/431 |
| qm50 alone on an RTX 3060 | 559 s | 522 s |

The six fresh matches had no wrong coral to win back, so they only show nothing broke. Some of them were
processed two at a time, which made the detector time out on a few frames in both versions. qm2 and qm58,
processed fresh by the new version only, gave 97.8% of 45 coral against 91.1% in the November results (those
also used an older robot detector, so not all of that is this change).

As first written it was worse, in two ways the fresh matches alone would have hidden or nearly so:

- An unread close-up robot took the name of a partner whose own bumper was being read elsewhere in the same frame
  (qm49 at 85.8 s, 670's coral shared with 4990). Now a robot read in a frame lends its name to no other box
  that does not touch its own (`closeup_tracks.ONE_PLACE`).
- Reanalysing matches saved before close-up tracking lost coral (94.8%), NET (81% to 75%) and PROCESSOR (87% to 81%).
  Those matches need the close-ups to fill in lost robots, and the solved cameras kept under half of the
  sightings. They now keep the homography (`closeup_maps(..., tracked)`, "closeup_tracked" in the result).

The changes were made on a machine without a GPU. The numbers below come from pictures and tracks of
2025casj, not from this benchmark.

**Robots seen in the REEF close-ups are placed through solved cameras.** Before, a flat floor map placed
them. The map was fitted to wide-shot positions, and it stopped where the panel's crop did, although the
picture goes on below it. `scripts/calibrate_fixed_closeups.py` solves both close-ups from the AprilTags in
them, with one shared lens (left-out tags off by 1.7 px; 4.7 px without a lens). A close-up robot goes from
that camera to the true floor, and from there through the wide 3D camera onto the wide shot's own map
(`fusion.SolvedView`). That last step matters because the wide map is right at the REEFs and up to about 2 m
off in the corners. Skip it and robots count twice: of 644 extra close-up sightings in 48 s of qm11, 214 were
robots the wide shot had already boxed. With it, 1 of 396 was.

| 108 frames of 11 matches | Before | After |
| --- | ---: | ---: |
| Median gap between a robot's close-up and wide positions | 0.57 m | 0.35 m |
| Gap over 1.6 m, the most a bumper read may be off | 17% | 13% |
| Close-up boxes tied to one wide-shot robot | 295 | 349 |

**December 26: the close-ups' lens now holds to the panels' corners.** (The numbers above were measured with
the lens before.) A `k1` lens fitted the tags, which end 375 px from the lens's middle, but folded the picture
over at 442 px, and the corners are at 571 px. 14% of each panel's floor (below row 850) is over 420 px out:
a robot there got a position up to metres off, or none. OpenCV's undistortion also stops after five rounds, tens
of pixels short near the fold. Both close-ups are re-solved from the same saved tags with a division lens, which
cannot fold. It fits the tags as well (a tag left out is predicted to 1.6 px, median, 1.7 before; the mean is
worse, 2.4 against 2.0). Five feet of the guardrail in the event still, 343 to 469 px out and used in no fit, now
land 0.08 to 0.26 m from the field's edge. The two farthest were 0.67 and 0.68 m off, now 0.18 and 0.19 m.
Within 420 px positions move by 5 cm or less (median). The calibration scripts now warn when a lens folds
inside its picture. 2026hop (wide and blue HUB), 2026cosp (red HUB) and 2026cur (wide) still do, and need solving
again from their videos.

**Close-up tracking is therefore on for 2025casj** (`pipeline.MULTICAM`; it needs solved cameras). On those
48 s, robots were tracked for 84% of the time instead of 74%. It costs detector time on every tracked frame.

**Two robots side by side are cut twice, not on every frame** (`tracker.CUT_PARTNERS`, `CUT_OPPONENTS`). The
old cuts left one-frame pieces, which the labelling drops. In simulation both robots were lost for about 70%
of their time together, now for under 1%. For partners, some of what comes back carries the wrong name (14% of
that time before, 31% now). On the real 48 s the gain was small: 84.1% to 84.9% of robot time.

**A lowered algae is not a release** (`held_pieces.LOWERED`), and **an algae launch that already decided a NET
post adds no second credit** (`reefscape2025.NET_LAUNCH`). On the same 48 s the first removes 5 of 20
releases. All 5 were false in the video.

To measure it again, process matches that nothing was tuned on (qm45 to qm63) with both versions, each into
its own data folder. In PowerShell, from a checkout of each version (`main` into `data-main`, this one into
`data-new`):

```
robocopy data data-new /E /XD videos results
cmd /c mklink /J data-new\videos data\videos
$env:AUTOSCOUT_DATA = "data-new"
.venv\Scripts\python.exe -m autoscout.cli run-event 2025casj --workers 1 --matches qm45,qm46,qm47,qm48,qm49,qm50,qm51,qm52
.venv\Scripts\python.exe scripts\bench2025.py 2025casj --only scouts,plays,decode,fms --workers 2
```

To see how much of "a robot was at the branch" is luck, on any processed event (no labels needed):

```
.venv\Scripts\python.exe scripts\bench2025.py 2025casj --only timing,chance --workers 2
```

The algae rules act on saved results, so one processed folder is enough to compare them:
`--set autoscout.vision.held_pieces.LOWERED=False` and `--set autoscout.games.reefscape2025.NET_LAUNCH=all`.
The rest acts while a match is processed. To switch one part off, change its constant and process again:
`pipeline.MULTICAM`, `pipeline.CLOSEUP_3D`, `pipeline.TALL_CLOSEUPS`, or `tracker.CUT_PARTNERS` and
`tracker.CUT_OPPONENTS` (`"every"` is the old behaviour).

## Each algae followed to its goal, December 28

`vision/piece_paths.py` links the ball finder's sightings into one path per algae, finds the ones that go into
a NET or PROCESSOR, and walks each back to the robot it stayed above, or to the human player's place outside
the field. `reefscape2025.algae_sent` turns that into who sent each algae and `_match_sent` pairs them with the
decoded scores, so credit no longer depends on who stood closest when a referee tapped the score in. Scores by
the human player, or by a robot of the other alliance (a PROCESSOR takes both), go to nobody. Coral has its own
chain and does not change.

Graded with `scripts/algae_credit.py` on 198 scores read on raw frames (17 matches,
`benchmarks/attribution/algae_2025.footage_checks.json`), each written down before looking at our credit:

| scores to the right place | before | after |
| --- | --- | --- |
| development, NET | 42/48 | 47/48 |
| development, PROCESSOR | 24/30 | 28/30 |
| held out, first and only blind look, NET | 45/50 | 46/50 |
| held out, first and only blind look, PROCESSOR | 21/25 | 24/25 |
| fresh, blind, code frozen first, NET | 33/36 | 35/36 |
| fresh, blind, code frozen first, PROCESSOR | 9/9 | 8/9 |

"Before" is the old credit with its own ball finder switched on; results saved without balls are 1-2 scores
lower. Blind looks together: NET 78/86 -> 81/86 (94%), PROCESSOR 30/34 -> 32/34 (94%). Two faults seen at the held-out look
were then fixed (a score paired with an algae 70 s away; releases ignored when no algae was seen going in),
which makes held-out NET 48/50; a NET scored from the far side of the BARGE, seen in the fresh look, makes that 36/36.
Neither is blind any more.
A human player is also no longer an answer when the other alliance put nothing in its PROCESSOR (found on a
simulated match). On all 198 the final code has NET 131/134 and PROCESSOR 60/64.

What is still wrong: two robots side by side at a PROCESSOR; three robots shooting at one NET together while
few of the balls are seen going in (Einstein); a robot nobody tracked; more human player throws than the
opponent's PROCESSOR count allows for.

Re-analysing an old result also used to forget where that match's own picture sat (up to 87 px, 1.2 m on the
floor): `pipeline._as_framed` keeps it.

## The REEF from the video alone (December 28)

`reef3d.read_reef` now reads each of the 72 branches from its own patches: the branch classifier's scan
(`<match>_spots.json`, both views) already covered every branch, but was only used on the branches the official map
listed. A branch is filled when "empty, then full to the end" explains its patches better than "empty all along"
(`spot_state.read_fill`), and the step gives the fill time. No score, breakdown or robot is used.

Split stated first: qm1-44 to develop, qm45-63 read once with the method frozen. Every match is scanned by a model that
never saw it.

| L2-L4 branches | end of match: found / right | end of AUTO: found / right |
| --- | --- | --- |
| qm1-44, boxes (before) | 75.4% / 83.5% | 53.3% / 87.7% |
| qm1-44, classifier | 99.3% / 98.5% | 99.1% / 99.1% |
| **qm45-63, boxes (before)** | 72.4% / 84.4% | 51.7% / 96.9% |
| **qm45-63, classifier (3-fold models)** | 98.2% / 97.0% | 98.3% / 98.3% |
| qm45-63, classifier taught on qm1-20 only | 96.3% / 96.7% | 95.0% / 95.0% |
| 7 simulated matches, boxes (before) | 59.9% / 93.3% | 16.7% / 43.8% |
| 7 simulated matches, classifier (shipped model) | 97.4% / 99.8% | 85.7% / 92.3% |

The 3-fold models never saw the match they read, but did see other matches of qm45-63; the qm1-20 row is the one
with nothing from that block. On qm45-63 (3-fold), by level: L2 96.9% / 94.0%, L3 97.1% / 94.3%, L4 99.6% / 100%. By view:
wide shot alone 96.1% / 94.6%, close-up alone 98.5% / 94.9%, both 98.2% / 97.0%.

- **Fill times.** On qm1-44 half of the fills come 0.8 to 1.7 s before the score that posts them. Against the sim's own record
  84% are within 2 s, but one in twenty is 10 s late or more (worst 57 s): the state is right, the moment is not.
- **What is still wrong.** L3 on the faces turned away (J, K), where neighbours share pixels in the close-up; L2 behind an
  ALGAE; coral placed as the match ends. A few "mistakes" look like the official map's: in qm11 both views show red I L2
  full and H L2 empty, and FMS has them the other way round.
- **The trough is not better.** Counting arrivals finds 77% of L1 coral with 91% right (counts only), 1.2 off an alliance.
  A network counting coral on the trough's rim, unrolled from both views and taught with the official counts, was promising in
  cross-validation on qm1-44 (86% / 94%, 0.7 off against 1.1), but has not been read on held-out matches and gives no face
  or time yet. It is not in the code.
- **Cost.** 0.04 s a match on top of the scan the pipeline already makes. Credited results do not change (coral 95.2%, L2-L4
  97.2%, L1 81.9%): the scouter does not call `read_reef`.
- **Not checked.** Another real event: every real match here is 2025casj, and its close-up cameras were refined on some of these
  matches' scored coral.

`--set autoscout.pipeline.SPOTS_NAME=none` gives the old boxes-only read.

## Names, fill times and faster processing together, December 28

Five matches processed from their video by the old code (`77b3020`) and by this one (qm1, 10, 20, 41, 50), and the 62
saved results analysed again. Scout sheets, only where FMS confirms them; small numbers, so read one coral as noise.

| | five fresh, old | five fresh, new | 62 saved, new |
| --- | --- | --- | --- |
| coral | 96.8% (n=63) | 96.8% | 95.2% (n=867; old 95.3%) |
| L2-L4 | 100% (n=57) | 98.2% | 97.2% |
| L1 | 66.7% (n=6) | 83.3% | 81.9% |
| AUTO | 77.8% (n=9) | 88.9% | 92.1% |
| PROCESSOR | 87.5% (n=8) | 100% | 89.9% |

So coral credit is a tie; the gain is in names (670 and 100 no longer trade places in qm41), algae and L1. The one L2 lost
(qm20, blue I at 114 s) was behind an algae: both versions time it by when the algae left, and the old one guessed well.
On four simulated matches wrong coral went from 31 to 20 of 244 and fills timed within 3 s from 88% to 93%.
A match took 173 to 183 s on the RTX 3060 with nothing else running, as before (171 to 173 s).
Not done: the whole event processed afresh. Saved results keep the names their own run gave the tracks.
