# Processing performance

The processing optimizations preserve the detector, inference precision, image
sizes, frame rates, OCR windows, team candidates, and scoring rules.

* Identity interval search uses indexed slices and cached overlap checks instead
  of repeatedly filtering and sorting whole chains. It evaluates the same
  intervals in the same order and uses the original cost calculations.
* Bumper OCR reuses the encoder output from its greedy recognition pass for
  candidate scoring, eliminating a second encoder pass. A thread-specific hook
  keeps simultaneous wide-shot and close-up reads separate.
* Greedy OCR confidence uses the same scalar reductions, transferring token IDs
  and results together instead of synchronizing CUDA separately for every crop.
* OCR crop preparation applies identical float32 normalization to one batch,
  avoiding separate tensor operations for every window. Median CPU preparation
  times were 0.99 → 0.33 ms for 8 crops, 9.36 → 4.66 ms for 64, and
  36.41 → 23.27 ms for 256 (12 repetitions; bit-identical input tensors).

Measured on cached tracklets, including complete relabelling and slot tracks:

| Match | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| 2025casj_qm1 | 9.65 s | 3.27 s | 2.95× |
| 2026dal_qm103 | 11.18 s | 3.49 s | 3.20× |

Both comparisons produced exactly equal assignments, tracker statistics, and
slot tracks. On eight real bumper windows, the actual PARSeq model also produced
bit-identical candidate and greedy scores with encoder reuse (CPU verification).
These component measurements do not establish a 3× full-match speedup.

New results include `processing_stages_s`, also printed in the processing log,
to distinguish decoding/tracking, identity, scoring, and other elapsed time.
`closeup_wait` measures only the remaining wait after the main pass; close-up
work overlaps that pass. `video_and_calibration` includes any video download.
For comparable latency measurements, use one match worker while GPU training
and other inference jobs are idle.

## Frame and scoreboard benchmarks

Ball tracking reconstructs moving components inside their bounding boxes,
falling back to a full lookup above 128 active components. A single worker
processes masks and camera cuts in order, with at most eight outstanding
frames. Debug video keeps synchronous tracking. Scoreboard reading overlaps
decoding with OCR and caches centered templates as the reader learns digits.

Local comparisons against the previous implementation:

| Workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Decode + robot and ball detection, 2026cc_qm35 | 6.665 s | 3.601 s | 1.85× |
| Ball detection only, 2026cc_qm35 | 0.812 s | 0.398 s | 2.04× |
| Ball detection only, 2025casj_qm1 | 0.762 s | 0.333 s | 2.29× |
| Full scoreboard timeline, 2026cc_qm35 | 16.730 s | 14.976 s | 1.12× |

Detection timings are medians of three runs per version starting at 50 s.
The combined test decoded 300 frames, running the warmed CUDA robot model
at 1280 and 1600 every sixth frame (confidence 0.1). All 273 robot detections
and 9,794 ordered ball blobs matched exactly. Ball-only tests used 90
predecoded frames each and matched every blob. The scoreboard comparison
used one run per version with warmed OCR; all 2,954 digit labels and scores
and the serialized 835-sample timeline matched exactly.

These are component tests, not measurements of end-to-end match speed or
proof of identical results on every video. The combined test excludes robot
tracking, close-up analysis, identity assignment and scoring.

## 2025 REEFSCAPE

On this RTX 3060, a full `2025casj_qm1` run from local 1080p 30 fps video
with cached match metadata, an isolated appearance bank copy and no cached
coral detections took **280.9 s**. The frame stage took 217.74 s, identity
(including coral inference) 36.17 s, analysis 17.12 s and scoreboard 8.95 s.
Robot inference ran at 10 Hz with 1280 and 1600 scales. Other CPU validation
ran during this test. The historical 657.9 s for this match and 387.3 s
median over 62 saved San Jose qualifiers are not controlled baselines.

Before the detector replay experiment, a second run took 279.1 s, of which
212.675 s was frame processing. Even eliminating that stage entirely would
leave about 66 s, above the 27.9 s target for a tenfold improvement.

The detector now transfers box coordinates, confidence and class together.
The two OCR workers serialize only model lookup so simultaneous cold cache
misses cannot load two copies of PARSeq. The optional CUDA experiment
(`AUTOSCOUT_CUDA_GRAPHS=1` before launch) replays fixed-shape single-image
YOLO forwards, retaining each scale's anchors and strides. It checks the
first replay against eager prediction and leaves NMS and tracking unchanged.
It retains additional GPU memory and is off by default.

On the first 480 frames of QM1, detector and tracker hashes (120 updates)
and close-up hashes (65 samples, 102 reads) matched the pre-replay run.
These checks preceded the model lookup lock. Concurrent jobs saturated the
GPU during validation; the full replay run did not produce a result. No
end-to-end gain or full-match equivalence is established for replay.

Coral clustering indexes moving centers in 14 px cells and searches the nine
neighboring cells including the center. The original strict distance check
and insertion-order tie break still decide the match. Timings for both sides
from preloaded detections, median of three runs per version:

| Match | Original placements | Indexed placements | Speedup |
| --- | ---: | ---: | ---: |
| 2025casj_qm1 | 1.017 s | 0.063 s | 16.2× |
| 2025casj_qm10 | 1.393 s | 0.084 s | 16.5× |
| 2025casj_qm18 | 1.415 s | 0.079 s | 18.0× |

All 3,180 ordered placement records across 63 cached matches matched exactly.
This excludes inference, which now overlaps decoding with the same batches.
Camera normalization still learns transforms on unsampled frames but skips
unused warps. Masks and transforms matched over 45 frames each at 50 s and
146 s in QM1. Element analysis uses prefix counts and computes floating-point
scores only for eligible pixels. On 337 sampled frames from QM1, all 33
changes matched (0.975 s to 0.294 s, one run each). These are separate
component checks, not an end-to-end accuracy comparison.

## 2025 reanalysis from saved observations

`pipeline.reanalyze(save=False)` with local TBA responses and no database
overrides, one timed run per match after warming up on QM3 in each process:

| San Jose qualifier | Before | After |
| --- | ---: | ---: |
| QM1 | 2.457 s | 0.656 s |
| QM2 | 5.211 s | 1.288 s |
| QM3 | 2.016 s | 0.505 s |
| QM10 | 2.881 s | 0.836 s |
| QM18 | 2.652 s | 0.723 s |
| Total | 15.217 s | 4.008 s |

All five complete result hashes (SHA-256 of the Python `repr`) matched the
pre-change revision. The 3.80× aggregate improvement includes identity and
scoring, not video processing. REEF analysis partitions boxes by view, looks
up neighboring grid cells before sorting the same candidate pairs, and batches
camera projections. Scoring reuses distances and slices chronological tracks.

On QM1 video, standalone reach collection returned equal results in 15.4 s
versus 17.9 s before prefetching (one run each). In the full pipeline it now
overlaps coral processing and identity, so stage timings are not additive.

Run the equivalence and cancellation regressions with:

```powershell
.venv/Scripts/python.exe -m pytest tests -q
```
