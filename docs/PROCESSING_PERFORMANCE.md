# Processing performance

The processing optimizations preserve the detector, inference precision, image
sizes, frame rates, OCR windows, team candidates, and scoring rules.

## 2025 CUDA video processing

Run one match per GPU for latency measurements. Use the same video, weights,
roster, prior qualification references and identity mode for both runs.
Start with fresh result and camera-shift directories; in particular do not
reuse the match's coral detections. The seven-minute and four-minute goals
refer to full videos, not saved-tracklet replay.

* Record fixed-shape detector operations on the GPU before starting worker
  threads. Check the captured prediction against the original, and fall back
  to normal inference on incompatible models, shapes or options. The same
  preprocessor and NMS still run on every image. `AUTOSCOUT_CUDA_REPLAY=0`
  disables graph capture.
* Run close-up detection ahead of its ordered OCR queue. Keep the original
  window batches and give each OCR thread a CUDA stream and its own cached
  candidate tokens. During PARSeq's greedy read, reuse the projected image
  keys and values for every digit in that call only. `AUTOSCOUT_OCR_REUSE=0`
  disables this projection cache.
* Prepare reach masks and wide-camera alignment alongside tracking. Pack
  the binary masks losslessly until the robot boxes are known. Start the
  coral pass after the tracking frames, while the remaining OCR completes.
* Read the REEF branches (`branch_scan.scan`) right after the coral pass, on its
  decoder, while robots are being labelled. Only the robots' covers need the
  finished tracks, and they are added at the end. This used to run by itself
  in the analysis stage. On 210 frames of 2025casj_qm11 the output is byte for
  byte the same. The time saved on a GPU has not been measured: on a 16-thread
  CPU, reading and cutting the patches took 7 to 8 s a match.

Memory per match: the scan opens no second decoder (about 140 MB each) and starts
after the frame loop has let go of its frames. The branch model takes 512
patches at a time instead of 2048 (970 to 273 MB peak on a CPU, same speed and
numbers). The 14 whole frames sampled at the start (87 MB) are dropped before the
frame loop. Events with solved close-up cameras, 2025casj among them since
December 21, load a second copy of the robot detector for the close-ups and run
it on every tracked frame. `pipeline.MULTICAM = False` turns that off.

To check equivalence, run `python -m scripts.same_results compare BEFORE AFTER 2025casj_qm11`.
Also compare the two `*_coral.json` and camera-shift files, and the arrays
in the match's `results/ridge/*.npz` if using ridge identities. The stage
durations reflect overlapping work: the close-up and analysis stages show
residual waits, not the entire cost of those jobs.

## Earlier optimizations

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
GPU OCR speed and full-match speedup have not been measured: concurrent model
training and match workers were saturating the RTX 3060 and its memory during
verification. These component measurements do not establish a 3× full-match
speedup.

## A match's frames on a line of threads

Before, every frame waited for all of the work on it: decode, find the airborne
pieces, detect robots, detect people, look at the close-up cameras, track, read
bumpers. Now each of those has a thread and a frame moves down the line
(`_FrameLine` in `pipeline.py`, `InOrder` in `workers.py`, `ParallelSteps` in
`vision/trajectories.py`). The work, the frames and the order each step sees
them in are the same, so the results are the same file for file.

What makes that hold:

* A step that carries something from frame to frame (the tracker, the furniture
  suppressors, the close-up cameras' aim) runs its frames one at a time, first
  in first out, on one thread.
* A frame's detections do not depend on the tracking of the frame before, so
  the detectors run ahead of the tracker.
* Bumper reads are used only when the match is labelled, so they run behind the
  tracker, in the order they were asked for.
* A frame's piece mask depends on that frame alone and its moving pieces on two
  masks, so those run on a small pool and are collected in frame order.
* Launches are linked as the frames come in (`StreamingExtractor`). The one
  thing linking needs from the whole match, the blob frame rate, is guessed
  from the video's and checked at the end, along with the blobs that were
  linked; if either differs the match is linked again the old way.
* The piece step itself does the same arithmetic with less copying (the mask of
  moving components is filled per component instead of through a lookup over
  the whole picture): 22 ms to 9 ms a frame, same blobs in the same order.
* The codec check reads the codec from the file with OpenCV and starts
  `ffprobe` only when OpenCV cannot name it. On this PC `ffprobe` takes 10 to
  18 s to start, once per downloaded video.

Whole matches, one at a time on an idle RTX 3060, old code and new code back to
back (seconds, `processing_s`):

| Match | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| 2026casnd_qm14 (60 fps, no close-up cameras) | 426 | 270 | 1.58× |
| 2026mttd_qm10 (close-up cameras solved) | 489 | 377 | 1.30× |
| 2025casj_qm1 (30 fps, close-up reads) | 328 | 268 | 1.22× |

For each, the result JSON (all but the timings and the checkout's path to the
weights), the tracklets, the saved blobs and the robot thumbnails were compared
and are identical. `scripts/same_results.py` makes the two runs and the
comparison; run it for any change that is meant to leave results alone. Times
move by about a tenth from run to run.

The 2025 match gains least: its close-up reader thread has a minute of GPU work
left when the frames are done (`closeup_wait`), which the old loop hid by being
slower than it.

### Why not more

After this change a match takes about as long as its models take on the GPU.
On 2026casnd_qm14 the frame loop is about 200 s; the wide detector (1690 calls
at 20 ms), the people detector (13 ms), the bumper reader (1198 calls at 65 to
100 ms) and the close-up reader thread add up to about the same. Measured on an
idle GPU, the three models run side by side finish 8% sooner than one after
the other on threads, and no sooner in separate processes: they are waiting on
the GPU, not on Python.

Tried, and left out:

* Robot detection in batches of frames: faster per frame, but the boxes are not
  the same numbers (0 of 32 frames identical at batch 2 or 4; half precision
  picks other kernels per batch size).
* Finding moving pieces in a crop around the changed pixels: same blobs, in
  another order within a frame.
* Calling the detector's stages without `predict()`'s per-call setup: same
  boxes, under 1 ms saved of 19.
* Decoding the scoreboard pass in several runs at once, and seeking for fused
  reads on several decoders: same frames, no faster (the decoder already uses
  every core).

What is left costs numbers that are not bit-identical, so each needs its own
accuracy check before it is used: half precision for the bumper reader (its
encoder is 2.3 times faster, a whole read about 1.4), detector batches, and
TensorRT engines (not installed here).

New results include `processing_stages_s`, also printed in the processing log,
to distinguish decoding/tracking, identity, scoring, and other elapsed time.
`closeup_wait` measures only the remaining wait after the main pass; close-up
work overlaps that pass. `video_and_calibration` includes any video download.
For comparable latency measurements, use one match worker while GPU training
and other inference jobs are idle.

Run the equivalence and cancellation regressions with:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_processing_speed.py tests/test_video.py tests/test_dashboard.py -q
```
