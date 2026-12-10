# Local detector comparison — October 31, 2026

Measured on this Windows PC's RTX 3060 (12 GB), using the existing 20 marked broadcast crops:
84 robots across 2025casj, 2026dal, 2026txhou, 2026cosp and 2026cc.

| Shipped weights, inference settings | True positives | False positives | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Previous 1280 input | 64 | 16 | 76.2% | 80.0% | 78.0% |
| Single 1600 input | 65 | 12 | 77.4% | 84.4% | 80.7% |
| New CUDA default, 1280 + 1600 consensus | 67 | 10 | 79.8% | 87.0% | 83.2% |

Matching is maximum-cardinality, one to one, alliance-correct, with a 4-pixel box margin.
Wrong-colour boxes and duplicates count as false positives. The previous evaluator reported 85% precision
for the first row because it allowed duplicates and ignored alliance colour when computing precision.

The two-scale default uses one loaded model. A box with confidence at least 0.5 stands alone; a box
between 0.3 and 0.5 needs an overlapping same-alliance box at the other scale (confidence at least 0.2,
IoU at least 0.3). Cross-scale boxes are merged with class-agnostic NMS at IoU 0.4. Unsupported moderate
boxes remain weak evidence when tracking, allowing continuation but preventing new robot tracks.

The new default improves aggregate precision and recall, but not every event: 2025casj recall falls
from 15/18 to 14/18. There are only four benchmark frames per event. Settings were compared on this
same benchmark, so these gains need confirmation on additional independently marked matches. They are
detector measurements, not measurements of per-team attribution accuracy.

A warmed two-scale detection plus person-filter pass on the 1920×450 Pikes Peak crop took a median
91.8 ms over ten calls while other match jobs were active. This is a single-frame timing check, not
the processing time for an entire match; video decoding, piece tracking and OCR also take time.

A 30-epoch fine-tune on corrected frames (22 training frames weighted six times, six validation frames,
with whole matches separated and all benchmark matches excluded) was also tested. Its two-scale result
was 69 true positives / 15 false positives: 82.1% recall, 82.1% precision, 82.1% F1. It was retained as an
experiment rather than deployed because its precision and F1 were worse than the new default.

Reproduce locally:

```powershell
.venv/Scripts/python.exe scripts/det_eval.py eval models/autoscout-robots.pt --imgsz 1280
.venv/Scripts/python.exe scripts/det_eval.py eval models/autoscout-robots.pt --imgsz 1600
.venv/Scripts/python.exe scripts/det_eval.py eval
.venv/Scripts/python.exe scripts/benchmark_scales.py
```

`data/det_eval/results.json` contains per-frame counts, confidence thresholds, scales and the annotation
file's SHA-256. Legacy results are archived separately. `AUTOSCOUT_MULTISCALE=0` selects single-scale
inference; `AUTOSCOUT_IMGSZ=1280` also reduces the CUDA input size. CPU/MPS keep single-scale inference.

## Complete-match smoke check

Processed the local 1920×1080, 60 fps video for `2026cosp_qm40` with the new CUDA default at 10 Hz robot
detection. It finished in 388.5 seconds while other match jobs were running on the same PC. The result
records its weight path, scales, device and sampling rate. All six teams had bumper-OCR anchors; six
team rows were saved in SQLite and the dashboard match endpoint returned HTTP 200. Team fuel totals
reconciled to the official counts: red 151 and blue 249, with zero human-player fuel in the result.
Reconciliation confirms accounting consistency; it does not independently prove the per-team shares.

## Two-teacher pseudo labels and hard-case copies (not yet measured)

Two things from Team 2102's detector work, reimplemented here. Both change only training, so
processing a match costs the same afterwards.

- **A second teacher.** `autoscout train-robots --arch rtdetr` trains an RT-DETR on the same split
  (saved to `data/models/teachers/`, never deployed). `scripts/build_robot_dataset.py --second
  <that .pt>` then keeps a pseudo-label box when either model is sure (≥ 0.5), when both see it
  (IoU ≥ 0.4, each ≥ 0.16), or when one sees it weakly and something moved inside it
  (`autoscout/train/agreement.py`). The track filter still runs on top.
- **Hard-case copies.** `autoscout train-robots --augment 0.5` writes copies of half the labelled
  frames to `data/datasets/robots_aug`. In each copy, one side of some robots (25-45% of the width) is
  covered with texture from the same frame, and some copies get horizontal motion blur. The side is
  covered, not the bottom, because the class is the alliance and the bumper has to stay partly
  visible. Copies train only with their own training match.

Order on the GPU PC (hours of GPU, once):

```powershell
.venv/Scripts/autoscout.exe train-robots --arch rtdetr --imgsz 1024 --batch 4
# keep the old pseudo labels apart so the two can be compared
Rename-Item data/datasets/robots robots_v1
.venv/Scripts/python.exe scripts/build_robot_dataset.py --second data/models/teachers/<rtdetr>.pt <EVENTS...>
.venv/Scripts/autoscout.exe train-robots --augment 0.5
```

The second teacher runs at 1024, the size above; pass `--second-imgsz` too if you train it at another.

The last step benchmarks the new model against the deployed one on `data/det_eval` and deploys it only if
it is better with no precision or recall regression (`train_robots.promote`). Check 2025 credit
(`scripts/bench2025.py`) before trusting a detector-level gain.
