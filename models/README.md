# Shipped models

## `autoscout-robots.pt`

The robot detector: one box per robot, classed `red_robot` or `blue_robot` by its bumpers. YOLO26-L,
half precision, run once per frame at 1280 pixels.

It starts from `det_v4_yolo26l_synth`, the detector of FRC Team 2102's vision scorer
(<https://github.com/Paradox2102/frc-vision-scorer>, AGPL-3.0). Its head was changed to the two alliance
classes (`autoscout.train.train_robots.alliance_head`) and it was fine-tuned for 6 epochs on our own
broadcast footage (labelled by two detectors agreeing, robots nobody labelled painted out) and on frames
from our simulator, with `scripts/train_mixed.py`. Training and inference use Ultralytics YOLO
(<https://github.com/ultralytics/ultralytics>, AGPL-3.0).

Because it derives from both, **this file is licensed under AGPL-3.0**. Thanks to Team 2102 for publishing
their model, and their hand-tracked matches, which are what this one is measured on:

| detector, on 1,319 hand-marked frames of 4 matches | robots found | boxes that are a robot |
|---|---|---|
| our previous model (YOLO11n, two scales) | 72.9% | 93.9% |
| Team 2102's `det_v4_yolo26l_synth` | 82.6% | 89.4% |
| this model | 88.8% | 91.7% |

To put a newly trained model here: `train_robots.pack(weights, out, imgsz=..., multiscale=...)`, which drops
the optimizer, halves the precision, removes the training machine's paths and records how to run it.

## `reef-branches-2025.pt`

The 2025 branch occupancy classifier is the existing Silicon Valley all-match SpotNet checkpoint
from `scripts/spot_states.py train 2025casj`. It reads calibrated 40-pixel patches of the wide
shot and REEF close-up and estimates whether a branch holds a coral. It does not predict a team.
Fresh 2025 runs with coral observations use an installed event model first, then this checkpoint.
For evaluation at Silicon Valley, use the fold-specific scans so the model has not trained on
the evaluated match. Do not evaluate the all-match checkpoint as a held-out model at its source event.

## `fuel-middles.pt`

Marks the middle of every 2026 FUEL in the wide shot (`autoscout/vision/floor_fuel.py`). Ours: a small U-net taught on
real balls cut out of 22 match videos of six events and laid in random piles on frames of those videos, so that every
middle is known, and on the balls of six matches FRC Vision Scout simulated and published. No event with the held-out
matches in it (Einstein's video, three simulated matches) was used.

## `headings.pt` and `headings-fronts.json`

Two networks of 545,512 weights that say which way a robot faces from one small picture of it (one for the
wide shot, one for the side cameras), and which side of a team's robot is its front. Both are from FRC Vision
Scout by Jonathan Norris (<https://github.com/jonathannorris/frc-vision-scout>, its `headings_r102.pt` and
`team_fronts.json`, reduced to the fields we use, with 2026cmptx added to the events whose fronts are known:
Einstein is played by robots of the eight divisions). MIT licensed, copyright (c) 2026 Jonathan Norris:
`licenses/headings-MIT.txt`. Used by `autoscout/vision/headings.py`, for 2026 only: they were taught on that
game's robots.
