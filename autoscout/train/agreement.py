"""A pseudo-label teacher made of two detectors of different architectures (data engine, pseudo_label.py).

One teacher misses the robots it was never good at, so its pseudo labels teach the student to miss them
too. A second model of another family (RT-DETR beside YOLO) misses different robots. A box is kept when

  * either model is sure of it (conf >= SURE), or
  * both see it (IoU >= AGREE_IOU, each conf >= LOW), or
  * one model sees it weakly (LOW <= conf < SURE) and something moved inside it since the previous frame
    (a robot driving; a still blob of the right colour is more often a bumper-coloured field element).

The track filter in pseudo_label.robot_tracks still runs on top: a kept box only becomes a label if it
belongs to a long, sometimes-confident, moving track. The idea follows Team 2102's det_v5 label builder;
this is our own implementation.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..vision.detect import Det, iou, nms_merge

SURE = 0.5
LOW = 0.16
AGREE_IOU = 0.4
MOTION_PX = 18  # grey-level change that counts as motion
MOTION_FRAC = 0.04  # share of a box's pixels that must have changed


def moved(prev: np.ndarray | None, cur: np.ndarray, d: Det) -> bool:
    """Did something move inside the box between the two frames?"""
    if prev is None or prev.shape != cur.shape:
        return False
    H, W = cur.shape[:2]
    x0, y0, x1, y1 = max(0, int(d.x0)), max(0, int(d.y0)), min(W, int(d.x1)), min(H, int(d.y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    a = cv2.cvtColor(prev[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cur[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float((cv2.absdiff(a, b) > MOTION_PX).mean()) >= MOTION_FRAC


def combine(a: list[Det], b: list[Det], prev: np.ndarray | None, cur: np.ndarray) -> list[Det]:
    """The kept boxes of two models' detections in one frame (rules in the module docstring)."""
    keep: list[Det] = []
    used_b: set[int] = set()
    for d in a:
        best, j = 0.0, -1
        for k, e in enumerate(b):
            v = iou(d, e)
            if v > best:
                best, j = v, k
        if j >= 0 and best >= AGREE_IOU and min(d.conf, b[j].conf) >= LOW:
            used_b.add(j)
            e = b[j]
            keep.append(Det((d.x0 + e.x0) / 2, (d.y0 + e.y0) / 2, (d.x1 + e.x1) / 2, (d.y1 + e.y1) / 2,
                            max(d.conf, e.conf), d.alliance or e.alliance))
        elif d.conf >= SURE or (d.conf >= LOW and moved(prev, cur, d)):
            keep.append(d)
    for k, e in enumerate(b):
        if k not in used_b and (e.conf >= SURE or (e.conf >= LOW and moved(prev, cur, e))):
            keep.append(e)
    return nms_merge(keep)


class AgreementTeacher:
    """Callable like a detector, `teacher(frame, conf=...) -> [Det]`, for pseudo_label.label_clip. It
    remembers the previous frame for the motion rule; call reset() between clips."""

    def __init__(self, first, second):
        self.first, self.second = first, second
        self.prev = None
        self.raw: list[Det] = []  # every box either model gave for the last frame, kept or not

    def reset(self) -> None:
        self.prev = None

    def __call__(self, frame: np.ndarray, conf: float | None = None) -> list[Det]:
        lo = min(LOW, conf) if conf is not None else LOW
        a, b = self.first(frame, conf=lo), self.second(frame, conf=lo)
        # a teacher that is itself a pair passes on what its own two models saw
        self.raw = [*getattr(self.first, "raw", a), *getattr(self.second, "raw", b)]
        out = combine(a, b, self.prev, frame)
        self.prev = frame
        return out
