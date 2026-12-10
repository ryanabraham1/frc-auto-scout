"""Extra training copies of labelled robot frames with the two things that make 2025 robots hard to see.

* Partly hidden robots: at the REEF a partner or the REEF itself covers part of a robot, and the detector
  drops it. A band of texture from elsewhere in the same frame is pasted over one side of a robot (25-45%
  of its width), and the label keeps the whole robot. A side band, not a bottom one: the class is the
  alliance, and hiding the whole bumper would teach the model to guess the colour.
* Motion blur: robots driving off the line in AUTO smear sideways. The whole frame is blurred along a
  random near-horizontal direction.

Copies go to data/datasets/robots_aug as <stem>_aug<k>; train_robots.split keeps every copy with its
source match, so a validation match's copies are never trained on, and never validates on a copy.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from .. import config

AUG_DIR = config.DATA_DIR / "datasets" / "robots_aug"
OCCLUDE_P = 0.5  # chance each robot in a copy is partly covered
OCCLUDE_FRAC = (0.25, 0.45)  # share of its width
BLUR_P = 0.5  # chance a copy is motion blurred
BLUR_PX = (7, 17)  # blur length


def read_labels(path: Path, W: int, H: int) -> list[tuple[int, float, float, float, float]]:
    """[(class, x0, y0, x1, y1)] in pixels from a YOLO label file."""
    out = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
        out.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def occlude(img: np.ndarray, box, rng: random.Random) -> None:
    """Cover one side of a box with a patch of the same frame taken from away from it (in place)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 8 or bh < 8:
        return
    pw = max(2, int(bw * rng.uniform(*OCCLUDE_FRAC)))
    px0 = x0 if rng.random() < 0.5 else x1 - pw
    for _ in range(10):  # a source patch that does not overlap the box
        sx, sy = rng.randint(0, max(0, W - pw)), rng.randint(0, max(0, H - bh))
        if sx + pw <= x0 or sx >= x1 or sy + bh <= y0 or sy >= y1:
            img[y0:y1, px0:px0 + pw] = img[sy:sy + bh, sx:sx + pw]
            return


def motion_blur(img: np.ndarray, rng: random.Random) -> np.ndarray:
    n = rng.randint(*BLUR_PX)
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(-20, 20), 1.0)
    k = cv2.warpAffine(k, M, (n, n))
    return cv2.filter2D(img, -1, k / max(float(k.sum()), 1e-6))


def augment_one(img: np.ndarray, labels: list, rng: random.Random) -> np.ndarray | None:
    """A changed copy of a labelled frame, or None when nothing was changed."""
    out = img.copy()
    changed = False
    for _c, *box in labels:
        if rng.random() < OCCLUDE_P:
            occlude(out, box, rng)
            changed = True
    if rng.random() < BLUR_P:
        out = motion_blur(out, rng)
        changed = True
    return out if changed else None


def build(sources: list[Path], out: Path = AUG_DIR, frac: float = 0.5, seed: int = 0) -> int:
    """Write augmented copies of `frac` of the labelled frames in the source datasets; returns how many.
    Copies from an earlier run are removed first: their labels may have been corrected since."""
    rng = random.Random(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for old in [*(out / "images").glob("*_aug*.jpg"), *(out / "labels").glob("*_aug*.txt")]:
        old.unlink()
    n = 0
    for src in sources:
        for p in sorted((src / "images").glob("*.jpg")):
            lab = src / "labels" / f"{p.stem}.txt"
            if not lab.exists() or rng.random() >= frac:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            labels = read_labels(lab, img.shape[1], img.shape[0])
            if not labels:
                continue
            aug = augment_one(img, labels, rng)
            if aug is None:
                continue
            stem = f"{p.stem}_aug0"
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / f"{stem}.txt").write_text(lab.read_text())
            n += 1
    return n
