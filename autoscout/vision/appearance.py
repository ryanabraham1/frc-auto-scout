"""Robot appearance: features of robot crops, and a per-event bank of what each team looks like.

A robot looks the same in every match of an event, so every robot a person labels (and every
robot confirmed by a bumper read) is remembered per event. Unlabelled tracklets in later matches
are then compared with the bank, which turns "who is this?" from guesswork into a lookup.
"""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

from .. import config

BANK_DIR = config.DATA_DIR / "appearance"
MAX_PER_TEAM = 400
# What turns a robot crop into a feature, beside the colour histogram:
#   "detector"  the robot detector's own backbone (YOLO embed): trained to find robots, not to tell them apart
#   "dinov2"    DINOv2 ViT-S/14 (torch.hub facebookresearch/dinov2, ~90 MB, downloaded once): a general
#               image model whose features separate similar-looking objects much better
# Features of different backbones never mix: each has its own event bank. Saved tracklets carry the
# feature they were processed with; scripts/reembed_appearance.py recomputes them from the video.
BACKBONE = "detector"
DINO_SIZE = 112  # px input (a multiple of the 14 px patch); appearance crops are 96 px


def _hist(crop: np.ndarray) -> np.ndarray:
    """Colour of the robot body (top 65% of the box, above the bumper), hue x saturation, plus
    a coarse brightness histogram for black / silver robots."""
    body = crop[: int(0.65 * crop.shape[0])]
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 6], [0, 180, 0, 256]).flatten()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    f = np.concatenate([h / max(h.sum(), 1), 0.5 * v / max(v.sum(), 1)])
    return np.sqrt(f)  # Hellinger: cosine of sqrt-histograms ~ Bhattacharyya similarity


@functools.lru_cache(maxsize=1)
def _dino():
    import torch

    from .bumper_ocr import _ssl_certs

    _ssl_certs()
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
    dev = "cuda" if config.device() == "cuda" else "cpu"
    return m.to(dev), dev


def _dino_embed(crops: list[np.ndarray]) -> list[np.ndarray]:
    """Unit-length DINOv2 class-token features (384) of BGR crops."""
    import torch

    m, dev = _dino()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 128):
            x = np.stack([(cv2.cvtColor(cv2.resize(c, (DINO_SIZE, DINO_SIZE), interpolation=cv2.INTER_CUBIC),
                                        cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - mean) / std
                          for c in crops[i: i + 128]])
            e = m(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(dev)).float().cpu().numpy()
            out += list(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return out


def features(crops: list[np.ndarray], model=None, backbone: str | None = None) -> np.ndarray:
    """(n, D) unit-length features: backbone embedding (BACKBONE) and colour histogram, concatenated."""
    if not crops:
        return np.zeros((0, 0), np.float32)
    backbone = backbone or BACKBONE
    if backbone == "dinov2":
        embs = _dino_embed(crops)
    else:
        if model is None:
            from ultralytics import YOLO

            from .detect import find_weights

            model = YOLO(str(find_weights()))
        embs = []
        for i in range(0, len(crops), 64):
            for e in model.embed(crops[i: i + 64], imgsz=crops[0].shape[0], verbose=False):
                e = e.float().cpu().numpy()
                embs.append(e / (np.linalg.norm(e) + 1e-9))
    hists = [_hist(c) for c in crops]
    hists = [h / (np.linalg.norm(h) + 1e-9) for h in hists]
    f = np.hstack([np.array(embs), np.array(hists)]).astype(np.float32)
    return f / np.sqrt(2.0)


def mean_unit(f: np.ndarray) -> np.ndarray:
    m = f.mean(0)
    return m / (np.linalg.norm(m) + 1e-9)


# ---- per-event bank ------------------------------------------------------------------------------
def _size(p: Path) -> int | None:
    """Feature length a bank file holds; None when it is missing or empty."""
    if not p.exists():
        return None
    with np.load(p) as z:
        return next((int(z[k].shape[1]) for k in z.files if k.startswith("t") and len(z[k])), None)


def _path(event_key: str, size: int | None = None) -> Path:
    """The event's bank file. A file holds features of one length (one detector): when the event's file
    holds another length, features of length `size` are kept in a file of their own beside it."""
    stem = event_key if BACKBONE == "detector" else f"{event_key}_{BACKBONE}"
    p = BANK_DIR / f"{stem}.npz"
    if size and _size(p) not in (None, size):
        return BANK_DIR / f"{stem}_{size}.npz"
    return p


def _load(event_key: str, size: int | None = None) -> dict[int, tuple[np.ndarray, list[str]]]:
    p = _path(event_key, size)
    if not p.exists():
        return {}
    with np.load(p) as z:
        return {int(k[1:]): (z[k], list(z["k" + k[1:]])) for k in z.files if k.startswith("t")}


def load_bank(event_key: str, size: int | None = None) -> dict[int, np.ndarray]:
    """{team: (n, D) features} of the event's identified robots; `size` is the feature length in use."""
    return {t: f for t, (f, _) in _load(event_key, size).items() if len(f)}


def add_to_bank(event_key: str, examples: dict[int, list[tuple[str, np.ndarray]]]) -> None:
    """Remember identified tracklets as {team: [(key, feature)]}, key = "match:tracklet". A key seen
    before replaces its old entry under any team (a robot relabelled moves), and each team keeps its
    most recent MAX_PER_TEAM."""
    from filelock import FileLock

    BANK_DIR.mkdir(parents=True, exist_ok=True)
    # matches of one event can process in parallel: read-modify-write the bank one at a time
    with FileLock(str(_path(event_key)) + ".lock"):  # one lock for the event, whichever file is written
        _add_to_bank(event_key, examples)


def _add_to_bank(event_key: str, examples: dict[int, list[tuple[str, np.ndarray]]]) -> None:
    size = next((len(e) for ex in examples.values() for _, e in ex), None)
    bank = _load(event_key, size)
    new_keys = {k for ex in examples.values() for k, _ in ex}
    out = {}
    for team in set(bank) | set(examples):
        f, keys = bank.get(team, (np.zeros((0, 0), np.float32), []))
        keep = [i for i, k in enumerate(keys) if k not in new_keys]
        rows = [f[i] for i in keep] + [e for _, e in examples.get(team, [])]
        ks = [keys[i] for i in keep] + [k for k, _ in examples.get(team, [])]
        if rows:
            out[team] = (np.array(rows[-MAX_PER_TEAM:], np.float32), ks[-MAX_PER_TEAM:])
    arrays = {}
    for t, (f, ks) in out.items():
        arrays[f"t{t}"], arrays[f"k{t}"] = f, np.array(ks)
    path = _path(event_key, size)
    tmp = path.with_suffix(".tmp.npz")  # replace in one step so readers never see half a file
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def similarity(emb: np.ndarray, bank: dict[int, np.ndarray], teams: list[int], k: int = 5) -> dict[int, float]:
    """Mean cosine similarity of `emb` to its k nearest bank examples of each team."""
    out = {}
    for t in teams:
        B = bank.get(t)
        if B is None or not len(B) or B.shape[1] != len(emb):
            continue
        s = np.sort(B @ emb)[::-1][:k]
        out[t] = float(s.mean())
    return out
