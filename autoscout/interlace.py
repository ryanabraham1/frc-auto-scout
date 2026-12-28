"""Interlaced pictures inside a video of full frames: found once per video, and undone in every frame read.

Some broadcasts weave a camera's two half pictures into one frame: the even rows show one instant, the odd rows
the next, 1/60 s later. Whatever moves is then striped, and a number on a moving bumper cannot be read. In 2026
the Curie division was broadcast that way.

The measure (`row_comb`) and the repair (`undo`, the method of FFmpeg's bwdif filter) are FRC Vision Scout's
(interlace.py, https://github.com/jonathannorris/frc-vision-scout, MIT, Copyright (c) 2026 Jonathan Norris; the
licence is models/licenses/bumper-reader-MIT.txt). Where the rows stand still they are left as they are; an odd row
is made anew only where the picture moves. The frames before and after are needed for that, so a video that has
woven rows reads the neighbours of every frame it hands out (video.Video). Others are read as before."""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

COMB = 1.0  # about 0.5 for a normal picture, over 1.5 for a woven one
PLAIN = 0.8  # a few pairs of frames under this settle that a picture is a normal one
PAIRS, FEW = 14, 4  # pairs of frames looked at; how many are enough for a plain picture
THREADS, BANDS = 4, 3  # threads a frame is worked on with; parts of a picture done side by side
STILL = 8  # grey levels of change between the frames below which a place counts as standing still

_woven: dict[str, tuple] = {}  # video path -> its woven rows
_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("AUTOSCOUT_DEINTERLACE", "1") != "0"


def rows_of(path: str) -> tuple[tuple[int, int], ...]:
    """The rows of this video `find` found woven: () until it has looked."""
    return _woven.get(str(path), ())


def row_comb(a: np.ndarray, b: np.ndarray) -> float:
    """How striped the moving parts of picture `b` are (`a`: the frame before): how far a row is from the next
    rows, over how far it is from the rows after them. nan without enough movement."""
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a, b))
    moving = abs(a - b)[2:-2] > 25
    if moving.sum() < 500:
        return float("nan")
    near = abs(b[2:-2] - 0.5 * (b[1:-3] + b[3:-1]))[moving].sum()
    return float(near / max(abs(b[2:-2] - 0.5 * (b[:-4] + b[4:]))[moving].sum(), 1e-6))


def find(video, parts: dict, t0: float, t1: float) -> dict[str, float | None]:
    """Measure each camera picture in the frame ({name: (y0, y1)}) between t0 and t1 s of an open Video, and have
    every reader of the file undo the woven ones from here on. Returns the measured combs."""
    if not enabled() or not parts:
        return {}
    got: dict[str, list] = {name: [] for name in parts}
    order = np.random.default_rng(0).permutation(np.linspace(t0, t1, PAIRS))  # the first few span the match too
    done = lambda v: len(v) >= FEW and max(v) < PLAIN  # noqa: E731
    for t in order:
        if all(done(v) for v in got.values()):
            break
        video.cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        (ok, a), (ok2, b) = video.cap.read(), video.cap.read()
        if ok and ok2:
            for name, (y0, y1) in parts.items():
                if np.isfinite(c := row_comb(a[y0:y1], b[y0:y1])):
                    got[name].append(c)
    combs = {name: round(float(np.median(v)), 2) if len(v) >= FEW else None for name, v in got.items()}
    with _lock:
        _woven[str(video.path)] = tuple(sorted({tuple(parts[n]) for n, c in combs.items() if c is not None and c > COMB}))
    return combs


def _odd_rows(e: np.ndarray, e0: np.ndarray, e2: np.ndarray, odd0: np.ndarray, odd1: np.ndarray) -> np.ndarray:
    """The odd rows at the instant of the even ones. e, e0, e2: the even rows of this frame, the one before and the one after; odd0, odd1: the odd rows
    of the frame before and of this one."""
    n, w = e.shape[:2]
    below = lambda a: np.concatenate([a[1:], a[-1:]])         # noqa: E731 - the next row of the same half picture
    d0, d2, t0 = cv2.absdiff(e0, e), cv2.absdiff(e2, e), cv2.absdiff(odd0, odd1)
    still = cv2.addWeighted(odd0, 0.5, odd1, 0.5, 0)
    diff = cv2.max(cv2.max(cv2.addWeighted(d0, 0.5, below(d0), 0.5, 0), cv2.addWeighted(d2, 0.5, below(d2), 0.5, 0)), cv2.convertScaleAbs(t0, alpha=0.5))
    e1 = below(e)
    off = cv2.max(cv2.subtract(still, cv2.max(e, e1)), cv2.subtract(cv2.min(e, e1), still))      # the mean of two instants that fits neither neighbour
    b, g, r = cv2.split(cv2.max(diff, off))
    q = np.flatnonzero(cv2.max(cv2.max(b, g), r) > STILL)
    if len(q):
        y, x = q // w, q % w
        row = {k: np.clip(y + k, 0, n - 1) * w + x for k in (-2, -1, 1, 2)}
        row[0] = q
        flat = {id(a): a.reshape(-1, 3) if a.flags.c_contiguous else np.ascontiguousarray(a).reshape(-1, 3) for a in (e, odd0, odd1, diff, t0)}
        at = lambda a, k: flat[id(a)].take(row[k], 0).astype(np.int16)            # noqa: E731
        c, f, c3, f3 = at(e, 0), at(e, 1), at(e, -1), at(e, 2)                    # the even rows above and below the odd row
        p2 = {k: at(odd0, k) + at(odd1, k) for k in (-2, -1, 0, 1, 2)}
        d, dif = p2[0] >> 1, at(diff, 0)
        up2, dn2, dc, de = (p2[-1] >> 1) - c, (p2[1] >> 1) - f, d - c, d - f
        most = np.maximum(np.maximum(de, dc), np.minimum(up2, dn2))
        least = np.minimum(np.minimum(de, dc), np.maximum(up2, dn2))
        lim = np.maximum(np.maximum(dif, least), -most)
        v = (c + f).astype(np.float32) * (5077 / 8192) - (c3 + f3).astype(np.float32) * (981 / 8192)
        edge = np.flatnonzero((np.abs(c - f) > at(t0, 0)).any(1))
        if len(edge):
            part = lambda a: a[edge].astype(np.float32)                              # noqa: E731
            sharp = ((part(p2[0]) * 5570 - (part(p2[-1]) + part(p2[1])) * 3801 + (part(p2[-2]) + part(p2[2])) * 1016) * (0.25 / 8192)
                     + part(c + f) * (4309 / 8192) - part(c3 + f3) * (213 / 8192))
            v[edge] = np.where(np.abs(c[edge] - f[edge]) > at(t0, 0)[edge], sharp, v[edge])
        v = np.minimum(np.maximum(v, d - lim), d + lim)
        still.reshape(-1, 3)[q] = np.clip(v, 0, 255)
    return still


@lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(THREADS, thread_name_prefix="interlace")


def undo(before: np.ndarray, frame: np.ndarray, after: np.ndarray, rows: tuple) -> np.ndarray:
    """`frame` with these rows as they were at the instant of its even rows (a copy). before, after: the
    frames next to it in the file, the frame itself where there is none."""
    if not rows:
        return frame
    out, jobs = frame.copy(), []
    for y0, y1 in rows:
        y0 += y0 % 2  # an even row first, as the weaving counts from the frame's top
        n = (y1 - y0) // 2
        cut = [n * i // BANDS for i in range(BANDS + 1)] if n >= 40 * BANDS else [0, n]
        jobs += [(y0, n, a, b) for a, b in zip(cut, cut[1:])]

    def band(j):
        y0, n, a, b = j
        lo, hi = max(0, a - 3), min(n, b + 3)  # the method looks two rows of a half picture up and down
        even, odd = slice(y0 + 2 * lo, y0 + 2 * hi, 2), slice(y0 + 2 * lo + 1, y0 + 2 * hi, 2)
        out[y0 + 2 * a + 1:y0 + 2 * b:2] = _odd_rows(frame[even], before[even], after[even], before[odd], frame[odd])[a - lo:b - lo]

    list(_pool().map(band, jobs))
    return out
