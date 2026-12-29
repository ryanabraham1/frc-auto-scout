"""Which robot is holding a game piece, from the pieces the wide shot sees and the robots' floor spots.

A large, round piece (2025 ALGAE) is visible on top of the robot that carries it. The video pass
(`BallFinder`) records every round blob of the piece's colour that is not scenery: teal that has stayed
put for seconds is the crowd, pieces resting on field elements or already in a goal. Game logic then
gives each blob to the one robot it sits on (`assign`): with the solved 3D camera, the blob must lie on
the vertical line above that robot's floor spot (within a robot's reach sideways) and be the size a piece
is at that robot's depth. A blob two robots fit about equally well belongs to neither.

A robot that held a piece high and is then seen without it released it there: the shooter of a NET
score is the robot that let go of its piece beside the BARGE just before the score, not whoever stood
closest when it posted.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

HZ = 10.0  # samples per second
SCALE = 0.5  # detection resolution
STILL_S = 5.0  # teal that stays put this long is scenery
STILL_FRAC = 0.85  # ...in at least this share of the samples in that window
STILL_MIN = 20  # samples before anything counts as scenery
MIN_D, MAX_D = 10, 140  # blob diameter, full-frame px
FILL = 0.45  # blob area / its circle's area
ROUND = 0.55  # short side / long side of its box
# Pieces that touch or overlap in the picture (a goal filling up) are one blob: taken apart into discs
TOUCHING = True
ROUND_ONE, FILL_ONE = 0.85, 0.7  # a blob this round, filling this much of its box, is one piece
DISC_MIN, DISCS = 0.6, 4  # the smallest disc of a blob, as a share of its largest; at most this many
REACH = 0.55  # m: how far from the robot's floor spot a held piece can be, sideways
FIT_MAX = 1.0  # piece radii of image distance beyond that reach
FIT_MARGIN = 0.3  # the runner-up robot must fit this much worse
SIZE = (0.6, 1.7)  # observed / expected radius at the robot's depth
Z_MAX = 2.8  # m: a piece can be held no higher (tall arms; floor spots are a few tenths off)
HIGH = 1.0  # m: a piece held at least this high is raised to shoot
# A piece followed down from there was lowered, not let go of (False: any sighting under HIGH counts as empty)
LOWERED = True
LOWER_BAND = 0.15  # m under HIGH that is still raised, once it was (heights are good to about this)
LOWER_STEP, LOWER_MAX = 0.35, 0.5  # m a held piece comes down per sample, and at most between two sightings...
LOWER_GAP = 0.5  # s: ...no farther apart than this; a lower piece than that is another one, on the carpet
NEAR_Z = 0.7  # m: only a blob at least this high on a robot's line can hide whether it holds one up


def _discs(part: np.ndarray) -> list[tuple[float, float, float]]:
    """The discs (x, y, r) a blob of touching round pieces is made of, largest first."""
    d = cv2.distanceTransform(np.pad(part, 1).astype(np.uint8), cv2.DIST_L2, 5)
    yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]
    out: list = []
    while len(out) < DISCS:
        _, r, _, (x, y) = cv2.minMaxLoc(d)
        if r * 2 / SCALE < MIN_D or out and r < DISC_MIN * out[0][2]:
            break
        out.append((x - 1.0, y - 1.0, float(r)))
        d[(xx - x) ** 2 + (yy - y) ** 2 <= (1.2 * r) ** 2] = 0
    return out


class BallFinder:
    """Round blobs of a piece's colour that are not scenery, one frame at a time (in time order)."""

    def __init__(self, hsv_lo, hsv_hi, hz: float = HZ):
        self.lo, self.hi = np.array(hsv_lo), np.array(hsv_hi)
        self.n = max(STILL_MIN, int(round(STILL_S * hz)))
        self.hist: deque = deque()
        self.acc = None
        self.samples: list = []  # [t, x, y, r] full-frame px; r = 0: only marks a frame looked at

    def step(self, t: float, frame: np.ndarray) -> list:
        return self.look(t, cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))

    def look(self, t: float, small: np.ndarray) -> list:
        """One frame already at SCALE."""
        m = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), self.lo, self.hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        coarse = (cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) > 127).astype(np.int16)
        if self.acc is None or self.acc.shape != coarse.shape:
            self.acc, self.hist = np.zeros_like(coarse), deque()
        self.hist.append(coarse)
        self.acc += coarse
        if len(self.hist) > self.n:
            self.acc -= self.hist.popleft()
        still = ((self.acc >= STILL_FRAC * len(self.hist)) & (len(self.hist) >= STILL_MIN)).astype(np.uint8)
        still = cv2.resize(still, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        out = []
        for i in range(1, n):
            x0, y0, w, h, a = st[i]
            if max(w, h) / SCALE < MIN_D:
                continue
            at = slice(y0, y0 + h), slice(x0, x0 + w)
            part = lab[at] == i
            d = max(w, h) / SCALE
            if d <= MAX_D and a / SCALE ** 2 >= FILL * np.pi * (d / 2) ** 2 and min(w, h) >= ROUND * max(w, h):
                if still[at][part].mean() <= 0.6:  # else scenery
                    out.append((cen[i][0], cen[i][1], max(w, h) / 2))
            if not TOUCHING or min(w, h) >= ROUND_ONE * max(w, h) and a >= FILL_ONE * w * h:
                continue
            discs = _discs(part)
            if len(discs) > 1:
                if out and out[-1][0] == cen[i][0]:
                    out.pop()
                yy, xx = np.ogrid[:h, :w]
                out += [(x0 + x, y0 + y, r) for x, y, r in discs
                        if still[at][part & ((xx - x) ** 2 + (yy - y) ** 2 <= r * r)].mean() <= 0.6]
        out = [[round(float(t), 2)] + [round(float(v / SCALE), 1) for v in b] for b in out]
        self.samples.append([round(float(t), 2), -1.0, -1.0, 0.0])  # this time was looked at
        self.samples.extend(out)
        return out

    def array(self) -> np.ndarray:
        return np.array(self.samples, dtype=np.float32).reshape(-1, 4)


def collect(video, t0: float, t1: float, hsv_lo, hsv_hi, hz: float = HZ) -> np.ndarray:
    """The pass on its own (results processed before it existed): [[t, x, y, r]]."""
    finder = BallFinder(hsv_lo, hsv_hi, hz)
    step = max(1, int(round(video.fps / hz)))
    with video.prefetched_frames(t0, t1, step=step) as frames:
        for t, frame in frames:
            finder.step(t, frame)
    return finder.array()


_ZS = np.linspace(0.0, 3.2, 33)


def fit(cam, ball, x: float, y: float, radius_m: float) -> tuple[float, bool, float]:
    """(misfit in piece radii, right size, height) of an image blob (x, y, r px) as a piece held by a robot
    whose floor spot is (x, y) m."""
    bx, by, r = ball
    P = cam.project(np.c_[np.full_like(_ZS, x), np.full_like(_ZS, y), _ZS])
    d = np.hypot(P[:, 0] - bx, P[:, 1] - by)
    k = int(np.argmin(d))
    depth = float(cam.depth(np.array([[x, y, _ZS[k]]]))[0])
    if depth <= 0.5 or _ZS[k] > Z_MAX:
        return 9.0, False, float(_ZS[k])
    f = float(cam.K[0, 0])
    r_exp = f * radius_m / depth
    return max(0.0, d[k] - f * REACH / depth) / r_exp, SIZE[0] <= r / r_exp <= SIZE[1], float(_ZS[k])


def assign(cam, balls, robots: dict, radius_m: float) -> dict:
    """{slot: height of the piece it holds, or -1 when plainly empty} for the robots ({slot: (x, y)});
    a robot left out is unknown this frame. A robot controls one piece at most: pieces and robots pair
    one to one, best fit first. A robot is empty only when no blob at all (of any size: a piece merged
    with something behind it) lies on its line; a piece two robots fit about equally well goes to the
    one without another piece, and if both are free, neither is told empty."""
    from scipy.optimize import linear_sum_assignment

    slots = list(robots)
    if not slots:
        return {}
    F = [[fit(cam, b, *robots[s], radius_m) for s in slots] for b in balls]
    near = {s for j, s in enumerate(slots) for row in F if row[j][0] <= FIT_MAX and row[j][2] >= NEAR_Z}
    out = {s: -1.0 for s in slots if s not in near}
    if not len(balls):
        return out
    cost = np.array([[e if ok and e <= FIT_MAX else 1e3 for e, ok, _ in row] for row in F])
    rows, cols = linear_sum_assignment(cost)
    for i, j in zip(rows, cols):
        if cost[i, j] >= 1e3:
            continue
        rivals = [k for k in range(len(slots)) if k != j and cost[i, k] - cost[i, j] < FIT_MARGIN]
        if rivals and all(slots[k] not in out and k not in cols for k in rivals):
            continue  # this piece could be a free rival's just as well: nobody is sure of it
        out[slots[j]] = F[i][j][2]
    return out


def holding(cam, balls: np.ndarray, tracks: dict, radius_m: float, tol: float = 0.06, exclude=()) -> dict:
    """{slot: [[t, z]]} at the sample times the robot was seen and its hands are known: z = height of the
    piece it holds, -1 = none. tracks: slot -> [(t, x, y, observed, box)]. exclude: 3D boxes
    ((x0, y0, z0), (x1, y1, z1)) of goals: a blob in one has been scored, not held."""
    if cam is None or balls is None or not len(balls):
        return {}
    hulls = [cv2.convexHull(cam.project(np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1])
                                                    for z in (a[2], b[2])])).astype(np.float32)) for a, b in exclude]
    if hulls:
        keep = np.array([r <= 0 or not any(cv2.pointPolygonTest(h, (float(x), float(y)), False) >= 0 for h in hulls)
                         for _, x, y, r in balls], bool)
        balls = balls[keep]
    rows = {s: np.array([(r[0], r[1], r[2]) for r in rr if r[3]], dtype=float).reshape(-1, 3) for s, rr in tracks.items()}
    out = {s: [] for s in rows}
    B = balls[np.argsort(balls[:, 0], kind="stable")]
    times = np.unique(B[:, 0])
    starts, ends = np.searchsorted(B[:, 0], times, "left"), np.searchsorted(B[:, 0], times, "right")
    for t, a, b in zip(times, starts, ends):
        robots = {}
        for s, r in rows.items():
            if len(r):
                i = int(np.argmin(np.abs(r[:, 0] - t)))
                if abs(r[i, 0] - t) <= tol:
                    robots[s] = (r[i, 1], r[i, 2])
        seen = B[a:b]
        for s, z in assign(cam, seen[seen[:, 3] > 0, 1:4], robots, radius_m).items():
            out[s].append([round(float(t), 2), round(float(z), 2)])
    return out


def _comes_down(was: tuple, now: tuple) -> bool:
    """Is the piece sighted at `now` (t, z) the one held at `was`, no higher than HIGH any more?"""
    (t0, z0), (t, z) = was, now
    return (LOWERED and z >= 0 and t - t0 <= LOWER_GAP
            and z0 - z <= min(LOWER_MAX, LOWER_STEP * max(1.0, (t - t0) * HZ)))


def releases(samples: list, gap: float = 0.8, hold_min: float = 0.25, gone_n: int = 3, gone_win: float = 2.5,
             high: float = HIGH) -> list[tuple[float, float]]:
    """[(t_first, t_last)] of each spell a robot held a piece at least `high` m up and was then seen without
    it (`gone_n` empty sightings within `gone_win` s, before holding one again). A piece that comes down in
    its hands (`_comes_down`) is still held: letting go of it down there is no release from up high."""
    out, run, held, down = [], None, None, False  # held: (t, z) of the piece's last sighting; down: it was lowered
    for i, (t, z) in enumerate(samples):
        if z >= high:
            run = [t, t] if run is None or t - run[1] > gap else [run[0], t]
            held, down = (t, z), False
            continue
        if run is None:
            continue
        if _comes_down(held, (t, z)):
            held = (t, z)
            if z >= high - LOWER_BAND and not down:
                run[1] = t
            else:
                down = True
            continue
        gone = 0
        for t2, z2 in samples[i:]:
            if t2 > held[0] + gone_win or z2 >= high or _comes_down(held, (t2, z2)):
                break
            gone += 1
        if gone >= gone_n:
            if run[1] - run[0] >= hold_min and not down:
                out.append((run[0], run[1]))
            run = None
    return out
