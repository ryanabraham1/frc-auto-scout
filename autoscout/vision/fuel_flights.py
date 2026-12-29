"""Every FUEL in the air: which robot launched it, from where, along which path, and where it came down (2026).

One camera gives only the direction of a ball. But a launched ball falls with a known gravity, and it left a robot whose
place is known. Together they fix its path in metres, also inside a stream of a dozen balls a second:

  1. link      marks of the balls' middles (floor_fuel.Finder), picture by picture, into short smooth pieces. Balls that
               lie still are left out first.
  2. solve     each piece is an arc under gravity and drag. For every robot and every moment it could have left that
               robot, the arc through the robot's shooter that fits the marks best is worked out at once (linear), and
               the best few are refined in the picture.
  3. grow      the arc says where the ball was before and after the piece: marks along it join, and it is solved again.
  4. choose    arcs are taken best first, each mark belongs to one ball. What is left is searched again, starting from
               the arcs each robot was seen to shoot around that moment (streams).
  5. land      the arc is followed into a HUB's opening or down to the carpet.

    flights = find(marks, cam, robots, fps)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

G, DRAG = 9.81, 0.0232  # m/s2; 1/m, air drag of a FUEL (its size and weight; flight3d.DRAG)
R = 0.075  # m, a ball's radius


class Film(float):
    """Pictures a second, for a video whose pictures do not all show what their number says: a stream repeats a picture
    and then goes on where it should be. behind (n,): how old each picture is, in pictures; one that only repeats the
    picture before it is not there."""

    def __new__(cls, fps, behind=None):
        self = super().__new__(cls, fps)
        self.behind = np.asarray(behind, float) if behind is not None and np.any(behind) else None
        self.there = None if self.behind is None else self.behind < REPEATED
        return self


REPEATED = 0.9  # pictures


def when(fps, F):
    """The moments (in pictures) at which the pictures F were taken."""
    behind = getattr(fps, "behind", None)
    return F if behind is None else F - behind[np.clip(np.asarray(F).astype(int), 0, len(behind) - 1)]


# ---------------------------------------------------------------------------------------------- 1. marks into pieces
FAR = 1000.0  # px between two pictures in the search tree: marks of another picture are never near
WORKERS = 4  # threads of a search; more only wait for each other when the computer is busy


def tree_of(M: np.ndarray) -> cKDTree:
    return cKDTree(np.c_[M[:, 1:3], M[:, 0] * FAR], balanced_tree=False, compact_nodes=False)


def moving(M: np.ndarray, near: float = 1.6, steps=(-6, -3, 3, 6)) -> np.ndarray:
    """Which marks (picture, x, y, ...) are not a ball lying still: one that lies still is there before and after."""
    if not len(M):
        return np.zeros(0, bool)
    tree = tree_of(M)
    seen = [np.isfinite(tree.query(np.c_[M[:, 1:3], (M[:, 0] + s) * FAR], distance_upper_bound=near, workers=WORKERS)[0]) for s in steps]
    return ~(((seen[0] | seen[1]) & (seen[2] | seen[3])) | (seen[0] & seen[1]) | (seen[2] & seen[3]))


def link(Q: np.ndarray, fastest: float, fall: float, gate: float = 3.5, first: float = 4.5, blur: float = 0.06, least: int = 5,
         most: int = 14, close: int = 8, rounds: int = 4, fps: float = 30.0) -> np.ndarray:
    """Smooth pieces of moving marks: (n, most) indices into Q, -1 after the end. Two marks in neighbouring pictures say
    where the third is; from there each piece is carried on, one picture without its mark allowed at a time. Threes that
    ended up in no piece (a stray mark before them led astray) are tried again as a beginning."""
    if len(Q) < least:
        return np.zeros((0, most), int)
    tree, xy, f = tree_of(Q), Q[:, 1:3].astype(np.float64), Q[:, 0].astype(np.float64)

    w = when(fps, f)

    def at(uv, ff, r):
        d, i = tree.query(np.c_[uv, ff * FAR], distance_upper_bound=float(np.max(r)) if len(uv) else 1.0, workers=WORKERS)
        return np.where(d < r, i, -1)
    d, j = tree.query(np.c_[xy, (f + 1) * FAR], k=close, distance_upper_bound=fastest, workers=WORKERS)
    i, k = np.nonzero(np.isfinite(d))
    A, B = i, j[i, k]
    g = np.array([0.0, fall])
    one, two = (w[B] - w[A])[:, None], (when(fps, f[B] + 1) - w[B])[:, None]
    C = at(xy[B] + (xy[B] - xy[A]) * two / one + g * two * (one + two) / 2, f[B] + 1, first + blur * d[i, k])
    ok = C >= 0
    A, B, C = A[ok], B[ok], C[ok]
    m = len(Q)
    head, out = A * m + B, []
    left = np.ones(len(A), bool)
    for _ in range(rounds):
        start = left & ~np.isin(head, (B * m + C)[left])  # not the going on of an earlier three
        if not start.any():
            break
        left &= ~start
        T = np.full((int(start.sum()), most), -1)
        T[:, 0], T[:, 1], T[:, 2] = A[start], B[start], C[start]
        n = np.full(len(T), 3)
        live = np.arange(len(T))
        while len(live):
            a, b, c = (T[live, n[live] - q] for q in (3, 2, 1))
            # speed from the last three, gravity known
            v = (xy[c] - xy[a]) / (w[c] - w[a])[:, None]
            v = v + g * ((w[c] - w[a]) / 2)[:, None]
            r = gate + blur * np.hypot(v[:, 0], v[:, 1])
            on = lambda c, v, k: xy[c] + v * (q := when(fps, f[c] + k) - w[c])[:, None] + g * (q ** 2 / 2)[:, None]  # noqa: E731
            go = at(on(c, v, 1), f[c] + 1, r)
            lost = go < 0
            if lost.any():
                go[lost] = at(on(c[lost], v[lost], 2), f[c[lost]] + 2, r[lost])
            ok = go >= 0
            live = live[ok]
            T[live, n[live]] = go[ok]
            n[live] += 1
            live = live[n[live] < most]
        T = T[n >= least]
        out.append(T)
        a, b = T[:, :-1].ravel(), T[:, 1:].ravel()
        left &= ~np.isin(head, (a * m + b)[(a >= 0) & (b >= 0)])
    return np.concatenate(out)


# ---------------------------------------------------------------------------------------------- 2. arcs
RELEASE_Z, RELEASE_SZ = 0.57, 0.12  # m, where a shooter lets go of a ball, and how much that differs between robots
RELEASE_SXY = 0.33  # m, from the robot's middle (and what its tracked place is off)
RISE, RISE_S = 6.0, 1.6  # m/s, how fast a ball leaves upward
LEAST_RISE = 3.9  # m/s: a slower one stays under 1.4 m, as balls do that bounce on the carpet or off a HUB
FASTEST_OUT, FASTEST_UP = 11.0, 9.5  # m/s over the carpet, and up
LEADS = np.r_[np.arange(0, 6), np.arange(6, 27, 2)]  # pictures between the launch and the first mark
ALLIANCES = ("red", "blue")
HUBS = np.array([(11.914, 4.035), (4.626, 4.035)])
HUB_Z, HUB_R, RIM = 1.83, 0.60, 0.80  # m, a HUB's opening, and how far out a ball still touches it
FIELD = (16.54, 8.07)
PX = 2.0  # px, how far marks are off (some of it the same way all along an arc)
OWN = (11.319 - 0.45, 5.222 + 0.45)  # m: red robots right of the first, blue ones left of the second may shoot at their HUB
AIM, AIM_SOFT = 0.3, 0.8  # m, how close to the middle of its HUB a robot's shots come, and from where on that is no longer asked
NOT_THEIRS = 25.0  # chi2: robots do not shoot at the other alliance's HUB; one that defends there stands beside the one that does
SIDE = np.array([0, 0, 0, 1, 1, 1, 0, 1])  # alliance of each robot, and of the human players
THROWN_FROM, THROWN_SD, THROWN_Z = np.array([(18.6, 7.9), (-2.1, 0.15)]), 0.6, 1.75  # m; under THROWN_Z a thrown ball was not there yet
DOWN = np.array([0.0, 0.0, -G])
UNIT = np.eye(3) * 1e-3


@dataclass
class Robots:
    """Where the robots are, picture by picture: xy (n, 6, 2) m and sd (n, 6) m, how far a launch may be from there.
    Robots 0-2 are red, 3-5 blue. Two more are added, 6 red and 7 blue: the human players, who throw over the wall at
    their OUTPOST. They let go at 1.9 m, not at a shooter's height: they stand here where a robot's ball would have come
    from to pass that point as theirs do."""
    xy: np.ndarray
    sd: np.ndarray

    def __post_init__(self):
        if self.xy.shape[1] == 6:
            n = len(self.xy)
            self.xy = np.concatenate([self.xy, np.broadcast_to(THROWN_FROM, (n, 2, 2))], 1)
            self.sd = np.concatenate([self.sd, np.full((n, 2), THROWN_SD)], 1)

    def at(self, f):
        i = np.clip(np.round(f).astype(int), 0, len(self.xy) - 1)
        return self.xy[i], self.sd[i]


def fly(X, s) -> tuple[np.ndarray, np.ndarray]:
    """Places and speeds of balls X (n, 6: place, speed), s (n, k) seconds later (either sign). Drag enters as what it
    does along the path without it, summed at three moments: within a centimetre or two over a flight."""
    s = np.asarray(s)[..., None]
    p0, v0 = X[:, None, :3], X[:, None, 3:]
    p, v = p0 + v0 * s + 0.5 * DOWN * s * s, v0 + DOWN * s
    for at, w in ((0.1127, 5 / 18), (0.5, 8 / 18), (0.8873, 5 / 18)):
        u = v0 + DOWN * s * at
        a = -DRAG * np.sqrt((u * u).sum(-1, keepdims=True)) * u * w * s
        a /= 1 + DRAG * np.abs(s) * at * 6.0  # the ball is slower than without drag by then
        v += a
        p += a * s * (1 - at)
    return p, v


def show(cam, p) -> np.ndarray:
    return cam.project(p.reshape(-1, 3)).reshape(p.shape[:-1] + (2,))


def guess(cam, F, UV, W, fps: float, robots: Robots, best: int = 2):
    """Rays -> arcs, without a step of search. F, UV, W: (n, k) pictures, (n, k, 2) marks, (n, k) which are there. For
    each piece the `best` robots it can have come from: (n, best) robot, chi2, and (n, best, 6) place and speed at its
    first mark."""
    n, k = F.shape
    c, d = cam.rays(UV.reshape(-1, 2))
    d = d.reshape(n, k, 3)
    F = when(fps, F)
    f0 = F[:, 0]
    t = (F - f0[:, None]) / fps
    lam = np.where(d[..., 2] < -0.02, (1.4 - c[2]) / np.minimum(d[..., 2], -0.02), 14.0).clip(4, 40)
    # the path's distance from each ray, in pixels; gravity is moved to the other side
    P = (np.eye(3) - d[..., None] * d[..., None, :]) * (W * (cam.f / lam) ** 2)[..., None, None]
    Pq = np.einsum("nkab,nkb->nka", P, c - 0.5 * DOWN * (t ** 2)[..., None])
    H = np.zeros((n, 6, 6))
    H[:, :3, :3], H[:, 3:, 3:] = P.sum(1), np.einsum("nkab,nk->nab", P, t ** 2)
    H[:, :3, 3:] = H[:, 3:, :3] = np.einsum("nkab,nk->nab", P, t)
    b = np.concatenate([Pq.sum(1), np.einsum("nka,nk->na", Pq, t)], 1)
    mid, sd = np.array([8.27, 4.03, 1.3, 0, 0, 2.0]), np.array([8.0, 5.0, 2.0, 5.0, 5.0, 6.0])
    H[:, range(6), range(6)] += 1 / sd ** 2
    C = np.linalg.inv(H)
    x = np.einsum("nab,nb->na", C, b + mid / sd ** 2)
    # where the ball was `lead` pictures before, how fast it rose, and how sure that is
    s = LEADS / fps
    J = np.zeros((len(s), 4, 6))
    J[:, range(3), range(3)] = 1
    J[:, range(3), range(3, 6)] = -s[:, None]
    J[:, 3, 5] = 1
    mu = np.einsum("lab,nb->nla", J, x) + np.stack([0 * s, 0 * s, -0.5 * G * s ** 2, G * s], 1)
    CJ = np.einsum("nab,lcb->nlac", C, J)
    S = np.einsum("lab,nlbc->nlac", J, CJ)
    S[..., 2, 2] += RELEASE_SZ ** 2
    S[..., 3, 3] += RISE_S ** 2
    XY, SD = robots.at((f0[:, None] - LEADS).ravel())
    XY, SD = XY.reshape(n, len(s), -1, 2), SD.reshape(n, len(s), -1)
    S = np.repeat(S[:, :, None], XY.shape[2], 2)
    S[..., 0, 0] += SD ** 2
    S[..., 1, 1] += SD ** 2
    e = np.empty(S.shape[:4])
    e[..., :2] = XY - mu[:, :, None, :2]
    e[..., 2:] = np.array([RELEASE_Z, RISE]) - mu[:, :, None, 2:]
    y = np.linalg.solve(S, e[..., None])[..., 0]
    chi = np.nan_to_num((e * y).sum(-1), nan=1e9)
    lead = chi.argmin(1)  # (n, robots) best lead of each robot
    cb = np.take_along_axis(chi, lead[:, None], 1)[:, 0]
    r = np.argsort(cb, 1)[:, :best]
    i = np.arange(n)[:, None]
    lr = lead[i, r]
    return r, cb[i, r], x[:, None] + np.einsum("nrac,nrc->nra", CJ[i, lr], y[i, lr, r])


def release(X, most: float = 1.0) -> np.ndarray:
    """Seconds before X's moment at which the ball was at launch height, going up."""
    z, vz = X[:, 2] - RELEASE_Z, X[:, 5]
    back = (np.sqrt(np.maximum(vz ** 2 + 2 * G * z, 0.25)) - vz) / G
    for _ in range(2):  # with drag
        p, v = fly(X, -back[:, None])
        back = back + np.clip((p[:, 0, 2] - RELEASE_Z) / np.maximum(v[:, 0, 2], 1.0), -0.05, 0.05)
    return np.clip(back, -0.2, most)


def refine(cam, F, UV, W, fps: float, X, f0, xy, sd, red, rounds: int = 3, soft: float = 3.0, sure: bool = False):
    """Arcs fitted in the picture (Gauss-Newton). X (n, 6) place and speed at picture f0; xy, sd: functions of the
    launch's picture (robots); red (n,): 0 for a robot of the red alliance, 1 blue. Marks far off count less. One camera
    tells the way across the picture far better than the way into it; that a robot in its own zone aims at its HUB helps
    with that, as far as the marks do not say otherwise.
    -> X, the marks' distance (px), chi2 of the launch point; with `sure` also the launch point's covariance (n, 2, 2)"""
    n, i = len(X), np.arange(len(X))
    s = (when(fps, F) - f0[:, None]) / fps
    Jp = None
    for it in range(rounds + 1):
        p, _ = fly(X, s)
        uv = show(cam, p)
        r = np.where(W[..., None], UV - uv, 0.0)
        off = np.hypot(r[..., 0], r[..., 1])
        back = release(X)  # seconds from the launch to f0
        pr, vr = fly(X, -back[:, None])
        pr, vr = pr[:, 0], vr[:, 0]
        fr = f0 - back * fps
        er = np.concatenate([xy(fr) - pr[:, :2], RELEASE_Z - pr[:, 2:], RISE - vr[:, 2:]], 1)
        sr = sd(fr)
        wr = np.stack([sr ** -2, sr ** -2, np.full(n, RELEASE_SZ ** -2), np.full(n, RISE_S ** -2)], 1)
        chi = (er ** 2 * wr).sum(1)
        last = it == rounds
        if last and not sure:
            return X, off, chi
        w = W / (1 + (off / soft) ** 2) / PX ** 2
        if Jp is None or it == 1:
            Jp = np.stack([(show(cam, p + q) - uv) / 1e-3 for q in UNIT], -1)  # (n, k, 2, 3)
            J = np.concatenate([Jp, Jp * s[..., None, None]], -1)
        Jw = J * w[..., None, None]
        H = np.einsum("nkca,nkcb->nab", Jw, J, optimize=True)
        b = np.einsum("nkca,nkc->na", Jw, r, optimize=True)
        # the launch point: at the height a ball is let go at, so that an arc moved up was launched earlier and further back
        Jr = np.zeros((n, 4, 6))
        Jr[:, range(3), range(3)], Jr[:, 3, 5] = 1, 1
        Jr[:, range(3), range(3, 6)] = -back[:, None]
        dt = np.zeros((n, 6))
        met = np.abs(er[:, 2]) < 0.02
        vz = np.maximum(vr[:, 2], 1.0)
        dt[:, 2], dt[:, 5] = np.where(met, -1 / vz, 0), np.where(met, back / vz, 0)
        Jr += np.concatenate([vr, np.full((n, 1), -G)], 1)[..., None] * dt[:, None]
        if last:
            C = np.linalg.inv(H + np.diag([1e-3] * 3 + [1e-2] * 3))
            return X, off, chi, np.einsum("nab,nbc,ndc->nad", Jr[:, :2], C, Jr[:, :2])
        H += np.einsum("na,nab,nac->nbc", wr, Jr, Jr)
        b += np.einsum("na,nab,na->nb", wr, Jr, er)
        # where it comes down to the HUB's height
        home = np.where(red == 0, pr[:, 0] > OWN[0], pr[:, 0] < OWN[1]) & (X[:, 5] ** 2 / (2 * G) + X[:, 2] > HUB_Z + 0.15)
        if home.any():
            t, at = comes_down(X, HUB_Z)
            t = np.where(home, t, 0.0)
            _, vt = fly(X, t[:, None])
            vt = vt[:, 0]
            miss = HUBS[red] - at
            wa = home / AIM ** 2 / (1 + (miss ** 2).sum(1) / AIM_SOFT ** 2)
            Ja = np.zeros((n, 2, 6))
            Ja[:, range(2), range(2)] = 1
            Ja[:, range(2), range(3, 5)] = t[:, None]
            vz = np.minimum(vt[:, 2], -1.0)
            Ja[:, :, 2] -= vt[:, :2] / vz[:, None]
            Ja[:, :, 5] -= vt[:, :2] / vz[:, None] * t[:, None]
            H += np.einsum("n,nab,nac->nbc", wa, Ja, Ja)
            b += np.einsum("n,nab,na->nb", wa, Ja, np.nan_to_num(miss))
        H[:, range(6), range(6)] *= 1.001
        step = np.linalg.solve(H, b[..., None])[..., 0]
        big = np.maximum(np.abs(step[:, :3]).max(1) / 3.0, np.abs(step[:, 3:]).max(1) / 5.0)
        X = X + step / np.maximum(big, 1)[:, None]


def comes_down(X, z: float, most: float = 1.9) -> tuple[np.ndarray, np.ndarray]:
    """Seconds after X's moment at which the ball falls through height z (nan: it never is that high), and (n, 2) where."""
    h = X[:, 5] ** 2 + 2 * G * (X[:, 2] - z)
    t = (X[:, 5] + np.sqrt(np.maximum(h, 0))) / G
    for _ in range(2):
        p, v = fly(X, t[:, None])
        t = t + np.clip((p[:, 0, 2] - z) / np.maximum(-v[:, 0, 2], 1.0), -0.1, 0.1)
    return np.where(h > 0, np.clip(t, 0, most), np.nan), fly(X, t[:, None])[0][:, 0, :2]


def into(xy, r: float = HUB_R) -> np.ndarray:
    """0 / 1: the red / blue HUB these places are over, -1: neither."""
    d = np.hypot(*(xy[:, None] - HUBS).transpose(2, 0, 1))
    return np.where(d.min(1) < r, d.argmin(1), -1)


# ---------------------------------------------------------------------------------------------- 3. growing
PIECES = 1000  # looked at in one go
LONG = 46  # pictures an arc is followed at most, from its launch
GATE = 3.6  # px, a mark this close to the arc is its ball (more for near, large balls)
MISS, LATE, AGAINST = 0.75, 0.8, 0.10  # cost of a picture that lacks the ball, more before its first mark; of the launch point's chi2
SURE_TOTAL = 3.0  # least score of a flight
FEWEST, SHORTEST = 6, 4  # marks nobody else has; and for a ball that is in the picture only for a moment
HOPE, AHEAD, ASTRAY = 0.6, 6, 12.0  # a short piece's first guess must have marks this often, so many pictures on, this near (px)
SPREAD, FULL = 1.6, 7.0  # px, a ball's marks off its arc; what a mark all by itself says (log of its odds), which counts as 1


class Marks:
    """The moving marks of all pictures, looked up by place and picture at once."""

    def __init__(self, Q: np.ndarray):
        self.Q = Q
        self.tree = tree_of(Q) if len(Q) else None
        self.used = np.zeros(len(Q) + 1, bool)
        self.cover = None  # squares of the picture in which balls are not seen
        # what a mark is worth: little where many lie about it by chance (40 px around)
        self.worth = np.zeros(len(Q) + 1)
        if len(Q):
            d, _ = self.tree.query(self.tree.data, k=13, distance_upper_bound=40.0, workers=WORKERS)
            about = np.isfinite(d[:, 1:]).sum(1)
            self.worth[:-1] = np.minimum(-np.log(2 * np.pi * SPREAD ** 2 * (about + 0.3) / (np.pi * 40.0 ** 2)) / FULL, 1.0)

    def near(self, f, uv, on, gate) -> tuple[np.ndarray, np.ndarray]:
        """Index of the nearest mark to each place in its picture, -1 when none within gate; and how far it is (px)."""
        d, i = np.full(f.shape, np.inf), np.full(f.shape, -1)
        if self.tree is None or not on.any():
            return i, d
        dd, ii = self.tree.query(np.c_[uv[on], f[on] * FAR], distance_upper_bound=float(gate[on].max()), workers=WORKERS)
        hit = dd < gate[on]
        i[on], d[on] = np.where(hit, ii, -1), np.where(hit, dd, np.inf)
        return i, d

    def covered(self, uv) -> np.ndarray:
        """Places in the picture where balls are hidden: score graphics, poles, people."""
        if self.cover is None:
            return np.zeros(uv.shape[:-1], bool)
        i = np.clip(np.nan_to_num(uv) // SQUARE, 0, np.array(self.cover.shape) - 1).astype(int)
        return self.cover[i[..., 0], i[..., 1]]

    def learn_cover(self, arcs: "Arcs", area) -> bool:
        """Where the balls of known flights have no marks, time after time. -> is there such a place?"""
        shape = (int(area[2] // SQUARE) + 1, int(area[3] // SQUARE) + 1)
        i = np.clip(np.nan_to_num(arcs.uv) // SQUARE, 0, np.array(shape) - 1).astype(int)
        at = i[..., 0] * shape[1] + i[..., 1]
        there = np.bincount(at[arcs.seen], minlength=shape[0] * shape[1])
        hit = np.bincount(at[arcs.seen & (arcs.j >= 0)], minlength=shape[0] * shape[1])
        self.cover = ((there >= PASSED) & (hit < HARDLY * there)).reshape(shape)
        return bool(self.cover.any())

    def twins(self, apart: float = 8.0) -> np.ndarray:
        """The other mark that lies this close (px) in the same picture, -1 when there is none."""
        if not hasattr(self, "_twins"):
            d, i = self.tree.query(self.tree.data, k=2, distance_upper_bound=apart, workers=WORKERS)
            self._twins = np.where(np.isfinite(d[:, 1]), i[:, 1], -1)
        return self._twins


@dataclass
class Arcs:
    who: np.ndarray  # robot 0-5
    X: np.ndarray  # place and speed at picture f0
    f0: np.ndarray
    start: np.ndarray  # picture of the launch (a fraction)
    stop: np.ndarray  # and of the end: into a HUB, or on the carpet
    hub: np.ndarray  # 0 red, 1 blue, -1
    F: np.ndarray  # (n, LONG) pictures of its way
    j: np.ndarray  # its marks, -1 none
    d: np.ndarray  # px off
    seen: np.ndarray  # pictures that should show it
    chi: np.ndarray
    score: np.ndarray
    uv: np.ndarray  # where it is in the pictures F

    def __len__(self):
        return len(self.who)

    def take(self, i) -> "Arcs":
        return Arcs(*(getattr(self, k)[i] for k in self.__dataclass_fields__))

    @staticmethod
    def join(parts: list["Arcs"]) -> "Arcs":
        return Arcs(*(np.concatenate([getattr(p, k) for p in parts]) for k in Arcs.__dataclass_fields__))


def _behind(c, p, mid, half, top) -> np.ndarray:
    """Which places p (..., 3) the camera at c sees only through a box standing on the carpet (mid x, y; half its width)."""
    d = p - c
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    lo = np.stack([mid[..., 0] - half, mid[..., 1] - half, np.zeros(mid.shape[:-1])], -1)
    hi = np.stack([mid[..., 0] + half, mid[..., 1] + half, np.full(mid.shape[:-1], top)], -1)
    a, b = (lo - c) / d, (hi - c) / d
    into_, out = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    return (into_ < out) & (into_ < 0.995) & (out > 0)


def wrong_hub(X, side) -> np.ndarray:
    """Does it come down at, or just beside, the HUB of the other alliance?"""
    _, p = comes_down(X, HUB_Z)
    return np.hypot(*(p - HUBS[1 - side]).T) < AT_HUB


def way(cam, X, f0, fps, area, robots: Robots | None = None, who=None):
    """The pictures an arc is in the air, from its launch to its HUB or the carpet, where it shows in them, and in which
    it can be seen: in the picture, not behind a HUB, nor behind another robot just after the launch."""
    start = f0 - release(X) * fps
    th, ph = comes_down(X, HUB_Z)
    tc, _ = comes_down(X, R)
    ph = np.where(np.isfinite(th)[:, None], np.nan_to_num(ph, nan=-9.0), -9.0)
    hub = into(ph)
    # one that comes down on the rim goes anywhere from there
    stop = f0 + np.where(into(ph, RIM) >= 0, np.nan_to_num(th), np.nan_to_num(tc)) * fps
    F = np.ceil(start)[:, None] + np.arange(LONG)
    p, _ = fly(X, (when(fps, F) - f0[:, None]) / fps)
    # and one that is too short ends at the HUB's side
    on = F <= stop[:, None] + 0.5
    c = cam.centre
    there = getattr(fps, "there", None)
    seen = np.ones(on.shape, bool) if there is None else there[np.clip(F.astype(int), 0, len(there) - 1)]
    for h in HUBS:
        side = (np.abs(p[..., :2] - h).max(-1) < 0.62) & (p[..., 2] < HUB_Z - 0.1) & on
        end = side.any(1)
        first = np.where(end, side.argmax(1), LONG)
        on &= np.arange(LONG) <= first[:, None]
        stop = np.where(end, np.minimum(stop, F[:, 0] + first), stop)
        seen &= ~_behind(c, p, np.broadcast_to(h, p.shape[:-1] + (2,)), 0.6, HUB_Z - 0.15)
    if robots is not None:
        k = 7
        at, _ = robots.at(F[:, :k].ravel())
        at = at.reshape(len(X), k, -1, 2)
        hid = _behind(c, p[:, :k, None], at, 0.42, 0.55)
        hid[np.arange(len(X)), :, who] = False
        seen[:, :k] &= ~hid[..., :6].any(2)
        up = np.arange(LONG) < 12
        seen &= ~((who >= 6)[:, None] & up & (p[..., 2] < THROWN_Z))
    uv = show(cam, p)
    x0, y0, x1, y1 = area
    on &= (uv[..., 0] > x0 + 3) & (uv[..., 0] < x1 - 3) & (uv[..., 1] > y0 + 3) & (uv[..., 1] < y1 - 3)
    size = cam.f * R / np.maximum(cam.depth(p.reshape(-1, 3)).reshape(F.shape), 1.0)
    return start, stop, hub, F, uv, on, seen, size


def points(j, d, seen, chi, worth, free=None):
    """How much speaks for an arc: marks on it, less for those further off and in a crowd, where one lies on every path;
    against it: pictures that lack its ball, most of all right after the launch (balls that bounce have no way back to a
    robot), less once it has left the picture; and a launch point off its robot."""
    hit = j >= 0
    good = hit * np.clip(worth[j] - np.where(hit, d, 0) ** 2 / (2 * SPREAD ** 2) / FULL, -0.2, 1.0)
    miss = seen & ~hit
    # it left the picture (3 pictures and more) and was not found again
    out = np.maximum.accumulate(np.cumsum(~seen, 1) * (np.cumsum(seen, 1) > 0), 1) >= 3
    back = (hit & out).any(1)
    miss = miss * np.where(out & ~back[:, None], 0.3, 1.0)
    if free is not None:
        good = good * free
    late = (miss * (np.cumsum(hit, 1) == 0)).sum(1)
    return good.sum(1) - MISS * miss.sum(1) - LATE * np.maximum(late - 2, 0) - AGAINST * chi


def grow(cam, marks: Marks, robots: Robots, who, X, f0, fps, area, first, last, rounds=(3, 8, 60, 60), wide: float = 1.5, free: bool = False) -> Arcs:
    """Arcs take in the marks along them, from the piece they were made of outwards. wide: px more at the first look;
    free: only marks no other ball has taken."""
    xy, sd = (lambda f: robots.at(f)[0][np.arange(len(f)), who]), (lambda f: robots.at(f)[1][np.arange(len(f)), who])
    for g in (*rounds, None):
        start, stop, hub, F, uv, on, seen, size = way(cam, X, f0, fps, area, robots if g is None else None, who)
        gate = GATE + 0.25 * np.maximum(size - 6, 0) + (wide if g == rounds[0] else 0)
        if g is not None:  # further from the marks it was made of, the arc is less sure
            beyond = np.maximum(np.maximum(first[:, None] - F, F - last[:, None]) - 3, 0)
            gate = gate + np.minimum(0.8 * beyond, 14.0)
        near = on if g is None else on & (F >= first[:, None] - g) & (F <= last[:, None] + g)
        j, d = marks.near(F, uv, near, gate)
        if g is None:
            break
        if free:
            j = np.where(marks.used[j], -1, j)
        h = j >= 0
        n = h.sum(1)
        X, _, chi = refine(cam, F, marks.Q[np.maximum(j, 0), 1:3].astype(float), h & (n >= 4)[:, None], fps, X, f0, xy, sd, SIDE[who], rounds=3)
        first = np.where(n >= 4, np.minimum(first, np.where(h, F, 1e9).min(1)), first)
        last = np.where(n >= 4, np.maximum(last, np.where(h, F, -1).max(1)), last)
    chi = chi + NOT_THEIRS * wrong_hub(X, SIDE[who])
    seen = on & ((seen & ~marks.covered(uv)) | (j >= 0))
    return Arcs(who, X, f0, start, stop, hub, F, j, d, seen, chi, points(j, d, seen, chi, marks.worth), uv.astype(np.float32))


def lands(X, over: float = 1.0) -> np.ndarray:
    """Does it come down on the field, or not far over its edge?"""
    _, p = comes_down(X, R)
    return (p > -over).all(1) & (p[:, 0] < FIELD[0] + over) & (p[:, 1] < FIELD[1] + over)


def rise(X) -> np.ndarray:
    """Upward speed at the launch; 0 for one faster than robots shoot."""
    up = np.sqrt(np.maximum(X[:, 5] ** 2 + 2 * G * (X[:, 2] - RELEASE_Z), 0))
    return np.where((np.hypot(X[:, 3], X[:, 4]) < FASTEST_OUT) & (up < FASTEST_UP), up, 0.0)


def seeds(cam, marks: Marks, robots: Robots, T: np.ndarray, fps: float, area, best: int = 3, short: bool = False) -> Arcs | None:
    """Arcs from linked pieces (rows of indices, -1 none), each for the `best` robots it may have come from."""
    def some(t):
        W = t >= 0
        F = np.where(W, marks.Q[t, 0], marks.Q[t[:, :1], 0]).astype(float)
        UV = marks.Q[np.maximum(t, 0), 1:3].astype(float)
        r, c, X = guess(cam, F, UV, W, fps, robots, best=best)
        i, b = np.nonzero((c < 25) & (c < c[:, :1] + np.where(W.sum(1) >= 8, 6, 10)[:, None]) & (rise(X.reshape(-1, 6)).reshape(c.shape) > LEAST_RISE - 0.4))
        if not len(i):
            return None
        X, who = X[i, b], r[i, b]
        if short:  # most of these are chance: one look along the guess, before it is worked out
            f = F[i, :1] + np.arange(-AHEAD, 8 + AHEAD)
            p, _ = fly(X, (when(fps, f) - when(fps, F[i, :1])) / fps)
            uv = show(cam, p)
            on = (uv[..., 0] > area[0]) & (uv[..., 0] < area[2]) & (uv[..., 1] > area[1]) & (uv[..., 1] < area[3])
            on &= (f >= F[i, 0, None] - release(X)[:, None] * fps) & (p[..., 2] > R)
            k = (marks.near(f, uv, on, np.full(f.shape, ASTRAY))[0] >= 0).sum(1) >= HOPE * on.sum(1)
            i, X, who = i[k], X[k], who[k]
            if not len(i):
                return None
        F, W = F[i], W[i]
        q = np.arange(len(i))
        X, off, chi = refine(cam, F, UV[i], W, fps, X, when(fps, F[:, 0]), lambda f: robots.at(f)[0][q, who], lambda f: robots.at(f)[1][q, who], SIDE[who], rounds=3)
        rms = np.sqrt((np.where(W, off, 0) ** 2).sum(1) / W.sum(1))
        ok = (rms < 2.2) & (chi < 25) & np.isfinite(X).all(1) & (rise(X) > LEAST_RISE)
        return grow(cam, marks, robots, who[ok], X[ok], when(fps, F[ok, 0]), fps, area, F[ok, 0], F[ok].max(1)) if ok.any() else None

    # few at a time, which stay in the processor's cache, and in some threads
    with ThreadPoolExecutor(WORKERS) as pool:
        out = [A for A in pool.map(some, (T[a:a + PIECES] for a in range(0, len(T), PIECES))) if A is not None]
    if not out:
        return None
    A = Arcs.join(out)
    return A.take(np.isfinite(A.score) & (rise(A.X) > LEAST_RISE) & lands(A.X))


# ---------------------------------------------------------------------------------------------- 4. choosing
def choose(arcs: Arcs, marks: Marks, least: float = SURE_TOTAL) -> list[int]:
    """Best arcs first; a mark is one ball's. A ball drawn long by its speed can carry two marks: both are its own."""
    import heapq

    twins = marks.twins()

    heap = [(-s, i) for i, s in enumerate(arcs.score) if s > least]
    heapq.heapify(heap)
    out = []
    while heap:
        s, i = heapq.heappop(heap)
        j, d = arcs.j[i], arcs.d[i]
        hit = j >= 0
        free = hit & ~marks.used[j]
        now = float(points(j[None], d[None], arcs.seen[i][None], arcs.chi[i][None], marks.worth, free[None])[0])
        n = int(free.sum())
        if now <= least or n < min(FEWEST, max(SHORTEST, 0.8 * arcs.seen[i].sum())) or n < 0.5 * hit.sum():
            continue
        if now < -s - 1e-9:
            heapq.heappush(heap, (-now, i))
            continue
        marks.used[j[free]] = True
        marks.used[twins[j[free]]] = True  # (-1, no twin, is the spare place at the end)
        marks.used[-1] = False
        out.append(i)
    return out


LONG_RUN, CLOSE = 12, 9.0  # marks, and chi2 of the launch point, of arcs that say where balls are hidden
SQUARE, PASSED, HARDLY = 20, 5, 0.3  # px; flights through a square, and the share of them seen in it under which it hides balls
BEFORE, STEP = 15, 0.5  # pictures before and after a robot's launch in which it is searched for more, and how finely
BESIDE, TOGETHER = (-0.33, -0.165, 0.165, 0.33), 3.0  # m to the side, pictures before and after: the balls of one volley


def between(cam, marks: Marks, robots: Robots, got: Arcs, fps: float, area) -> Arcs | None:
    """More launches from what each robot is known to shoot: its arcs, moved in time, laid over the marks left over."""
    k = np.nonzero(((got.j >= 0).sum(1) >= 10) & (got.who < 6))[0]
    if not len(k):
        return None
    back = release(got.X[k])
    p, v = fly(got.X[k], -back[:, None])
    who, at = got.who[k], got.start[k]
    off = p[:, 0, :2] - robots.at(at)[0][np.arange(len(k)), who]
    # earlier and later ones out of the same outlet, and those that left beside it: a ball's width or two over
    shift = np.array([(t, 0.0) for t in np.arange(-BEFORE, BEFORE + STEP / 2, STEP) if abs(t) > 0.6]
                     + [(t, a) for a in BESIDE for t in np.arange(-TOGETHER, TOGETHER + STEP / 2, STEP)])
    i, (t, over) = np.repeat(np.arange(len(k)), len(shift)), np.tile(shift, (len(k), 1)).T
    f0 = at[i] + t
    ok = (f0 > 0) & (f0 < len(robots.xy) - 8)
    i, f0, over = i[ok], f0[ok], over[ok]
    out = v[:, 0, :2] / np.maximum(np.hypot(*v[:, 0, :2].T), 0.3)[:, None]
    side = over[:, None] * np.c_[-out[i, 1], out[i, 0]]
    X = np.c_[robots.at(f0)[0][np.arange(len(i)), who[i]] + off[i] + side, np.full(len(i), RELEASE_Z), v[i, 0]]
    F = np.ceil(f0)[:, None] + np.arange(1, 15)
    q, _ = fly(X, (when(fps, F) - f0[:, None]) / fps)
    uv = show(cam, q)
    x0, y0, x1, y1 = area
    on = (uv[..., 0] > x0 + 3) & (uv[..., 0] < x1 - 3) & (uv[..., 1] > y0 + 3) & (uv[..., 1] < y1 - 3)
    step = np.hypot(*np.diff(uv, axis=1, append=uv[:, -1:]).transpose(2, 0, 1))
    j, d = marks.near(F, uv, on, 5.0 + 0.3 * STEP * step)
    hit = (j >= 0) & ~marks.used[j]
    n = hit.sum(1)
    good = ((n >= 5) & (n >= 0.6 * on.sum(1))) | ((n >= SHORTEST) & (n >= 0.8 * on.sum(1)))
    if not good.any():
        return None
    # of the arcs that say the same (one robot, the same moment) the two that fit best
    rank = n - 0.05 * np.where(hit, d, 0).sum(1)
    c = np.nonzero(good)[0]
    c = c[np.lexsort((-rank[c], np.round(f0[c]), who[i[c]]))]
    key = who[i[c]] * 100000 + np.round(f0[c])
    c = c[np.arange(len(c)) - np.searchsorted(key, key) < 2]
    A = grow(cam, marks, robots, who[i[c]], X[c], f0[c], fps, area, F[c, 0], F[c, 0] + 10, rounds=(2, 10, 60, 60), wide=5.0, free=True)
    return A.take(np.isfinite(A.score) & (rise(A.X) > LEAST_RISE) & lands(A.X))


def find(M: np.ndarray, cam, robots: Robots, fps: float, area, say=None) -> Arcs | None:
    """M (m, 3+): picture number, x, y of the marks; area: the part of the picture that was searched (px)."""
    say = say or (lambda *a: None)
    marks = Marks(M[moving(M)])
    say(f"{len(marks.Q)} moving marks")
    near = cam.f / max(cam.depth([[x, y, 1.0] for x in (0, FIELD[0]) for y in (0, FIELD[1])]).min(), 1.0)  # px a metre
    T = link(marks.Q, min(11.0 * near / fps, 75.0), 0.7 * G / fps ** 2 * near, fps=fps)
    size = (T >= 0).sum(1)
    say(f"{len(T)} pieces, {(size >= 8).sum()} of 8 and more")
    got, tried = [], []
    for least, most in ((8, 99), (5, 8)):  # the long ones first: most marks of the short ones are theirs
        t = T[(size >= least) & (size < most)]
        t = t[((t >= 0) & ~marks.used[t]).sum(1) >= np.maximum(4, 0.6 * (t >= 0).sum(1))]
        A = seeds(cam, marks, robots, t, fps, area, short=least < 8)
        if A is None:
            continue
        k = choose(A, marks)
        got.append(A.take(k))
        tried.append(A)
        say(f"{len(t)} pieces, {len(A)} arcs, {len(k)} flights")
    if not got:
        return None
    # where can no ball be seen? Asked of every long run of marks, also of those that were given up for what they lack
    marks.used[:] = False
    A = tried[0]
    A = A.take(((A.j >= 0).sum(1) >= LONG_RUN) & (A.chi < CLOSE))
    A.score = (A.j >= 0).sum(1) - 0.2 * A.chi
    A.seen, seen = A.j >= 0, A.seen
    k = choose(A, marks)
    A.seen = seen
    marks.used[:] = False
    for g in got:
        marks.used[g.j[g.j >= 0]] = True
    if marks.learn_cover(A.take(k), area):  # choose again
        marks.used[:] = False
        got = []
        for A in tried:
            A.seen &= ~marks.covered(A.uv) | (A.j >= 0)
            A.score = points(A.j, A.d, A.seen, A.chi, marks.worth)
            got.append(A.take(choose(A, marks)))
        say(f"{marks.cover.sum()} squares hide balls, {sum(map(len, got))} flights")
    for _ in range(2):
        A = between(cam, marks, robots, Arcs.join(got), fps, area)
        k = choose(A, marks) if A is not None else []
        say(f"{0 if A is None else len(A)} more arcs from what robots were seen to shoot, {len(k)} flights")
        if not len(k):
            break
        got.append(A.take(k))
    out = Arcs.join(got)
    out = settle(cam, out, marks.Q[np.maximum(out.j, 0), 1:3].astype(float), robots, fps, area)
    say("settled whose they are")
    return out


TWIN, PER_TWIN = 1.18, 0.42  # yellow area over one ball's: from here on somebody flies beside it, and what each one adds


def lumps(arcs: Arcs, uv, blobs: np.ndarray, cam, fps: float) -> np.ndarray:
    """How many balls each flight stands for. Two that leave side by side can look like one, with one mark, but they show
    more yellow than one ball at that distance. uv: (n, k, 2) the marks of the arcs; blobs: (m, 6) picture number, x, y,
    area, width, height of the yellow that moved (trajectories.LaunchDetector), sorted by picture."""
    n = np.ones(len(arcs))
    i, k = np.nonzero(arcs.j >= 0)
    if not len(blobs) or not len(i):
        return n
    f, at = arcs.F[i, k], uv[i, k]
    p, _ = fly(arcs.X, (when(fps, arcs.F) - arcs.f0[:, None]) / fps)
    r = cam.f * R / np.maximum(cam.depth(p[i, k]), 1.0)
    # the blob each mark lies in, or at most 3 px beside it
    lo, hi = np.searchsorted(blobs[:, 0], f), np.searchsorted(blobs[:, 0], f + 1)
    q = np.repeat(np.arange(len(i)), hi - lo)
    b = np.arange(len(q)) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + np.repeat(lo, hi - lo)
    d = np.abs(blobs[b, 1:3] - at[q])
    out = np.hypot(*np.maximum(d - blobs[b, 4:6] / 2, 0).T)
    ok = out < 3
    q, b, rank = q[ok], b[ok], (out + 0.05 * np.hypot(*d.T))[ok]
    o = np.lexsort((rank, q))
    q, b = q[o], b[o]
    first = np.r_[True, q[1:] != q[:-1]] if len(q) else np.zeros(0, bool)
    q, b = q[first], b[first]
    share = np.bincount(b, minlength=len(blobs))
    v = blobs[b, 3] / (np.pi * r[q] ** 2) / share[b]
    who = i[q]
    o = np.lexsort((v, who))
    who, v = who[o], v[o]
    a, z = np.searchsorted(who, np.arange(len(n))), np.searchsorted(who, np.arange(len(n)), side="right")
    some = z - a >= 4
    if not some.any():
        return n
    mid = np.full(len(n), np.nan)
    mid[some] = 0.5 * (v[(a[some] + z[some] - 1) // 2] + v[(a[some] + z[some]) // 2])
    v = mid / np.nanmedian(mid)  # one ball's area as this video shows it
    more = np.nan_to_num(v) > TWIN
    n[more] += np.clip((v[more] - 1) / PER_TWIN, 0, 2)
    return n


NEIGHBOUR = 2.4  # m between robots: a ball of one may be the other's
OUTLET_SD, OUTLETS = 0.16, 12  # m, launches around a robot's own usual place of release; flights needed to know it
FIRING_S = 0.6  # s around a flight in which the same robot's others count for it


def _chi(cam, arcs: Arcs, uv, X, fps, xy, sd, red):
    """What the marks, the launch point and the aim at the HUB say against arcs X for the balls of `arcs`."""
    hit = arcs.j >= 0
    X, off, chi = refine(cam, arcs.F, uv, hit, fps, X, arcs.f0, xy, sd, red, rounds=4)
    t, at = comes_down(X, HUB_Z)
    back = release(X)
    p, v = fly(X, -back[:, None])
    home = np.where(red == 0, p[:, 0, 0] > OWN[0], p[:, 0, 0] < OWN[1]) & np.isfinite(t)
    miss = ((np.nan_to_num(at, nan=99.0) - HUBS[red]) ** 2).sum(1)
    aim = np.where(home, (AIM_SOFT / AIM) ** 2 * np.log1p(np.minimum(miss, 9.0) / AIM_SOFT ** 2), 3.0)
    marks = np.where(hit, np.minimum(off / PX, 3.0) ** 2, 0).sum(1)
    return X, chi + aim + marks, p[:, 0], v[:, 0]


def settle(cam, arcs: Arcs, uv, robots: Robots, fps: float, area, rounds: int = 2) -> Arcs:
    """Whose each ball is, once all are known. Beside the launch point each robot's own habits count: its shooter lets go
    at the same place of it, and a robot that fires sends many. Only robots close to the one it was given to are asked."""
    n = len(arcs)
    who = arcs.who.copy()
    X0 = arcs.X
    for _ in range(rounds):
        back = release(X0)
        p, v = fly(X0, -back[:, None])
        p, v = p[:, 0], v[:, 0]
        at = arcs.f0 - back * fps
        dirs = v[:, :2] / np.maximum(np.hypot(v[:, 0], v[:, 1]), 0.3)[:, None]
        turn = np.stack([dirs, np.c_[-dirs[:, 1], dirs[:, 0]]], 1)  # field -> along the shot, across it
        here = robots.at(at)[0]
        off = np.einsum("nab,nb->na", turn, p[:, :2] - here[np.arange(n), who])
        use = np.zeros((robots.xy.shape[1], 2))
        sure = np.full(robots.xy.shape[1], RELEASE_SXY)
        for r in range(6):
            k = who == r
            if k.sum() >= OUTLETS:
                use[r] = np.clip(np.median(off[k], 0), -0.35, 0.35)
                sure[r] = np.clip(1.48 * np.median(np.abs(off[k] - use[r])), OUTLET_SD, RELEASE_SXY)
        far = np.hypot(*(here - here[np.arange(n), who][:, None]).transpose(2, 0, 1))
        i, r = np.nonzero(((far < NEIGHBOUR) & (who < 6)[:, None] & (np.arange(far.shape[1]) < 6)) | (np.arange(far.shape[1]) == who[:, None]))
        alone = np.bincount(i, minlength=n) == 1
        i, r = i[~alone[i]], r[~alone[i]]
        if not len(i):
            break
        shift = np.einsum("nba,nb->na", turn[i], use[r])
        xy = lambda f: robots.at(f)[0][np.arange(len(f)), r] + shift  # noqa: E731
        sd = lambda f: np.hypot(sure[r], np.maximum(robots.at(f)[1][np.arange(len(f)), r] ** 2 - RELEASE_SXY ** 2, 0) ** 0.5)  # noqa: E731
        X, chi, _, _ = _chi(cam, arcs.take(i), uv[i], X0[i], fps, xy, sd, SIDE[r])
        chi = chi + 4 * np.log(sure[r] / RELEASE_SXY) + NOT_THEIRS * wrong_hub(X, SIDE[r])
        # others of that robot around the same moment
        near = np.zeros(len(i))
        for q in range(6):
            t = np.sort(at[who == q])
            k = r == q
            w = FIRING_S * fps
            near[k] = np.searchsorted(t, at[i[k]] + w) - np.searchsorted(t, at[i[k]] - w) - (who[i[k]] == q)
        chi = chi - 2 * np.log(0.5 + near)
        chi = np.where(np.isfinite(chi), chi, 1e9)
        o = np.lexsort((chi, i))
        best = o[np.r_[True, i[o][1:] != i[o][:-1]]]
        new = who.copy()
        new[i[best]] = r[best]
        X0 = X0.copy()
        X0[i[best]] = np.where(np.isfinite(X[best]).all(1)[:, None], X[best], X0[i[best]])
        same = (new == who).all()
        who = new
        if same:
            break
    start, stop, hub, F, uvs, on, seen, size = way(cam, X0, arcs.f0, fps, area, robots, who)
    out = arcs.take(np.arange(n))
    out.who, out.X, out.start, out.stop, out.hub = who, X0, start, stop, hub
    # the marks stay with their pictures; the pictures now begin at the new launch
    move = np.round(F[:, 0] - arcs.F[:, 0]).astype(int)
    col = np.arange(LONG)[None] + move[:, None]
    ok = (col >= 0) & (col < LONG)
    c = np.clip(col, 0, LONG - 1)
    out.j = np.where(ok, np.take_along_axis(arcs.j, c, 1), -1)
    out.d = np.where(ok, np.take_along_axis(arcs.d, c, 1), np.inf)
    out.F, out.seen = F, on & (seen | (out.j >= 0))
    return out


# ---------------------------------------------------------------------------------------------- 5. a match
CLEAR, SLOPE = 0.50, 0.06  # m from a HUB's middle: half of the balls that come down there go in, and how sharply that changes
AT_HUB = 1.6  # m from its middle: a ball that comes down this close was shot at it
UNSEEN = 0.5  # m a second: how much less sure a robot's place is while it is not seen, up to a metre


def tracked(tracks: dict, t0: float, n: int, fps: float) -> Robots:
    """Robots from the tracker's rows (t, x, y, seen, ...) under "red0" ... "blue2"."""
    t = t0 + np.arange(n) / fps
    xy, sd = np.full((n, 6, 2), -50.0), np.full((n, 6), RELEASE_SXY)
    for i, slot in enumerate(f"{a}{k}" for a in ALLIANCES for k in range(3)):
        rows = tracks.get(slot) or []
        if not rows:
            continue
        T, P = np.array([r[0] for r in rows], float), np.array([[r[1], r[2]] for r in rows], float)
        for a in range(2):
            xy[:, i, a] = np.interp(t, T, P[:, a])
        seen = T[[bool(r[3]) for r in rows]]
        if len(seen):
            k = np.searchsorted(seen, t)
            away = np.minimum(np.abs(t - seen[np.clip(k - 1, 0, len(seen) - 1)]), np.abs(seen[np.clip(k, 0, len(seen) - 1)] - t))
            sd[:, i] = np.hypot(RELEASE_SXY, np.clip(UNSEEN * (away - 0.2), 0, 1.0))
    return Robots(xy, sd)


def goes_in(X, side) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seconds after X's moment at which each ball comes down to its own HUB's height, m from the HUB's middle there, and
    how likely it went in."""
    t, at = comes_down(X, HUB_Z)
    d = np.where(np.isfinite(t), np.hypot(*(np.nan_to_num(at, nan=99.0) - HUBS[side]).T), 99.0)
    return t, d, 1 / (1 + np.exp(np.clip((d - CLEAR) / SLOPE, -50, 50)))


def launches(table: dict, cam, tracks: dict, size, area, blobs=None, say=None) -> list | None:
    """Every launch of a match, as trajectories.Launch with its measured arc. table: air_fuel.AirFuel.table(); cam: the
    solved camera, put where this video has it; size: (width, height) of the video; area: the part looked at, in its px."""
    from .trajectories import Launch

    t, n = np.asarray(table["t"], float), np.asarray(table["n"], int)
    if len(t) < 30 or not n.sum():
        return None
    fps = 1.0 / float(np.median(np.diff(t)))
    at = np.round((t - t[0]) * fps).astype(int)  # pictures left out (camera cuts) keep their numbers
    if "behind" in table:
        behind = np.zeros(int(at[-1]) + LONG)
        behind[at] = np.asarray(table["behind"], float) * fps
        fps = Film(fps, behind)
    k = cam.size[0] / size[0]
    M = np.c_[np.repeat(at, n), table["marks"][:, :2] * k, table["marks"][:, 2]].astype(np.float64)
    M = M[when(fps, M[:, 0]) > M[:, 0] - REPEATED]
    robots = tracked(tracks, t[0], int(at[-1]) + 1, fps)
    x, y, w, h = (v * k for v in area)
    arcs = find(M, cam, robots, fps, (x, y, x + w, y + h), say=say)
    if arcs is None:
        return []
    Q = M[moving(M)]
    uv = Q[np.maximum(arcs.j, 0), 1:3]
    many = np.ones(len(arcs))
    if blobs is not None and len(blobs):
        B = np.asarray(blobs, float).copy()
        B[:, 0] = (B[:, 0] - t[0]) * fps
        near = np.abs(B[:, 0] - np.round(B[:, 0])) < 0.26  # blobs may come at twice the rate
        B = B[near]
        B[:, 0] = np.round(B[:, 0])
        B[:, 1:3] *= k
        B[:, 4:6] *= k
        B[:, 3] *= k * k
        many = lumps(arcs, uv, B[np.argsort(B[:, 0], kind="stable")], cam, fps)
    side = SIDE[arcs.who]
    down, off, sure = goes_in(arcs.X, side)
    p, v = fly(arcs.X, ((arcs.start - arcs.f0) / fps)[:, None])
    floor, _ = comes_down(arcs.X, R)
    out = []
    for i in np.argsort(arcs.start):
        hit = arcs.j[i] >= 0
        pts = [(t[0] + f / fps, a / k, b / k) for f, (a, b) in zip(when(fps, arcs.F[i][hit]), uv[i][hit])]
        hub = ALLIANCES[side[i]]
        shot = off[i] < AT_HUB
        end = down[i] if shot else floor[i] if np.isfinite(floor[i]) else (arcs.stop[i] - arcs.f0[i]) / fps
        q, _ = fly(arcs.X[i][None], np.array([[end]]))
        top = min(pts, key=lambda c: c[2])
        slot = f"HP_{hub}" if arcs.who[i] >= 6 else f"{hub}{arcs.who[i] % 3}"
        lift = 0.0  # a thrown ball starts in a hand, not at the place it would have come from
        if arcs.who[i] >= 6:
            z = np.arange(0, 0.5, 1 / 60)
            lift = float(z[np.argmin(np.abs(fly(np.r_[p[i, 0], v[i, 0]][None], z[None])[0][0, :, 2] - 1.95))])
            a, b = fly(np.r_[p[i, 0], v[i, 0]][None], np.array([[lift]]))
            p[i, 0], v[i, 0] = a[0, 0], b[0, 0]
        t_out = t[0] + arcs.start[i] / fps + lift
        out.append(Launch(
            t0=pts[0][0], t1=pts[-1][0], start=pts[0][1:], end=pts[-1][1:], apex=top[1:], n_pieces=float(many[i]),
            rises=pts[0][2] - top[2], pts=pts, target=f"{hub}_hub" if sure[i] >= 0.5 else None, rising=True,
            entry_t=float(t[0] + arcs.f0[i] / fps + down[i]) if shot else None, release_t=float(t_out),
            arc={"slot": slot, "t": round(float(t_out), 3), "p": np.round(p[i, 0], 2).tolist(), "v": np.round(v[i, 0], 2).tolist(),
                 "end": round(float(t[0] + arcs.f0[i] / fps + end), 3), "to": np.round(q[0, 0], 2).tolist(),
                 "at_hub": bool(shot), "in": round(float(sure[i]), 2)}))
    return out
