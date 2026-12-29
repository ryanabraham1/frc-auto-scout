"""Where each large game piece goes, and who sent it there.

`vision/held_pieces.py` finds the round pieces ten times a second. Here they are followed from sample to
sample (`link`), and a path that goes into a goal (`entries`) is walked back to where it came from
(`origins`): the robot whose floor spot it stayed above, or the place outside the field where a human
player stands. That is the scorer whatever time the score is posted.

Goals and stations are 3D boxes in field metres, given by the game: nothing here knows one game's rules.
"""
from __future__ import annotations

import numpy as np

from . import held_pieces

GAP_S = 0.45  # a path survives this long unseen
GATE, GATE_S = 1.6, 12.0  # piece radii a path may be off its forecast, plus this many per second unseen
SIZE_JUMP = 0.45  # log ratio of the radius between two sightings of one piece
SMALLEST = 0.55  # of the radius a piece has at the far end of the field: smaller blobs are not pieces
JOIN_S = 1.0  # s between the end of one path and the start of the one it goes on as...
JOIN, JOIN_V, JOIN_SIZE = 3.0, 6.0, 0.7  # ...and piece radii (plus this many per second), and log ratio of the radius
STEADY_S, STEADY = 0.25, 3.0  # s either side, and piece radii per second a held piece may move over its robot
BACK_S = 4.0  # s before a piece goes in, searched for who had it
SIZE_W = (1.0, 2.5)  # misfit, in piece radii, of a sighting e times too small (partly hidden) | too large
AHEAD_S = 0.4  # s a path that ends beside a goal is carried on
SAME_S = 0.7  # s: two entries closer than this, at one place, are one piece
IN_BOX = 1.0  # misfit up to which a sighting is in a box...
NEAR_BOX = 1.5  # ...and this much more for a goal beside the one it is in


def link(balls: np.ndarray, r_min: float = 0.0) -> list[np.ndarray]:
    """Paths of at least three sightings, each an array of [t, x, y, r], from every sighting of the match."""
    from scipy.optimize import linear_sum_assignment

    B = balls[balls[:, 3] > max(r_min, 0.0)]
    B = B[np.argsort(B[:, 0], kind="stable")]
    live, done = [], []
    cuts = np.flatnonzero(np.diff(B[:, 0])) + 1
    for b in np.split(B, cuts) if len(B) else []:
        t = b[0, 0]
        done += [p for p in live if t - p[-1][0] > GAP_S]
        live = [p for p in live if t - p[-1][0] <= GAP_S]
        taken = set()
        if live:
            last = np.array([p[-1] for p in live])
            prev = np.array([p[-2] if len(p) > 1 else p[-1] for p in live])
            dt = t - last[:, 0]
            v = (last[:, 1:3] - prev[:, 1:3]) / np.maximum(last[:, 0] - prev[:, 0], 0.05)[:, None]
            size = np.abs(np.log(b[None, :, 3] / last[:, 3, None]))
            # a piece keeps moving or was just let go / caught: forecast both ways
            off = np.minimum(*(np.hypot(*np.moveaxis(b[None, :, 1:3] - at[:, None], 2, 0))
                               for at in (last[:, 1:3], last[:, 1:3] + v * dt[:, None])))
            off = off / last[:, 3, None]
            cost = np.where((off < GATE + GATE_S * dt[:, None]) & (size < SIZE_JUMP), off + 2 * size, 1e3)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e3:
                    live[i].append(b[j])
                    taken.add(j)
        live += [[b[j]] for j in range(len(b)) if j not in taken]
    return [np.array(p) for p in done + live if len(p) >= 3]


def smallest(cam, field, radius_m: float) -> float:
    """The radius in px under which a blob is no piece anywhere on the field."""
    corners = np.array([[x, y, 0.0] for x in (0.0, field.length) for y in (0.0, field.width)])
    return SMALLEST * float(cam.K[0, 0]) * radius_m / float(cam.depth(corners).max())


def seen_at(tracks: dict, tol: float = 0.15):
    """where(t) -> {robot: (x, y)} of the robots seen within tol s of t. tracks: robot -> [(t, x, y, observed, ...)]."""
    rows = {s: np.array([r[:3] for r in rr if r[3]], float).reshape(-1, 3) for s, rr in tracks.items()}

    def where(t):
        out = {}
        for s, q in rows.items():
            k = int(np.searchsorted(q[:, 0], t))
            i = min((i for i in (k - 1, k) if 0 <= i < len(q)), key=lambda i: abs(q[i, 0] - t), default=None)
            if i is not None and abs(q[i, 0] - t) <= tol:
                out[s] = (q[i, 1], q[i, 2])
        return out
    return where


class Boxes:
    """Places a piece can be, as 3D boxes in field metres: {name: ((x0, y0, z0), (x1, y1, z1))}."""

    def __init__(self, cam, boxes: dict, radius_m: float):
        self.names = list(boxes)
        self.xy, self.r = [], []
        for lo, hi in boxes.values():
            axes = [np.linspace(a, b, max(2, int(np.ceil((b - a) / radius_m)) + 1)) for a, b in zip(lo, hi)]
            pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            depth = np.maximum(cam.depth(pts), 0.5)
            self.xy.append(cam.project(pts))
            self.r.append(float(cam.K[0, 0]) * radius_m / depth)

    def misfit(self, P: np.ndarray) -> np.ndarray:
        """(sightings, boxes): how badly the best spot in each box explains a sighting's place and size."""
        out = np.zeros((len(P), len(self.names)))
        for j, (xy, r) in enumerate(zip(self.xy, self.r)):
            d = np.hypot(P[:, 1, None] - xy[None, :, 0], P[:, 2, None] - xy[None, :, 1]) / r
            big = np.log(P[:, 3, None] / r)
            out[:, j] = (d + np.where(big > 0, SIZE_W[1], -SIZE_W[0]) * big).min(axis=1)
        return out


def _joined(paths: list[np.ndarray], resting: np.ndarray) -> dict[int, int]:
    """{path: the path it goes on from}: a piece lost for a moment (hidden, or too fast) starts a new path. Each
    path goes on in one other at most, and one that came to rest in a goal in none."""
    out: dict = {}
    first, last = np.array([p[0] for p in paths]), np.array([p[-1] for p in paths])
    free = ~resting
    for i in np.argsort(first[:, 0], kind="stable"):
        t, x, y, r = first[i]
        dt = t - last[:, 0]
        off = np.hypot(last[:, 1] - x, last[:, 2] - y) / r - JOIN_V * dt
        off[~(free & (dt > 0) & (dt <= JOIN_S) & (np.abs(np.log(last[:, 3] / r)) < JOIN_SIZE))] = np.inf
        k = int(off.argmin())
        if off[k] <= JOIN:
            out[int(i)] = k
            free[k] = False
    return out


def _runs(inside: np.ndarray, t: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) of each spell inside, over blinks up to GAP_S."""
    out: list = []
    for i in np.flatnonzero(inside):
        if out and t[i] - t[out[-1][1]] <= GAP_S:
            out[-1] = (out[-1][0], int(i))
        else:
            out.append((int(i), int(i)))
    return out


def _ahead(P: np.ndarray) -> np.ndarray:
    """Where a path that ends would have gone on to in the next AHEAD_S."""
    Q = P[P[:, 0] >= P[-1, 0] - 0.35]
    if len(Q) < 3:
        return P[-1:]
    v = (Q[-1, 1:3] - Q[0, 1:3]) / (Q[-1, 0] - Q[0, 0])
    dt = np.arange(0.0, AHEAD_S + 0.01, 0.1)
    return np.c_[P[-1, 0] + dt, P[-1, 1:3] + v * dt[:, None], np.full(len(dt), P[-1, 3])]


def entries(paths: list[np.ndarray], goals: Boxes, through=()) -> list[dict]:
    """Every piece that went into a goal: [{"t", "t_out", "goals", "back"}], in time order. goals: {goal: misfit},
    more than one when they overlap in the picture. back: the piece's sightings up to then.

    A piece is in a goal it stays in when its path ends there, or ends on its way there (behind the pieces
    already in it): one that bounces out again is not, and one only ever seen inside went in some other time.
    A goal in `through` is passed through: every spell in it counts."""
    stay = [j for j, g in enumerate(goals.names) if g not in through]
    out: list = []
    fit = [goals.misfit(P) for P in paths]
    goes_on = _joined(paths, np.array([bool(stay) and E[-1, stay].min() <= IN_BOX for E in fit])) if paths else {}

    def before(i, t):
        P = paths[i][paths[i][:, 0] <= t]
        while i in goes_on and P[0, 0] > t - BACK_S:
            i = goes_on[i]
            P = np.vstack([paths[i], P])
        return P[P[:, 0] >= t - BACK_S]

    def add(i, a, b, t_in, t_out, E, js):
        fits = {goals.names[j]: float(np.median(E[a:b + 1, j])) for j in js}
        fits = {g: e for g, e in fits.items() if e <= IN_BOX + NEAR_BOX} or {min(fits, key=fits.get): min(fits.values())}
        out.append({"t": float(t_in), "t_out": float(t_out), "goals": fits, "back": before(i, t_in)})

    for i, (P, E) in enumerate(zip(paths, fit)):
        for j, goal in enumerate(goals.names):
            if goal in through:
                for a, b in _runs(E[:, j] <= IN_BOX, P[:, 0]):
                    if b - a >= 2:
                        add(i, a, b, P[a, 0], P[b, 0], E, [j])
        if not stay:
            continue
        runs = _runs(E[:, stay].min(axis=1) <= IN_BOX, P[:, 0])
        if runs and P[-1, 0] - P[runs[-1][1], 0] <= 0.25:
            a, b = runs[-1]
            add(i, a, b, P[a, 0], P[b, 0], E, stay)
        else:
            F = goals.misfit(_ahead(P))
            k = int(F[:, stay].min(axis=1).argmin())
            if F[k, stay].min() > IN_BOX:
                continue
            add(i, k, k, P[-1, 0], P[-1, 0], F, stay)
        if (goals.misfit(out[-1]["back"])[:, stay].min(axis=1) > IN_BOX).sum() < 2:
            out.pop()
    out.sort(key=lambda e: e["t"])
    kept: list = []
    for e in out:  # one piece can be told twice, by two paths
        x, y, r = e["back"][-1, 1:]
        same = next((k for k in kept if set(k["goals"]) & set(e["goals"]) and np.hypot(*(k["back"][-1, 1:3] - (x, y))) <= 3 * r
                     and e["t"] - (k["t_out"] if set(k["goals"]) & set(through) else k["t"]) <= SAME_S), None)
        if same is None:
            kept.append(e)
        else:
            same["t_out"] = max(same["t_out"], e["t_out"])
            if len(e["back"]) > len(same["back"]):
                same.update(back=e["back"], goals=e["goals"])
    return kept


def origins(cam, back: np.ndarray, where, stations: Boxes, radius_m: float) -> dict:
    """Where a piece was before: {robot or station: sightings}. where(t) -> {robot: (x, y)}. A sighting is a
    robot's when it is on the line above its floor spot, and the more so the better it fits and the steadier it
    stays there: a piece flying past in front of a robot does not. It is a station's in its box. Shared when
    it could be either's."""
    names: list = list(stations.names)
    W = np.zeros((len(back), len(names)))
    if len(back):
        E = stations.misfit(back)
        W = np.where(E <= IN_BOX, 1.0 / (1.0 + E), 0.0)
    spots = [where(t) for t in back[:, 0]]
    for s in dict.fromkeys(s for spot in spots for s in spot):
        idx = [i for i, spot in enumerate(spots) if s in spot]
        P, xy = back[idx], np.array([spots[i][s] for i in idx])
        off = (P[:, 1:3] - cam.project(np.c_[xy, np.zeros(len(xy))])) / P[:, 3, None]
        w = np.zeros(len(back))
        for n, i in enumerate(idx):
            e, size_ok, _ = held_pieces.fit(cam, P[n, 1:], *xy[n], radius_m)
            if size_ok and e <= held_pieces.FIT_MAX:
                near = np.flatnonzero(np.abs(P[:, 0] - P[n, 0]) <= STEADY_S)
                a, b = near[0], near[-1]
                speed = np.hypot(*(off[b] - off[a])) / max(P[b, 0] - P[a, 0], 0.1)
                w[i] = 1.0 / (1.0 + e) / (1.0 + speed / STEADY)
        names.append(s)
        W = np.c_[W, w]
    votes = (W * W / np.maximum(W.sum(axis=1, keepdims=True), 1e-9)).sum(axis=0)
    return {s: float(v) for s, v in zip(names, votes) if v > 0}
