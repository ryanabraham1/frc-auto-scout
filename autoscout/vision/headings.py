"""Which way each robot faces, measured from pictures of it.

The method, the two small networks (one for the wide shot, one for the side cameras; models/headings.pt) and
the file of which side of a team's robot is its front (models/headings-fronts.json) are those of FRC Vision
Scout by Jonathan Norris (https://github.com/jonathannorris/frc-vision-scout, src/frc_vision_scout/headings.py),
MIT licensed, copyright (c) 2026 Jonathan Norris; models/licenses/headings-MIT.txt is the licence text. On 12
real matches kept out of their training, the wide shot and a side camera, measured separately, were 4 degrees
apart in the middle case and within 15 degrees 94 times in 100.

  looks   five times a second every robot box, in the wide shot and in the side cameras, becomes one small
          picture at the same scale (64 px per metre, turned to nothing), and the network says how likely each
          of 120 headings is, relative to the line of sight
  track   each look goes to the tracked robot standing there, and the looks of one robot, over time and from
          all cameras, become one heading course: a robot turns, it does not jump

A robot is close to square, so the angle to within a quarter turn is much surer than which side is the front.
The two are told apart in the result: `sure` is "f" (angle and front), "a" (angle; the front is a guess), "u"
(a guess) or "-" (not looked at then). Headings are degrees on the field, 0 = +x (away from the BLUE wall),
90 = +y.
"""
from __future__ import annotations

import functools
import json
import math

import cv2
import numpy as np

from .. import config

WEIGHTS = config.ROOT / "models" / "headings.pt"
FRONTS = config.ROOT / "models" / "headings-fronts.json"
YEARS = (2026,)  # the networks were taught on this game's robots
HZ = 5
MIN_CONF = 0.30  # weaker boxes are not looked at
PX_PER_M, TILE_W, TILE_H, TILE_CX, TILE_CY = 64.0, 104, 72, 52, 49  # the bumper's middle is at (52, 49)
NB = 120  # headings of 3 degrees
Z_POINT = 0.10  # m: the bumper's height
# The networks were taught with pictures centred on the middle of the bumper facing the camera. That is this far
# behind the bottom of our boxes (measured on 115 robots at three events: 0.14 to 0.16 m, whichever the event).
BEHIND_FOOT = 0.15
VIEW_RANGE_M = 12.0  # side camera: robots farther than this are not looked at
HIDDEN_MAX = 0.5  # side camera: share of the box behind a broadcast graphic
CUT_PX = 6  # side camera: a box this near the picture's edge, or a graphic below it, is cut off
LINK_M, LINK_CLEAR_M = 1.2, 0.5  # look -> robot: its colour, the nearest one, clearly nearer than the next
TEMPER, FLOOR = 0.35 * math.sqrt(2), 0.10  # looks 0.2 s apart are not independent; a look can be plain wrong
TURN = (60.0, 200.0, 0.15)  # deg/s: one sigma of slow and of fast turning, share of fast turning
TURN_MAX, TURN_FLOOR = 300.0, 1e-5  # deg/s: nothing turns faster; the floor
MOVE_M, TURN_DEG, STILL = 0.25, 12.0, 0.01  # _news
SUPPORT_S = 20.0  # _support
GAP_S = 0.35  # farther than this from a look: no heading
ANGLE_SURE, FRONT_SURE = 0.60, 0.94
WIDE = "wide"


def wrap90(a):
    return (np.asarray(a, float) + 45.0) % 90.0 - 45.0


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------------------------------------ the pictures
def _geometry(cam, dets):
    """For boxes in one camera: field xy of the bumper point, its pixel, the scale there (px/m), the bearing and
    how far down the camera looks (degrees). Rows of nan where the box's foot is not on the floor."""
    foot = np.array([d.foot for d in dets], float).reshape(-1, 2)
    c = np.asarray(cam.centre, float)
    p = cam.floor(foot)
    away = p - c[:2]
    rng = np.linalg.norm(away, axis=1)
    away = away / np.maximum(rng, 1e-6)[:, None]
    p, rng = p + BEHIND_FOOT * away, rng + BEHIND_FOOT
    across = np.c_[-away[:, 1], away[:, 0]] / 2
    flat = np.nan_to_num(p)
    px, a, b = (cam.project(np.c_[q, np.full(len(q), Z_POINT)]) for q in (flat, flat + across, flat - across))
    return {"xy": p, "px": px, "ppm": np.linalg.norm(a - b, axis=1), "range": rng,
            "az": np.degrees(np.arctan2(away[:, 1], away[:, 0])),
            "dep": np.degrees(np.arctan2(c[2] - Z_POINT, rng))}


def _tile(im, u, v, ppm, rect):
    """The robot's picture at PX_PER_M with its bumper point at (TILE_CX, TILE_CY); grey outside `rect`."""
    k = ppm / PX_PER_M
    x0, y0 = int(round(u - TILE_CX * k)), int(round(v - TILE_CY * k))
    x1, y1 = int(round(u + (TILE_W - TILE_CX) * k)), int(round(v + (TILE_H - TILE_CY) * k))
    cx0, cy0, cx1, cy1 = max(x0, rect[0]), max(y0, rect[1]), min(x1, rect[2]), min(y1, rect[3])
    if cx1 <= cx0 or cy1 <= cy0 or x1 - x0 < 2 or y1 - y0 < 2:
        return None
    a = im[cy0:cy1, cx0:cx1]
    if (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
        a = cv2.copyMakeBorder(a, cy0 - y0, y1 - cy1, cx0 - x0, x1 - cx1, cv2.BORDER_CONSTANT, value=(90,) * 3)
    return cv2.resize(a, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_CUBIC)


def _hidden(d, covers) -> float:
    return sum(max(0.0, min(d.x1, cx + cw) - max(d.x0, cx)) * max(0.0, min(d.y1, cy + ch) - max(d.y0, cy))
               for cx, cy, cw, ch in covers) / max(d.w * d.h, 1.0)


def _whole(d, rect, covers) -> bool:
    """Does a side camera show enough of this robot to judge it, bumper included?"""
    x0, y0, x1, y1 = rect
    floor = min([y1, *(cy for cx, cy, cw, _ in covers if min(d.x1, cx + cw) - max(d.x0, cx) > 0.25 * d.w)])
    return d.x0 >= x0 + CUT_PX and d.x1 <= x1 - CUT_PX and d.y1 <= floor - CUT_PX and _hidden(d, covers) < HIDDEN_MAX


# ------------------------------------------------------------------------------------------------- the network
def _build(c: tuple):
    import torch
    from torch import nn

    class Net(nn.Module):
        """3 x 72 x 104 picture + (angle down, log size) -> 120 headings relative to the line of sight."""

        def __init__(self):
            super().__init__()
            layers, i = [], 3
            for k, o in enumerate(c):
                layers += [nn.Conv2d(i, o, 5 if k == 0 else 3, 2 if k == 0 else 1, 2 if k == 0 else 1, bias=False),
                           nn.BatchNorm2d(o), nn.ReLU(True)]
                if k:
                    layers += [nn.Conv2d(o, o, 3, 1, 1, groups=o, bias=False), nn.Conv2d(o, o, 1, bias=False),
                               nn.BatchNorm2d(o), nn.ReLU(True)]
                if 0 < k < 3:
                    layers += [nn.MaxPool2d(2)]
                i = o
            self.f = nn.Sequential(*layers, nn.MaxPool2d(2))
            self.sq = nn.Conv2d(i, 32, 1)
            self.h = nn.Sequential(nn.Dropout(.3), nn.Linear(32 * 4 * 6 + 2, 160), nn.ReLU(True), nn.Dropout(.3),
                                   nn.Linear(160, NB))

        def forward(self, x, e):
            return self.h(torch.cat([torch.relu(self.sq(self.f(x))).flatten(1), e], 1))

    return Net()


@functools.lru_cache(maxsize=2)
def _nets(device: str) -> dict:
    import torch

    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    out = {}
    for name, kind in (("field", WIDE), ("view", "side")):
        w = saved[name]
        sizes = tuple(v.shape[0] for k, v in w.items() if k.startswith("f.") and v.dim() == 4 and min(v.shape[1:3]) > 1)
        net = _build(sizes)
        net.load_state_dict(w)
        out[kind] = net.eval().to(device)
    return out


def look(tiles: np.ndarray, dep, ppm, wide: np.ndarray, device: str | None = None, batch: int = 256) -> np.ndarray:
    """(n, 120) probabilities of each heading relative to the line of sight. Every picture is also looked at
    mirrored: its answer must be the mirrored one."""
    import torch

    device = device or config.device()
    nets, out = _nets(device), np.zeros((len(tiles), NB), np.float32)
    e = np.c_[(np.asarray(dep, float) - 12) / 8, np.log(np.asarray(ppm, float) / 100)].astype(np.float32)
    flip = torch.from_numpy((-np.arange(NB)) % NB).to(device)
    with torch.inference_mode():
        for kind, mine in ((WIDE, wide), ("side", ~wide)):
            idx = np.flatnonzero(mine)
            for s in range(0, len(idx), batch):
                j = idx[s:s + batch]
                x = torch.from_numpy(tiles[j]).to(device).permute(0, 3, 1, 2).float().div_(255).sub_(.42).div_(.25)
                ee = torch.from_numpy(e[j]).to(device)
                p = torch.softmax(nets[kind](x, ee), 1) + torch.softmax(nets[kind](x.flip(-1), ee), 1)[:, flip]
                out[j] = (p / 2).cpu().numpy()
    return out


class Looks:
    """Collects a match's looks while the video plays. `add` cuts the pictures of one frame out; the network sees
    them a few hundred at a time. `table` gives everything seen, for `track`."""

    COLUMNS = ("t", "cam", "blue", "x", "y", "az", "p")

    def __init__(self, wide_cam, device: str | None = None, batch: int = 256):
        self.cam, self.device, self.batch = wide_cam, device, batch
        self.cams = [WIDE]
        self.wait: list[tuple] = []
        self.rows: list[tuple] = []

    def add(self, t: float, frame: np.ndarray, wide: list, view, panels: np.ndarray | None = None, seen=None) -> None:
        """wide: the wide shot's boxes, full-frame px; view: the wide shot's (x, y, w, h). seen: what
        multicam.Closeups.detect returned for this frame, whose pictures are in `panels`."""
        x, y, w, h = view
        firm = [d for d in wide if d.alliance and d.conf >= MIN_CONF]
        self._cut(t, frame, 0, self.cam, firm, (x, y, x + w, y + h))
        for v in (seen[0] if seen else ()):
            if v.cam is None:
                continue
            if v.name not in self.cams:
                self.cams.append(v.name)
            rx, ry, rw, rh = v.rect
            rect = (rx, ry + 2, rx + rw, ry + rh)  # a coloured line runs along the top of the panels
            dets = [d for d in seen[1].get(v.name, ()) if d.alliance and d.conf >= MIN_CONF and _whole(d, rect, v.covers)]
            self._cut(t, panels, self.cams.index(v.name), v.cam, dets, rect, v.covers)
        if len(self.wait) >= self.batch:
            self._run()

    def _cut(self, t, im, cam_no, cam, dets, rect, covers=()) -> None:
        if not dets:
            return
        g = _geometry(cam, dets)
        for i, d in enumerate(dets):
            if not np.isfinite([*g["xy"][i], *g["px"][i], g["ppm"][i]]).all() or g["ppm"][i] < 8:
                continue
            if cam_no and g["range"][i] > VIEW_RANGE_M:
                continue
            tile = _tile(im, *g["px"][i], g["ppm"][i], rect)
            if tile is not None:
                self.wait.append((t, cam_no, d.alliance == "blue", *g["xy"][i], g["az"][i], g["dep"][i], g["ppm"][i], tile))

    def _run(self) -> None:
        if not self.wait:
            return
        w, self.wait = self.wait, []
        p = look(np.stack([r[8] for r in w]), [r[6] for r in w], [r[7] for r in w], np.array([r[1] == 0 for r in w]),
                 self.device)
        self.rows += [(*r[:6], q) for r, q in zip(w, p)]

    def table(self) -> dict:
        self._run()
        if not self.rows:
            return {}
        cols = dict(zip(self.COLUMNS, zip(*self.rows)))
        return {"t": np.array(cols["t"], float), "cam": np.array(cols["cam"], np.uint8), "blue": np.array(cols["blue"], bool),
                **{k: np.array(cols[k], np.float32) for k in ("x", "y", "az")},
                # square roots keep the small ones when stored in a byte
                "p": np.rint(np.sqrt(np.array(cols["p"])) * 255).astype(np.uint8)}


# --------------------------------------------------------------------------------------------------- over time
def _summary(P: np.ndarray, path: np.ndarray | None = None):
    """Probabilities -> angle [0, 90), its certainty (within 9 degrees), quarter 0-3, the quarter's certainty;
    along `path` when given, else at each row's own highest."""
    q, i, w = P.reshape(len(P), 4, 30).sum(1), np.arange(len(P)), np.arange(-3, 4)
    k = q.argmax(1) if path is None else path % 30
    m = np.stack([q[i, (k + j) % 30] for j in w], 1)
    raw = 3 * k + 3 * (m * w).sum(1) / np.maximum(m.sum(1), 1e-9)
    s = np.stack([sum(P[i, (k + 30 * z + j) % NB] for j in w) for z in range(4)], 1)
    z = s.argmax(1) if path is None else path // 30
    return raw % 90, m.sum(1), (z + np.floor(raw / 90).astype(int)) % 4, s[i, z] / np.maximum(s.sum(1), 1e-9)


def _news(a90: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """How much each look at one robot by one camera adds on which side is the front: 1 once the robot has moved
    or turned since the last look that counted, else next to nothing. A parked robot gives the same picture again
    and again, and a wrong front seen a hundred times is still one wrong front."""
    out, k = np.full(len(a90), STILL), 0
    for i in range(len(a90)):
        if i == 0 or np.hypot(*(xy[i] - xy[k])) >= MOVE_M or abs(float(wrap90(a90[i] - a90[k]))) >= TURN_DEG:
            out[i], k = 1.0, i
    return out


def _evidence(p: np.ndarray, az: np.ndarray, news: np.ndarray) -> np.ndarray:
    """Headings relative to the line of sight -> log evidence over field headings 0, 3 ... 357: the angle to a
    quarter turn, and which quarter, the second weighed by `news`."""
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
    b = np.arange(NB)[None] - np.asarray(az, float)[:, None] / 3.0
    f = np.floor(b).astype(int)
    w, i = b - f, np.arange(len(p))[:, None]
    q = (1 - w) * p[i, f % NB] + w * p[i, (f + 1) % NB]
    ang = np.tile(q.reshape(len(q), 4, -1).sum(1), (1, 4)) / 4
    full, flat = (np.log((1 - FLOOR) * v + FLOOR / NB) for v in (q, ang))
    return TEMPER * (flat + news[:, None] * (full - flat))


def _kernel(dt: float) -> np.ndarray:
    """How likely each turn is within dt: mostly slow, sometimes fast, never faster than TURN_MAX (but for a floor,
    so that a front wrong from the start can still be put right by a lot of evidence)."""
    d = np.abs(wrap180(np.arange(NB) * 3.0))
    slow, fast, share = TURN

    def g(s):
        x = np.exp(-.5 * (d / max(s * dt, 1.2)) ** 2)
        return x / x.sum()

    k = np.where(d <= max(TURN_MAX * dt, 6), (1 - share) * g(slow) + share * g(fast), 0)
    return (1 - TURN_FLOOR) * k / k.sum() + TURN_FLOOR / NB


def _smooth(E: np.ndarray, dt: float):
    """Log evidence on an even time grid -> probabilities, and the single likeliest course, which never makes a
    turn no robot can make just because two answers are close."""
    n, k = len(E), _kernel(dt)
    K, L = np.fft.rfft(k), E - E.max(1, keepdims=True)
    e = np.exp(L)
    turn = lambda x: np.maximum(np.fft.irfft(np.fft.rfft(x) * K, NB), 1e-12)  # noqa: E731
    A, a = np.zeros((n, NB)), np.full(NB, 1 / NB)
    for t in range(n):
        a = (turn(a) if t else a) * e[t]
        a /= a.sum()
        A[t] = a
    P, b = np.zeros_like(A), np.ones(NB)
    for t in range(n - 1, -1, -1):
        P[t] = A[t] * b
        P[t] /= P[t].sum()
        b = turn(b * e[t])
        b /= b.sum()
    i = np.arange(NB)
    M, back, v = np.log(k[(i[:, None] - i[None]) % NB]), np.zeros((n, NB), np.uint8), L[0].copy()
    for t in range(1, n):
        c = M + v[None]
        back[t] = c.argmax(1)
        v = c[i, back[t]] + L[t]
    path = np.zeros(n, int)
    path[-1] = int(v.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return P, path


def _support(t, agree, weight) -> np.ndarray:
    """Per look of one robot: the share of the looks within SUPPORT_S whose own front agrees with the course.
    A course can hold a wrong front for long; the looks around it then disagree."""
    cw, ca = np.r_[0, np.cumsum(weight)], np.r_[0, np.cumsum(weight * agree)]
    a, b = np.searchsorted(t, t - SUPPORT_S), np.searchsorted(t, t + SUPPORT_S, "right")
    return (ca[b] - ca[a] + .3) / (cw[b] - cw[a] + .9)


def link(looks: dict, tracks: dict) -> np.ndarray:
    """The track key ("red0") each look belongs to, "" for none: its colour, standing nearest and clearly nearer
    than the next. tracks: {key: rows (t, x, y, ...)}, positions as the wide shot's boxes give them."""
    t = looks["t"]
    keys, D = list(tracks), np.full((len(t), len(tracks)), np.inf)
    for j, k in enumerate(keys):
        rows = tracks[k]
        if not rows:
            continue
        T, X = np.array([r[0] for r in rows], float), np.array([r[1:3] for r in rows], float)
        i = np.clip(np.searchsorted(T, t), 1, max(len(T) - 1, 1))
        i = np.minimum(i, len(T) - 1)
        i = np.where(np.abs(T[i - 1] - t) < np.abs(T[i] - t), i - 1, i)
        ok = (np.abs(T[i] - t) < 0.15) & (looks["blue"] == k.startswith("blue"))
        D[ok, j] = np.hypot(X[i, 0] - looks["x"], X[i, 1] - looks["y"])[ok]
    near = np.sort(D, 1)
    ok = near[:, 0] < LINK_M
    if len(keys) > 1:
        ok &= near[:, 1] > near[:, 0] + LINK_CLEAR_M
    out = np.where(ok, np.array(keys)[D.argmin(1)], "")
    # one look per robot, camera and moment: the nearest
    taken = set()
    for i in np.argsort(near[:, 0], kind="stable"):
        if out[i]:
            who = (out[i], int(looks["cam"][i]), round(float(t[i]), 2))
            if who in taken:
                out[i] = ""
            taken.add(who)
    return out


@functools.lru_cache(maxsize=1)
def _fronts() -> dict:
    return json.loads(FRONTS.read_text(encoding="utf-8"))


def front_of(team, event_key: str) -> tuple[int, bool]:
    """(quarter turns from the side the network calls the front, may this team's front be called sure)."""
    f = _fronts()["teams"].get(str(team)) or _fronts()["events"].get(event_key) or {}
    return int(f.get("turn", 0)), bool(f.get("settled"))


def track(looks: dict, tracks: dict, identity: dict, event_key: str, t0: float, t1: float) -> dict:
    """{"hz", "t0", "robots": {track key: {"deg": [int or None], "sure": "ffa-u..."}}}: sample k at t0 + k / hz s
    of video time. identity: {track key: team}, for which side is the front."""
    out = {"hz": HZ, "t0": round(t0, 3), "robots": {}}
    n = int((t1 - t0) * HZ) + 1
    if not looks or n < 2:
        return out
    P = (looks["p"].astype(np.float32) / 255.0) ** 2
    P /= np.maximum(P.sum(1, keepdims=True), 1e-9)
    rel, _, own, qf = _summary(P)
    az, xy = looks["az"].astype(float), np.c_[looks["x"], looks["y"]].astype(float)
    a90, a360 = (rel + az) % 90, rel + 90 * own + az
    who, step = link(looks, tracks), np.rint((looks["t"] - t0) * HZ).astype(int)
    for key in tracks:
        g = np.flatnonzero((who == key) & (step >= 0) & (step < n))
        g = g[np.argsort(looks["t"][g], kind="stable")]
        if len(g) < 3:
            continue
        news = np.ones(len(g))
        for c in np.unique(looks["cam"][g]):
            mine = looks["cam"][g] == c
            news[mine] = _news(a90[g[mine]], xy[g[mine]])
        E = np.zeros((n, NB))
        np.add.at(E, step[g], _evidence(P[g], az[g], news))
        ang, sure, quarter, front = _summary(*_smooth(E, 1 / HZ))
        course = (ang + 90 * quarter)[step[g]]
        sup = _support(looks["t"][g], np.abs(wrap180(a360[g] - course)) < 45,
                       np.maximum(qf[g] - .4, .02) * np.maximum(news, .05))
        at = np.unique(step[g])
        front = front * np.interp(np.arange(n), at, [sup[step[g] == s].mean() for s in at])
        has = np.abs(np.arange(n)[:, None] - at[None]).min(1) <= max(1, int(GAP_S * HZ))
        turn, settled = front_of(identity.get(key), event_key)
        deg = np.rint(ang + 90 * ((quarter + turn) % 4)).astype(int) % 360
        ok = sure >= ANGLE_SURE
        flag = np.where(~has, "-", np.where(~ok, "u", np.where((front >= FRONT_SURE) & settled, "f", "a")))
        out["robots"][key] = {"deg": [int(d) if h else None for d, h in zip(deg, has)], "sure": "".join(flag)}
    return out
