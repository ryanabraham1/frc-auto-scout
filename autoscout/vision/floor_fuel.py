"""FUEL lying and rolling on the carpet, as the wide shot sees it (2026).

A small network (models/fuel-middles.pt) marks the middle of every ball in the picture, five times a second. The solved
camera says where on the carpet a ball at that pixel would lie; marks that cannot be a ball on the carpet are dropped:
what a robot carries, what is seen through a HUB, what flies. The rest is linked from look to look into balls that stay,
roll and are taken away.

In a heap, and in the block the match starts with, the lights often burn the FUEL into one yellow patch without a line
in it. So every look also notes which places on the carpet are yellow all over (`Places`): the block stands as the manual
lays it out until its places are seen empty, and other yellow carpet no ball was marked on is filled with FUEL lying
side by side.

    looks = FloorFuel(cam)                       while the video is read
    looks.add(t, frame, view, boxes)             boxes: the robots' boxes (full-frame px) at that moment
    save(path, looks.table())
    track(table, cam, start, end)                -> {"hz", "balls", "open"} for the result and the 3D replay
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .. import config

WEIGHTS = config.ROOT / "models" / "fuel-middles.pt"
YEARS = (2026,)
HZ = 5
R = 0.075  # m, a ball's radius
FIELD = (16.54, 8.07)
SURE = 0.35  # a mark under this is not a ball
HUBS = ((4.626, 4.035), (11.914, 4.035))
HUB_HALF, HUB_TOP = 0.597, 1.45
STILL = 0.10  # m between two looks: the same ball lying still
FASTEST = 3.0  # m/s a ball is followed at on the carpet
LOST = 3  # looks a ball may go unseen in the open before it counts as gone
HIDDEN = 40  # and behind a robot
BLOCK = (12, 30)  # the FUEL the match starts with in the middle: rows along and across
BLOCK_SIZES = ((12 * 0.152, 30 * 0.151), (72 * 0.0254, 206 * 0.0254))  # m: pushed together, or filling the manual's box
PITCH = 0.155  # m between FUEL filled into yellow carpet
ALONE = 0.12  # m, no place is filled this close to a ball
CELL = 0.25  # m, the grid that says which parts of the carpet the camera sees


def _net(width: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def cb(a, b, s=1):
        return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class Res(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.a = cb(c, c)
            self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

        def forward(self, x):
            return F.relu(x + self.b(self.a(x)))

    class Net(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.d1 = cb(3, w, 2)
            self.d2 = nn.Sequential(cb(w, 2 * w, 2), Res(2 * w))
            self.d3 = nn.Sequential(cb(2 * w, 4 * w, 2), Res(4 * w))
            self.d4 = nn.Sequential(cb(4 * w, 6 * w, 2), Res(6 * w))
            self.u3, self.u2, self.u1, self.r1 = cb(10 * w, 4 * w), cb(6 * w, 2 * w), cb(3 * w, w), cb(w, w)
            self.o = nn.Conv2d(w, 1, 1)

        def forward(self, x):
            up = lambda q, r: F.interpolate(q, size=r.shape[-2:], mode="nearest")  # noqa: E731
            a = self.d1(x)
            b = self.d2(a)
            c = self.d3(b)
            c = self.u3(torch.cat([up(self.d4(c), c), c], 1))
            b = self.u2(torch.cat([up(c, b), b], 1))
            return self.o(self.r1(self.u1(torch.cat([up(b, a), a], 1))))

    return Net(width)


class Finder:
    """The middles of the balls in a picture: (n, 3) array of x, y, how sure."""

    def __init__(self, weights=WEIGHTS, device: str | None = None):
        import torch

        saved = torch.load(weights, map_location="cpu", weights_only=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"
        self.net = _net(saved["w"])
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()})
        self.net.eval().to(self.device, memory_format=torch.channels_last)
        if self.half:
            self.net.half()

    def __call__(self, img: np.ndarray, sure: float = SURE) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        h, w = img.shape[:2]
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None]
            _, xs, ys, s = self.peaks(F.pad(x, (0, -w % 16, 0, -h % 16)), sure)
            out = torch.stack([xs, ys, s], 1).cpu().numpy()
        return out[(out[:, 0] < w) & (out[:, 1] < h)]

    def peaks(self, x, sure: float = SURE):
        """The marks in a batch of pictures of one size (a tensor, sides a multiple of 16): which picture, x, y, how sure."""
        import torch
        import torch.nn.functional as F

        x = (x.half() if self.half else x.float()) / 255
        q = self.net(x.to(memory_format=torch.channels_last)).float().sigmoid()
        peak = (q == F.max_pool2d(q, 3, 1, 1)) & (q > sure)
        n, _, ys, xs = torch.nonzero(peak, as_tuple=True)
        # to a part of a pixel, from the marks beside the highest one
        p = F.pad(q, (1, 1, 1, 1), mode="replicate")[:, 0]
        around = lambda dy, dx: p[n, ys + 1 + dy, xs + 1 + dx].clamp_min(1e-4).log()  # noqa: E731
        mid = around(0, 0)
        part = lambda a, b: ((a - b) / (2 * (a + b - 2 * mid)).clamp(max=-1e-3)).clamp(-0.5, 0.5)  # noqa: E731
        dx, dy = part(around(0, -1), around(0, 1)), part(around(-1, 0), around(1, 0))
        return n, (xs + 0.5 + dx) * 2, (ys + 0.5 + dy) * 2, q[n, 0, ys, xs]


def ball_width(cam, spots: np.ndarray) -> np.ndarray:
    """How wide (px) a ball lying at each floor spot shows."""
    mid = np.c_[spots, np.full(len(spots), R)]
    return np.hypot(*(cam.project(mid + cam.R[0] * R) - cam.project(mid - cam.R[0] * R)).T)


def behind_hub(cam, spots: np.ndarray, z: float = R) -> np.ndarray:
    """Which floor spots the camera would see only through a HUB (or inside one)."""
    c, out = np.asarray(cam.centre, float), np.zeros(len(spots), bool)
    p = np.c_[spots, np.full(len(spots), z)]
    d = p - c
    d[np.abs(d) < 1e-9] = 1e-9
    for hx, hy in HUBS:
        a = (np.array([hx - HUB_HALF, hy - HUB_HALF, 0]) - c) / d
        b = (np.array([hx + HUB_HALF, hy + HUB_HALF, HUB_TOP]) - c) / d
        out |= np.maximum(np.minimum(a, b).max(1), 0) < np.minimum(np.maximum(a, b).min(1), 1)
    return out


def ball_yellow(img: np.ndarray) -> np.ndarray:
    """1 where a picture has the colour of FUEL, else 0."""
    import cv2

    b, g, r = cv2.split(img)
    strong = cv2.compare(cv2.subtract(cv2.min(g, r), b), 28, cv2.CMP_GT)
    return cv2.bitwise_and(strong, cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (17, 70, 0), (42, 255, 255))) & 1


def block(size=BLOCK_SIZES[0]) -> np.ndarray:
    """Where the FUEL lies in the block in the middle of the field before the match."""
    (along, across), (n, m) = size, BLOCK
    x, y = np.meshgrid((np.arange(n) + 0.5) * along / n - along / 2, (np.arange(m) + 0.5) * across / m - across / 2)
    return np.c_[x.ravel(), y.ravel()] + np.array(FIELD) / 2


class Places:
    """Places FUEL can lie, each with where it shows in the picture: the block's (in each size) first, then all over
    the carpet."""

    def __init__(self, cam):
        n, m = int(FIELD[0] / PITCH), int(FIELD[1] / (PITCH * 0.866))
        i, j = np.meshgrid(np.arange(n), np.arange(m))
        self.xy = np.r_[tuple(block(b) for b in BLOCK_SIZES) + (np.c_[((i + 0.5 * (j % 2)) * PITCH + 0.1).ravel(), (j * PITCH * 0.866 + 0.1).ravel()],)]
        at = np.c_[self.xy, np.full(len(self.xy), R)]
        self.size = cam.size[0]
        self.px, self.wide = cam.project(at), ball_width(cam, self.xy)
        self.ok = (cam.depth(at) > 0) & (self.wide > 5) & ~behind_hub(cam, self.xy) & (self.px > 4).all(1) & (self.px < np.array(cam.size) - 4).all(1)

    def full(self, frame: np.ndarray, view) -> np.ndarray:
        """Which places are yellow all over, where a ball lying there would show."""
        import cv2

        x, y, w, h = view
        k = frame.shape[1] / self.size
        s = cv2.integral(ball_yellow(frame[y: y + h, x: x + w]))
        half = 0.36 * self.wide * k
        a, b = np.round(self.px * k - half[:, None] - (x, y)), np.round(self.px * k + half[:, None] - (x, y))
        ok = self.ok & (a >= 0).all(1) & (b[:, 0] <= w) & (b[:, 1] <= h)
        out = np.zeros(len(ok), bool)
        (x0, y0), (x1, y1) = a[ok].astype(int).T, b[ok].astype(int).T
        out[ok] = s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0] > 0.9 * (x1 - x0) * (y1 - y0)
        return out


def _inside(px: np.ndarray, boxes: np.ndarray, side: float = 0.0, top: float = 0.0) -> np.ndarray:
    """Which pixels lie in one of the boxes, cut by these shares of its width (each side) and height (from the top)."""
    if not len(px) or not len(boxes):
        return np.zeros(len(px), bool)
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    x, y = px[:, None, 0], px[:, None, 1]
    return ((x > boxes[:, 0] + side * w) & (x < boxes[:, 2] - side * w) & (y > boxes[:, 1] + top * h) & (y < boxes[:, 3])).any(1)


def on_carpet(cam, marks: np.ndarray, boxes, people=()) -> np.ndarray:
    """(n, 3) x, y on the field and how sure, of the marks that can be a ball lying on the carpet."""
    if len(people):  # staff in yellow
        marks = marks[~_inside(marks, np.asarray(people), 0.1)]
    if not len(marks):
        return np.zeros((0, 3), np.float32)
    at = cam.floor(marks[:, :2], R)
    ok = np.isfinite(at).all(1)
    ok[ok] &= ((at[ok] > 0.04) & (at[ok] < np.array(FIELD) - 0.04)).all(1)
    marks, at = marks[ok], at[ok]
    if not len(at):
        return np.zeros((0, 3), np.float32)
    keep, wide = ~behind_hub(cam, at), ball_width(cam, at)
    for x0, y0, x1, y1 in boxes:  # in a robot's box and clear of its foot: carried, or seen through it
        keep &= ~((marks[:, 0] > x0) & (marks[:, 0] < x1) & (marks[:, 1] > y0 - 0.5 * wide) & (marks[:, 1] + 0.5 * wide < y1 - 0.1 * wide))
    return np.c_[at, marks[:, 2]][keep].astype(np.float32)


class FloorFuel:
    def __init__(self, cam, finder: Finder | None = None):
        self.cam, self.finder = cam, finder or Finder()
        self.t: list[float] = []
        self.marks: list[np.ndarray] = []
        self.boxes: list[np.ndarray] = []
        self.people: list[np.ndarray] = []
        self.places, self.full = Places(cam), []

    def add(self, t: float, frame: np.ndarray, view, boxes, people=()) -> None:
        x, y, w, h = (int(v) for v in view)
        k = frame.shape[1] / self.cam.size[0]
        m = self.finder(frame[y: y + h, x: x + w])
        m[:, :2] = (m[:, :2] + (x, y)) / k
        self.t.append(t)
        self.marks.append(m)
        self.boxes.append(np.asarray(boxes, np.float32).reshape(-1, 4) / k)
        self.people.append(np.asarray(people, np.float32).reshape(-1, 4) / k)
        self.full.append(np.packbits(self.places.full(frame, (x, y, w, h))))

    def table(self) -> dict:
        cat = lambda a, n: np.concatenate(a).astype(np.float32) if a else np.zeros((0, n), np.float32)  # noqa: E731
        return {"t": np.array(self.t), "marks": cat(self.marks, 3), "n": np.array([len(a) for a in self.marks], int),
                "boxes": cat(self.boxes, 4), "nb": np.array([len(a) for a in self.boxes], int),
                "people": cat(self.people, 4), "np": np.array([len(a) for a in self.people], int),
                "full": np.array(self.full, np.uint8)}


def _covered(cam, spots: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Which floor spots lie behind (or under) a robot's box in the picture."""
    if not len(spots) or not len(boxes):
        return np.zeros(len(spots), bool)
    px = cam.project(np.c_[spots, np.full(len(spots), R)])
    return ((px[:, None, 0] > boxes[:, 0] - 4) & (px[:, None, 0] < boxes[:, 2] + 4) & (px[:, None, 1] > boxes[:, 1] - 4) & (px[:, None, 1] < boxes[:, 3] + 4)).any(1)


def link(times: np.ndarray, spots: list[np.ndarray], covered) -> list[list[tuple[int, float, float]]]:
    """Balls followed from look to look: [(look, x, y), ...] each. `covered(k, xy)`: which places a robot hides then."""
    live, done = [], []  # each live ball: {"p": points, "xy", "v", "miss", "hid"}
    for k, now in enumerate(spots):
        dt = float(times[k] - times[k - 1]) if k else 1 / HZ
        free = np.ones(len(now), bool)
        if live and len(now):
            at = np.array([b["xy"] for b in live])
            left = np.ones(len(live), bool)
            for step in (0, 1):  # those that lie still first, then those that roll
                i, j = np.flatnonzero(left), np.flatnonzero(free)
                if not len(i) or not len(j):
                    break
                go = at[i] if step == 0 else np.array([np.add(live[q]["xy"], np.multiply(live[q]["v"], dt * (1 + live[q]["miss"]))) for q in i])
                reach = np.full(len(i), STILL) if step == 0 else np.array([
                    0.0 if live[q]["hid"] > LOST else min(FASTEST * dt * (1 + 0.5 * live[q]["miss"]), 0.25 + 0.9 * np.hypot(*live[q]["v"]) * dt + 0.15 * (len(live[q]["p"]) < 3)) for q in i])
                near = cKDTree(go).sparse_distance_matrix(cKDTree(now[j, :2]), float(reach.max()) + 1e-6, output_type="ndarray")
                near = near[near["v"] < reach[near["i"]]]
                used = np.zeros((2, max(len(i), len(j))), bool)
                for _, q, r in sorted(zip(near["v"].tolist(), near["i"].tolist(), near["j"].tolist())):  # the closest first
                    if used[0, q] or used[1, r]:
                        continue
                    used[0, q] = used[1, r] = True
                    ball, spot = live[i[q]], now[j[r], :2]
                    gap = dt * (1 + ball["miss"])
                    v = (spot - ball["xy"]) / gap
                    ball["v"] = 0.5 * np.asarray(ball["v"]) + 0.5 * v if step else np.zeros(2)
                    ball["xy"] = 0.7 * np.asarray(ball["xy"]) + 0.3 * spot if step == 0 else spot
                    ball["p"].append((k, float(spot[0]), float(spot[1])))
                    ball["miss"] = ball["hid"] = 0
                    left[i[q]] = free[j[r]] = False
        missed = [b for b in live if b["p"][-1][0] != k]
        if missed:
            hidden = covered(k, np.array([b["xy"] for b in missed]))
            for b, h in zip(missed, hidden):
                b["hid"] += int(h)
                b["miss"] += int(not h)
                b["v"] = np.multiply(b["v"], 0.7)
        gone = [b for b in live if b["miss"] > LOST or b["hid"] > HIDDEN]
        done += gone
        live = [b for b in live if not (b["miss"] > LOST or b["hid"] > HIDDEN)]
        live += [{"p": [(k, float(x), float(y))], "xy": np.array([x, y]), "v": np.zeros(2), "miss": 0, "hid": 0} for x, y in now[free, :2]]
    return [b["p"] for b in done + live]


def _tidy(p: list[tuple[int, float, float]], near: float = 0.06) -> list[tuple[int, float, float]]:
    """A ball's way with as few points as say the same: lying still it has one, rolling one a look."""
    out, i = [], 0
    while i < len(p):
        _, sx, sy = p[i]
        j = i + 1
        while j < len(p) and math.hypot(p[j][1] - sx / (j - i), p[j][2] - sy / (j - i)) < near:
            sx, sy, j = sx + p[j][1], sy + p[j][2], j + 1
        x, y = sx / (j - i), sy / (j - i)
        out.append((p[i][0], x, y))
        if j - i > 1:
            out.append((p[j - 1][0], x, y))
        i = j
    return out


def _bounce(p) -> bool:
    """Too quick, over too few looks, for a ball on the carpet: one in the air."""
    a = np.array(p)
    if len(a) < 3:
        return True
    v = np.hypot(*np.diff(a[:, 1:], axis=0).T) / np.maximum(np.diff(a[:, 0]), 1) * HZ
    return bool(np.median(v) > 2.2)


def open_floor(cam, table: dict, spots: list[np.ndarray], view=None) -> dict:
    """The parts of the carpet the camera sees: cells in its picture, clear of the HUBS and of whatever stands in front
    all match long (people, a scoreboard), told by balls: a cell none was ever marked in, among cells full of them."""
    nx, ny = int(np.ceil(FIELD[0] / CELL)), int(np.ceil(FIELD[1] / CELL))
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * CELL, (np.arange(ny) + 0.5) * CELL)
    mid = np.c_[gx.ravel(), gy.ravel()]
    px = cam.project(np.c_[mid, np.full(len(mid), R)])
    x0, y0, x1, y1 = view or (0, 0, *cam.size)
    ok = (cam.depth(np.c_[mid, np.full(len(mid), R)]) > 0) & (px[:, 0] > x0 + 4) & (px[:, 0] < x1 - 4) & (px[:, 1] > y0 + 4) & (px[:, 1] < y1 - 4) & ~behind_hub(cam, mid)
    seen = np.zeros((ny, nx))
    for s in spots:
        if len(s):
            np.add.at(seen, (np.clip((s[:, 1] / CELL).astype(int), 0, ny - 1), np.clip((s[:, 0] / CELL).astype(int), 0, nx - 1)), 1)
    from scipy.ndimage import uniform_filter

    here, about = uniform_filter(seen, 3, mode="nearest"), uniform_filter(seen, 9, mode="nearest")
    ok = ok.reshape(ny, nx) & (here > 0.12 * about) & (here * 9 >= 3)
    return {"cell": CELL, "nx": nx, "rows": ["".join("1" if v else "0" for v in row) for row in ok]}


def _block_ends(full: np.ndarray, hidden, foot, first: int, near: np.ndarray) -> np.ndarray | None:
    """The look each ball of the block is gone at (len(full): never), or None if the block is not there. full: looks x
    places; hidden(k), foot(k): places behind something, and under a robot. first: the look AUTO starts at."""
    n, m = full.shape
    before = np.array([np.where(hidden(k), np.nan, full[k]) for k in range(max(first, 1))])
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            was = np.nanmean(before, 0)
    if np.nanmean(was) < 0.5:
        return None
    blind = ~(was > 0.5)  # something stands in front from the start: it goes when those beside it go
    end, off = np.full(m, n), np.zeros(m, int)
    for k in range(max(first, 1), n):
        hid, on = hidden(k), foot(k)
        off = np.where(full[k], 0, np.where(hid, off, off + 1))
        end[(end == n) & ~blind & ((off >= 2) | on)] = k
        gone = end <= k
        if gone.all():
            break
        know = ~blind[near]
        share = (gone[near] & know).sum(1) / np.maximum(know.sum(1), 1)
        end[(end == n) & blind & ((share > 0.5) | on | (gone[~blind].mean() > 0.8))] = k
        if k - first > 40 * HZ and (end == n).mean() < 0.02:
            end[end == n] = k
    return end


def _fill(full: np.ndarray, xy: np.ndarray, hidden, taken) -> list[tuple[int, int, int]]:
    """FUEL in yellow carpet no ball was marked on: (place, first look, last look). taken(k): the balls there are."""
    n, m = full.shape
    tree, out = cKDTree(xy), []
    around = tree.query_ball_point(xy, 2.2 * PITCH)
    size = np.array([len(a) for a in around])
    flat, start = np.concatenate(around).astype(int), np.r_[0, np.cumsum(size)[:-1]]
    on, off, since, last = np.zeros(m, int), np.zeros(m, int), np.full(m, -1), np.zeros(m, int)
    for k in range(n):
        hid = hidden(k)
        want = full[k] & ~hid
        want &= np.add.reduceat(want[flat], start) >= 0.3 * size  # part of a heap
        ball = taken(k)
        close = np.zeros(m, bool)
        if len(ball):
            close = cKDTree(ball).query(xy, distance_upper_bound=ALONE)[0] < ALONE
        want &= ~close
        on = np.where(want, on + 1, 0)
        off = np.where(want | (hid & ~close), 0, off + 1)
        last[want] = k
        since[(since < 0) & (on >= 2)] = k - 1
        for i in np.flatnonzero((since >= 0) & ((off >= 3) | (k - last > HIDDEN))):
            out.append((i, since[i], last[i]))
            since[i] = -1
    return out + [(i, since[i], last[i]) for i in np.flatnonzero(since >= 0)]


def track(table: dict, cam, start: float, view=None) -> dict | None:
    """What the 3D replay needs: `balls`, each a flat list [look, x cm, y cm, ...] (look 0 is AUTO's start, `hz` a
    second; between two entries it rolls from one to the other), and `open`, the carpet the camera sees."""
    t = np.asarray(table["t"], float)
    if len(t) < 10:
        return None
    cut = lambda a, n: np.split(np.asarray(a), np.cumsum(n)[:-1])  # noqa: E731
    boxes = cut(table["boxes"], table["nb"])
    people = cut(table["people"], table["np"]) if "people" in table else [np.zeros((0, 4))] * len(t)
    spots = [on_carpet(cam, *a) for a in zip(cut(table["marks"], table["n"]), boxes, people)]
    grid = open_floor(cam, table, spots, view)
    look = np.round((t - start) * HZ).astype(int)
    still: list[tuple[int, int, float, float]] = []  # first look, last look, x, y
    full = places = ends = None
    if "full" in table:
        places = Places(cam)
        full = np.unpackbits(table["full"], axis=1)[:, : len(places.xy)].astype(bool)
        nb = len(block())
        early = slice(0, max(int(np.searchsorted(t, start)), 1))
        size = int(np.argmax([full[early, i * nb: (i + 1) * nb].mean() for i in range(len(BLOCK_SIZES))]))
        mine, nb = slice(size * nb, (size + 1) * nb), nb * len(BLOCK_SIZES)
        behind = lambda q: lambda k: _inside(q, boxes[k]) | _inside(q, people[k])  # noqa: E731
        mid = places.xy[mine]
        near = np.argsort(np.hypot(*(mid[:, None] - mid[None]).transpose(2, 0, 1)), 1)[:, 1:9]
        px = places.px[mine]
        ends = _block_ends(full[:, mine], behind(px), lambda k: _inside(px, boxes[k], 0.08, 0.55), int(np.searchsorted(t, start)), near)
    if ends is not None:
        still += [(0, int(e) - 1, *p) for e, p in zip(ends, mid) if e > 0]
        for k in range(min(int(ends.max()), len(t))):  # what was marked there is the block itself
            left = mid[ends > k]
            if len(left) and len(spots[k]):
                spots[k] = spots[k][np.hypot(*(spots[k][:, None, :2] - left[None]).transpose(2, 0, 1)).min(1) > ALONE]
    found = [p for p in link(t, spots, lambda k, xy: _covered(cam, xy, boxes[k])) if not _bounce(p)]
    tidy = [_tidy(p) for p in found]
    if full is not None:
        q = places.xy[nb:]
        col, row = np.minimum((q / CELL).astype(int), [grid["nx"] - 1, len(grid["rows"]) - 1]).T
        seen = np.array([list(r) for r in grid["rows"]])[row, col] == "1"
        at: list[list] = [[] for _ in t]
        for p in tidy:
            for a, b in zip(p, p[1:] + p[-1:]):
                for k in range(a[0], max(b[0], a[0] + 1)):
                    u = (k - a[0]) / max(b[0] - a[0], 1)
                    at[k].append((a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])))
        for a, b, x, y in still:
            for k in range(a, b + 1):
                at[k].append((x, y))
        ids = np.flatnonzero(seen & places.ok[nb:])
        still += [(a, b, *q[ids[i]]) for i, a, b in _fill(full[:, nb:][:, ids], q[ids], behind(places.px[nb:][ids]), lambda k: np.array(at[k]))]
    balls = []
    for p in tidy + [[(a, x, y), (b, x, y)] for a, b, x, y in still]:
        row = []
        for k, x, y in p:
            if not row or look[k] > row[-3]:
                row += [int(look[k]), round(x * 100), round(y * 100)]
        balls.append(row)
    balls.sort(key=lambda b: b[0])
    return {"hz": HZ, "balls": balls, "open": grid, "block": ends is not None} if balls else None
