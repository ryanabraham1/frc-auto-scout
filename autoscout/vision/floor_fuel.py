"""FUEL lying and rolling on the carpet, as the wide shot sees it (2026).

A small network (models/fuel-middles.pt) marks the middle of every ball in the picture, five times a second. The solved
camera says where on the carpet a ball at that pixel would lie; marks that cannot be a ball on the carpet are dropped:
what a robot carries, what is seen through a HUB, what flies. The rest is linked from look to look into balls that stay,
roll and are taken away.

    looks = FloorFuel(cam)                       while the video is read
    looks.add(t, frame, view, boxes)             boxes: the robots' boxes (full-frame px) at that moment
    save(path, looks.table())
    track(table, cam, start, end)                -> {"hz", "balls", "open"} for the result and the 3D replay
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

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
            x = F.pad((x.half() if self.half else x.float()) / 255, (0, -w % 16, 0, -h % 16))
            q = self.net(x.to(memory_format=torch.channels_last)).float().sigmoid()
            peak = (q == F.max_pool2d(q, 3, 1, 1)) & (q > sure)
            _, _, ys, xs = torch.nonzero(peak, as_tuple=True)
            # to a part of a pixel, from the marks beside the highest one
            p = F.pad(q, (1, 1, 1, 1), mode="replicate")[0, 0]
            around = lambda dy, dx: p[ys + 1 + dy, xs + 1 + dx].clamp_min(1e-4).log()  # noqa: E731
            mid = around(0, 0)
            part = lambda a, b: ((a - b) / (2 * (a + b - 2 * mid)).clamp(max=-1e-3)).clamp(-0.5, 0.5)  # noqa: E731
            dx, dy = part(around(0, -1), around(0, 1)), part(around(-1, 0), around(1, 0))
            out = torch.stack([(xs + 0.5 + dx) * 2, (ys + 0.5 + dy) * 2, q[0, 0, ys, xs]], 1).cpu().numpy()
        return out[(out[:, 0] < w) & (out[:, 1] < h)]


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


def on_carpet(cam, marks: np.ndarray, boxes) -> np.ndarray:
    """(n, 3) x, y on the field and how sure, of the marks that can be a ball lying on the carpet."""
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

    def add(self, t: float, frame: np.ndarray, view, boxes) -> None:
        x, y, w, h = (int(v) for v in view)
        k = frame.shape[1] / self.cam.size[0]
        m = self.finder(frame[y: y + h, x: x + w])
        m[:, :2] = (m[:, :2] + (x, y)) / k
        self.t.append(t)
        self.marks.append(m)
        self.boxes.append(np.asarray(boxes, np.float32).reshape(-1, 4) / k)

    def table(self) -> dict:
        cat = lambda a, n: np.concatenate(a).astype(np.float32) if a else np.zeros((0, n), np.float32)  # noqa: E731
        return {"t": np.array(self.t), "marks": cat(self.marks, 3), "n": np.array([len(a) for a in self.marks], int),
                "boxes": cat(self.boxes, 4), "nb": np.array([len(a) for a in self.boxes], int)}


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
                d = np.hypot(*(go[:, None] - now[None, j, :2]).transpose(2, 0, 1))
                reach = np.full(len(i), STILL) if step == 0 else np.array([
                    0.0 if live[q]["hid"] > LOST else min(FASTEST * dt * (1 + 0.5 * live[q]["miss"]), 0.25 + 0.9 * np.hypot(*live[q]["v"]) * dt + 0.15 * (len(live[q]["p"]) < 3)) for q in i])
                a, b = linear_sum_assignment(np.where(d < reach[:, None], d, 1e3))
                for q, r in zip(a, b):
                    if d[q, r] >= reach[q]:
                        continue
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
    k, xy = np.array([q[0] for q in p]), np.array([q[1:] for q in p])
    out, i = [], 0
    while i < len(k):
        j, mid = i + 1, xy[i]
        while j < len(k) and np.hypot(*(xy[j] - mid)) < near:
            j += 1
            mid = np.median(xy[i:j], 0)
        out.append((int(k[i]), *map(float, mid)))
        if j - i > 1:
            out.append((int(k[j - 1]), *map(float, mid)))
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


def track(table: dict, cam, start: float, view=None) -> dict | None:
    """What the 3D replay needs: `balls`, each a flat list [look, x cm, y cm, ...] (look 0 is AUTO's start, `hz` a
    second; between two entries it rolls from one to the other), and `open`, the carpet the camera sees."""
    t = np.asarray(table["t"], float)
    if len(t) < 10:
        return None
    cut = lambda a, n: np.split(np.asarray(a), np.cumsum(n)[:-1])  # noqa: E731
    boxes = cut(table["boxes"], table["nb"])
    spots = [on_carpet(cam, m, b) for m, b in zip(cut(table["marks"], table["n"]), boxes)]
    found = [p for p in link(t, spots, lambda k, xy: _covered(cam, xy, boxes[k])) if not _bounce(p)]
    look = np.round((t - start) * HZ).astype(int)
    balls = []
    for p in found:
        row: list[int] = []
        for k, x, y in _tidy(p):
            if not row or look[k] > row[-3]:
                row += [int(look[k]), round(x * 100), round(y * 100)]
        balls.append(row)
    balls.sort(key=lambda b: b[0])
    return {"hz": HZ, "balls": balls, "open": open_floor(cam, table, spots, view)} if balls else None
