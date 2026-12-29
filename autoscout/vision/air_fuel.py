"""FUEL in the air while a match video is processed: marks near anything yellow that moves, for the flights they make (2026).

The network that marks the middles of balls (floor_fuel.Finder) looks at a few pictures at once, at the part of them in
which yellow moved; only marks near moving yellow are kept. Two faults of streams are dealt with here, as both bend the
paths of fast balls: pictures that are repeated (what they show is older than their time says), and pictures woven from
two moments, line by line (interlaced), of which one moment is used."""
from __future__ import annotations

import numpy as np

from .floor_fuel import Finder

HZ = 30.0  # pictures a second that are looked at
SURE = 0.3
CORE = 64  # px: marks are kept in squares of this size in which yellow moved
MORE, YELLOW, BRIGHT = 25, 34, 80  # of 255: yellow gained since the picture before, yellow over blue, and how bright
LEAST = 0.45  # of a cell of 4x4 pixels: less is the flicker of the video on balls lying still
REACH = 12  # px around moving yellow in which a ball's middle can lie
AROUND = 24  # px, how far the network looks
AT_ONCE = 4  # pictures
THIN, CHANGED, SAME = 12, 25, 0.2  # every so many px are compared to tell a repeated picture; of 255; share of the usual change (0.15 and less for repeats, 0.3 and more for new pictures in four broadcasts)

TWICE = 1 / 3  # of the pictures repeated: the camera made half as many as the stream has


class AirFuel:
    """Marks of balls near moving yellow. `see` is shown every picture of the video, `look` the ones to work on, in
    order, a few at a time."""

    def __init__(self, finder: Finder):
        self.finder, self.last = finder, None
        self.t: list[float] = []
        self.behind: list[float] = []
        self.marks: list[np.ndarray] = []
        self.pictures = 0
        self.thin, self.fresh, self.usual = None, 0.0, 0.0
        self.seen = self.old = 0  # pictures of the video, and how many of them were repeats
        self.woven = [0.0, 0.0]  # how much lines differ from the next one, and from the one after that, where it moves

    def see(self, t: float, picture: np.ndarray) -> float:
        """-> how old (s) what the picture shows is: 0, or more when the video only repeats an earlier picture."""
        thin = picture[::THIN, ::THIN, 1].astype(np.int16)
        change = np.inf if self.thin is None else int((np.abs(thin - self.thin) > CHANGED).sum())
        self.thin = thin
        self.seen += 1
        if change <= max(1.0, SAME * self.usual) and self.usual > 20:
            self.old += 1
            return t - self.fresh
        if np.isfinite(change):
            self.usual += 0.05 * (change - self.usual)
        self.fresh = t
        return 0.0

    def look(self, items) -> list:
        """items: (time, how old it is, picture) one after another."""
        import torch
        import torch.nn.functional as F

        f = self.finder
        with torch.inference_mode():
            x = torch.from_numpy(np.stack([p for *_, p in items])).to(f.device).permute(0, 3, 1, 2)
            h, w = x.shape[-2:]
            before = torch.cat([x[:1] if self.last is None else self.last, x[:-1]])
            self.last = x[-1:].clone()
            g = x[:, 1].short()
            moved = (g - before[:, 1].short()).abs()[:, :-2] > MORE
            for k in (0, 1):
                self.woven[k] += float(((g[:, :-2] - g[:, k + 1: h - 1 + k]).abs() * moved).sum())
            if self.woven[0] > self.woven[1]:
                x, before = one_moment(x), one_moment(before)
            # yellow that was not there a picture ago: balls lying still are none, whatever the video does to their edges
            yellow = lambda q: torch.minimum(q[:, 1], q[:, 2]).short() - q[:, 0].short()  # noqa: E731
            now = yellow(x)
            on = (now > YELLOW) & (x[:, 1] > BRIGHT) & (now - yellow(before) > MORE)
            rows, cols = -(-h // CORE), -(-w // CORE)
            near = F.pad(on[:, None].float() if f.device == "cpu" else on[:, None].half(), (0, cols * CORE - w, 0, rows * CORE - h))
            near = (F.avg_pool2d(near, 4, 4) > LEAST).to(near.dtype)
            k = REACH // 4
            near = F.max_pool2d(F.max_pool2d(near, 2 * k + 1, 1, k), CORE // 4)[:, 0] > 0
            got = []
            for a in range(0, len(x), AT_ONCE):
                some = near[a: a + AT_ONCE]
                y, z = (torch.nonzero(some.any(0).any(q))[:, 0] for q in (1, 0))
                if not len(y):
                    continue
                top, left = max(int(y[0]) * CORE - AROUND, 0) // 16 * 16, max(int(z[0]) * CORE - AROUND, 0) // 16 * 16
                part = x[a: a + AT_ONCE, :, top: (int(y[-1]) + 1) * CORE + AROUND, left: (int(z[-1]) + 1) * CORE + AROUND]
                q, xs, ys, s = f.peaks(F.pad(part, (0, -part.shape[3] % 16, 0, -part.shape[2] % 16)), SURE)
                xs, ys = xs + left, ys + top
                keep = (xs < w) & (ys < h)
                q, xs, ys, s = q[keep], xs[keep], ys[keep], s[keep]
                keep = some[q, (ys / CORE).long(), (xs / CORE).long()]
                got.append(torch.stack([(q + a).float(), xs, ys, s], 1)[keep])
            got = torch.cat(got).cpu().numpy() if got else np.zeros((0, 4), np.float32)
        self.pictures += len(items)
        for k, (t, behind, _) in enumerate(items):
            self.t.append(float(t))
            self.behind.append(float(behind))
            self.marks.append(got[got[:, 0] == k, 1:])
        return [None] * len(items)

    def ages(self) -> np.ndarray:
        """How old each picture was (s). A camera of 30 pictures a second in a stream of 60 shows each twice: which of the
        two was looked at says nothing, the camera's own steps are even, and only pictures it repeats beyond that count."""
        behind = np.array(self.behind)
        return np.where(behind < 0.9 / HZ, 0.0, behind) if self.old > TWICE * self.seen else behind

    def table(self, corner=(0, 0)) -> dict:
        """What is saved with the match: times of the pictures, how old each was, and marks in the pixels of the whole picture."""
        marks = np.concatenate(self.marks).astype(np.float32) if self.marks else np.zeros((0, 3), np.float32)
        marks[:, :2] += np.asarray(corner, np.float32)
        return {"t": np.array(self.t), "behind": self.ages().astype(np.float32), "n": np.array([len(m) for m in self.marks], np.int32), "marks": marks}


def one_moment(x):
    """Every other line of the pictures (n, 3, h, w), and what lies between them."""
    x = x.clone()
    h = x.shape[2] - (x.shape[2] + 1) % 2  # the last line with one of the same moment after it
    x[:, :, 1:h - 1:2] = ((x[:, :, 0:h - 2:2].short() + x[:, :, 2:h:2].short()) // 2).to(x.dtype)
    return x
