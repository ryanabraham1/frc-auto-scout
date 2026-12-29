"""FUEL in the air while a match video is processed: marks near anything yellow that moves, and the flights they make (2026).

The network that marks the middles of balls (floor_fuel.Finder) would need most of a minute for every picture of a match.
Launched balls are where yellow moved since the picture before, a few hundredths of the picture: only those tiles are looked
at, a batch of pictures at a time."""
from __future__ import annotations

import numpy as np

from .floor_fuel import FIELD, Finder  # noqa: F401  (FIELD: kept beside the flights that use it)

HZ = 30.0  # pictures a second that are looked at
SURE = 0.3
CORE, EDGE = 64, 24  # px: a tile, and what is seen around it (the network looks this far)
MOVED, YELLOW, BRIGHT = 14, 34, 80  # of 255: change since the picture before, yellow over blue, and how bright
REACH = 12  # px around moving yellow in which a ball's middle can lie
MOST = 160  # tiles in one go


class AirFuel:
    """Marks of balls near moving yellow: `look` takes the pictures in order, a few at a time."""

    def __init__(self, finder: Finder):
        self.finder, self.last = finder, None
        self.t: list[float] = []
        self.marks: list[np.ndarray] = []
        self.tiles = self.pictures = 0

    def look(self, items) -> list:
        """items: (time, picture) one after another."""
        import torch
        import torch.nn.functional as F

        f = self.finder
        with torch.inference_mode():
            x = torch.from_numpy(np.stack([p for _, p in items])).to(f.device).permute(0, 3, 1, 2)
            before = torch.cat([x[:1] if self.last is None else self.last, x[:-1]])
            self.last = x[-1:].clone()
            b, g, r = x[:, 0].short(), x[:, 1].short(), x[:, 2].short()
            on = (torch.minimum(r, g) - b > YELLOW) & (g > BRIGHT)
            on &= (x.short() - before.short()).abs().amax(1) > MOVED
            h, w = x.shape[-2:]
            rows, cols = -(-h // CORE), -(-w // CORE)
            # two pixels together at the least: a single one is noise of the video
            near = F.pad(on[:, None].float() if f.device == "cpu" else on[:, None].half(), (0, cols * CORE - w, 0, rows * CORE - h))
            near = (F.avg_pool2d(near, 4, 4) > 0.15).to(near.dtype)
            k = REACH // 4
            near = F.max_pool2d(F.max_pool2d(near, 2 * k + 1, 1, k), CORE // 4)[:, 0] > 0
            n, i, j = torch.nonzero(near, as_tuple=True)
            full = F.pad(x, (EDGE, cols * CORE - w + EDGE, EDGE, rows * CORE - h + EDGE))
            got = []
            size = torch.arange(CORE + 2 * EDGE, device=x.device)
            for a in range(0, len(n), MOST):
                nn, ii, jj = n[a: a + MOST], i[a: a + MOST], j[a: a + MOST]
                tile = full[nn[:, None, None], :, (ii[:, None] * CORE + size)[:, :, None], (jj[:, None] * CORE + size)[:, None, :]]
                q, xs, ys, s = f.peaks(tile.permute(0, 3, 1, 2), SURE)
                keep = (xs >= EDGE) & (xs < EDGE + CORE) & (ys >= EDGE) & (ys < EDGE + CORE)
                q, xs, ys, s = q[keep], xs[keep], ys[keep], s[keep]
                got.append(torch.stack([nn[q].float(), xs - EDGE + jj[q] * CORE, ys - EDGE + ii[q] * CORE, s], 1))
            got = torch.cat(got).cpu().numpy() if got else np.zeros((0, 4), np.float32)
        self.tiles += len(n)
        self.pictures += len(items)
        got = got[(got[:, 1] < w) & (got[:, 2] < h)]
        for k, (t, _) in enumerate(items):
            self.t.append(float(t))
            self.marks.append(got[got[:, 0] == k, 1:])
        return [None] * len(items)

    def cut(self) -> None:
        """The picture is about to jump (a camera cut): nothing moved, everything changed."""
        self.last = None

    def table(self, corner=(0, 0)) -> dict:
        """What is saved with the match: times of the pictures, and marks in the pixels of the whole picture."""
        marks = np.concatenate(self.marks).astype(np.float32) if self.marks else np.zeros((0, 3), np.float32)
        marks[:, :2] += np.asarray(corner, np.float32)
        return {"t": np.array(self.t), "n": np.array([len(m) for m in self.marks], np.int32), "marks": marks}
