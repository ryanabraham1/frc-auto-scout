"""Is a scoring spot holding a game piece, frame by frame, and when did it fill?

A pick-and-place game's official breakdown usually says exactly which spots an alliance filled (2025: every
REEF branch, A-L x L2-L4, at the end of AUTO and at the end of the match). Before the match every spot is
empty. With the field solved as 3D cameras, each spot projects to a known patch of every view, so those
three moments label every spot's patch in every match for free: no hand labels, and as many examples as
there are matches. A small CNN learns "full / empty" from them, is run on every frame, and each spot that
the breakdown says was filled gets the one empty-to-full step that best explains its patches over the match.

This times a piece by the spot it sits on, not by a detector box: two pieces whose boxes merge (a front
branch and the one behind it), a piece the detector never boxes, and a piece placed behind a robot that
moves away later are all timed the same way. The time is independent of where robots were, so crediting
the robot at the spot at that time does not lean on the robots themselves to decide the spot.

Game-specific code supplies the spots (3D points of a piece sitting there) and the labels; see
scripts/spot_states.py for 2025.
"""
from __future__ import annotations

import numpy as np

PATCH = 40  # px: every patch is resized to PATCH x PATCH
PAD = 1.8  # patch side as a multiple of the piece's projected size (some context around it)
MIN_PX = 18.0  # smallest patch side in the frame
CLIP = 0.03  # probabilities are kept in [CLIP, 1 - CLIP]: one confident wrong frame must not decide a step
OCC_WEIGHT = 0.15  # weight of a frame where a robot covers the patch
CORR = 0.25  # frames are not independent (4 Hz, slow changes): log-likelihoods are scaled by this


def spot_box(cam, pts3d, radius_m: float, pad: float = PAD, min_px: float = MIN_PX) -> tuple[float, float, float, float]:
    """Square box (x0, y0, x1, y1) around a piece at 3D points pts3d (its ends) of radius radius_m."""
    P = cam.project(np.asarray(pts3d, float))
    mid = np.asarray(pts3d, float).mean(0)
    r = cam.f * radius_m / max(float(np.linalg.norm(mid - cam.centre)), 1e-6)
    (x0, y0), (x1, y1) = P.min(0) - r, P.max(0) + r
    side = max(max(x1 - x0, y1 - y0) * pad, min_px)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def crop(frame: np.ndarray, box, size: int = PATCH) -> np.ndarray:
    """The box's pixels resized to size x size (parts outside the frame are black)."""
    import cv2

    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = frame.shape[:2]
    out = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1), 3), np.uint8)
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if ax1 > ax0 and ay1 > ay0:
        out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = frame[ay0:ay1, ax0:ax1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def covered(box, boxes) -> float:
    """Largest fraction of box covered by any one of boxes."""
    x0, y0, x1, y1 = box
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    best = 0.0
    for b in boxes:
        iw = min(x1, b[2]) - max(x0, b[0])
        ih = min(y1, b[3]) - max(y0, b[1])
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / area)
    return best


def net(n_extra: int):
    """A small CNN: PATCH x PATCH colour patch + n_extra one-hot facts (view, level, ...) -> full logit."""
    import torch.nn as nn
    import torch

    class SpotNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())  # noqa: E731
            self.f = nn.Sequential(c(3, 24), c(24, 24), nn.MaxPool2d(2), c(24, 48), c(48, 48), nn.MaxPool2d(2),
                                   c(48, 64), nn.MaxPool2d(2), c(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.h = nn.Sequential(nn.Linear(96 + n_extra, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
            self.n_extra = n_extra

        def forward(self, x, e):
            return self.h(torch.cat([self.f(x), e], 1)).squeeze(1)

    return SpotNet()


def _tensor(X):
    import torch

    return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float().div_(255.0)


def train(X: np.ndarray, E: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, epochs: int = 12,
          device: str = "cpu", seed: int = 0, log=print):
    """Fit a SpotNet. X: (N, PATCH, PATCH, 3) uint8 BGR; E: (N, k) float; y: (N,) 0/1; w: (N,) weights."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = net(E.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    w = np.ones(len(y), np.float32) if w is None else w.astype(np.float32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(y) + 255) // 256))
    for ep in range(epochs):
        m.train()
        order = rng.permutation(len(y))
        tot = 0.0
        for i in range(0, len(y), 256):
            j = order[i:i + 256]
            xb = _tensor(X[j]).to(device)
            if rng.random() < 0.5:
                xb = xb.flip(3)  # left-right: a branch on the other side of a face looks the same
            xb = xb * (0.75 + 0.5 * torch.rand(len(j), 1, 1, 1, device=device))  # brightness
            lo = m(xb, torch.from_numpy(E[j]).float().to(device))
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lo, torch.from_numpy(y[j]).float().to(device),
                                                                         reduction="none") * torch.from_numpy(w[j]).to(device)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(j)
        log(f"  epoch {ep + 1}/{epochs} loss {tot / len(y):.4f}")
    return m.eval()


def predict(model, X: np.ndarray, E: np.ndarray, device: str = "cpu", batch: int = 512) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(model(_tensor(X[i:i + batch]).to(device), torch.from_numpy(E[i:i + batch]).float().to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fill_time(ts: np.ndarray, p: np.ndarray, w: np.ndarray, lo: float, hi: float) -> tuple[float | None, float]:
    """The one empty-to-full step in [lo, hi] that best explains a spot's full-probabilities p at times ts
    (weights w: lower where a robot covered the patch). Returns (time, sharpness 0..1: the share of the
    step's posterior within 1.5 s of it). None when no frame falls in the window."""
    ts, p, w = np.asarray(ts, float), np.clip(np.asarray(p, float), CLIP, 1 - CLIP), np.asarray(w, float)
    if not len(ts):
        return None, 0.0
    l1, l0 = w * np.log(p), w * np.log(1 - p)
    # LL(k) = sum_{i<k} l0 + sum_{i>=k} l1, for a step just before sample k
    ll = np.concatenate([[0.0], np.cumsum(l0)]) + np.concatenate([np.cumsum(l1[::-1])[::-1], [0.0]])
    tk = np.concatenate([ts, [ts[-1] + 1e-3]])
    ok = (tk >= lo) & (tk <= hi)
    if not ok.any():
        return None, 0.0
    ll = np.where(ok, CORR * ll, -np.inf)
    k = int(np.argmax(ll))
    post = np.exp(ll - ll[k])
    post /= post.sum()
    return float(tk[k]), float(post[np.abs(tk - tk[k]) <= 1.5].sum())


def series_fill(times, series: list[tuple], lo: float, hi: float, max_cover: float = 0.35):
    """fill_time over several views of one spot: series = [(p, cover), ...] on the same times. A frame where
    a robot covers a view's patch counts OCC_WEIGHT in that view."""
    ts = np.asarray(times, float)
    p = np.zeros(len(ts))
    w = np.zeros(len(ts))
    l1 = np.zeros(len(ts))
    l0 = np.zeros(len(ts))
    for pv, cv in series:
        pv = np.clip(np.asarray(pv, float), CLIP, 1 - CLIP)
        wv = np.where(np.asarray(cv, float) > max_cover, OCC_WEIGHT, 1.0)
        l1 += wv * np.log(pv)
        l0 += wv * np.log(1 - pv)
        w += wv
    # fold the views' evidence into one probability per frame with weight 1, scaled by how much there was
    ok = w > 0
    p[ok] = 1 / (1 + np.exp(-(l1[ok] - l0[ok]) / w[ok]))
    return fill_time(ts[ok], p[ok], w[ok], lo, hi)


def resolved_fill(times, series, lo, hi, threshold):
    """Use individual transitions when pooling contradictory views obscures the step.

    A camera seeing only a neighbouring branch can report full for the entire phase.
    A sharp optimum at the window boundary alone is not a witnessed transition.
    """
    t, sharp = series_fill(times, series, lo, hi)
    if len(series) < 2 or t is None:
        return t, sharp
    ts = np.asarray(times)
    candidates = []
    for probabilities, cover in series:
        moment, confidence = series_fill(ts, [(probabilities, cover)], lo, hi)
        if moment is None or confidence < .85:
            continue
        p = np.asarray(probabilities)
        before = p[(ts >= moment - 3) & (ts < moment)]
        after = p[(ts >= moment) & (ts < moment + 4)]
        if len(before) < 3 or len(after) < 3:
            continue
        contrast = float(after.mean() - before.mean())
        if contrast >= .70 and p[ts >= moment].mean() >= .75:
            candidates.append((confidence, contrast, moment))
    if candidates:
        confidence, _, moment = max(candidates)
        if sharp < threshold or (abs(moment - t) > 4 and confidence > sharp + .05):
            return moment, confidence
    return t, sharp


FULL_ODDS = 1.0  # log-odds (pooled over views and frames) above which a spot is read as filled


def read_fill(times, series, lo: float, hi: float, max_cover: float = 0.35) -> tuple[float | None, float]:
    """Did this spot fill in [lo, hi], and when, from its patches alone: (time or None, log-odds that it did).

    Nothing says beforehand which spots were filled. A piece once placed stays, so a spot is either empty
    throughout or full from its one step on: the best step's evidence for "full from here to the end" is
    weighed against "empty all along". The step is then dated by `fill_candidates`, which lets one view be wrong."""
    ts = np.asarray(times, float)
    ok = (ts >= lo) & (ts <= hi)
    if not series or not ok.any():
        return None, 0.0
    odds = np.zeros(len(ts))
    for p, cover in series:
        p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
        odds += np.where(np.asarray(cover, float) > max_cover, OCC_WEIGHT, 1.0) * np.log(p / (1 - p))
    since = CORR * np.cumsum(odds[ok][::-1])[::-1]
    k = int(np.argmax(since))
    if since[k] <= FULL_ODDS:
        return None, float(since[k])
    seen = fill_candidates(times, series, lo, hi, max_cover=max_cover)
    return seen[0][0] if seen else float(ts[ok][k]), float(since[k])


VIEW_WRONG = 0.15  # chance that one view's step is not this spot filling (it sees the spot behind, a light, a reveal)
STEP_RISE = 0.35  # a view saw a spot fill only if its full-probability rose at least this much there
PEAK_APART = 1.0  # s between two candidate fill times


def fill_candidates(times, series, lo: float, hi: float, marks=(), max_cover: float = 0.35) -> list[tuple[float, float]]:
    """Every moment in [lo, hi] a spot may have filled, best first: (time, log-odds against no
    sighting at all).

    Pooling the views' frames lets a view that is wrong for a long time (it sees the piece behind this
    spot) outvote one that saw the step. Here each view gives its own chance for every moment and may be
    wrong as a whole (VIEW_WRONG), and a view that never saw the spot go from empty to full says nothing:
    a step at the edge of the window is no sighting. marks: other sightings, (time, sigma, trust)."""
    ts = np.asarray(times, float)
    inside = np.flatnonzero((ts >= lo) & (ts <= hi))
    if not len(inside):
        return []
    grid = ts[inside]
    flat = 1.0 / len(grid)
    total = np.zeros(len(grid))
    peaks: list[float] = []
    for p, cover in series:
        p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
        w = np.where(np.asarray(cover, float) > max_cover, OCC_WEIGHT, 1.0)
        l1, l0 = w * np.log(p), w * np.log(1 - p)
        ll = CORR * (np.concatenate([[0.0], np.cumsum(l0)])[:-1] + np.cumsum(l1[::-1])[::-1])[inside]
        cw, cp = np.concatenate([[0.0], np.cumsum(w)]), np.concatenate([[0.0], np.cumsum(w * p)])

        def mean(a, b):
            i, j = ts.searchsorted(a), ts.searchsorted(b)
            return (cp[j] - cp[i]) / np.maximum(cw[j] - cw[i], 1e-6)

        rise = mean(grid, grid + 4.0) - mean(grid - 3.0, grid)
        post = np.exp(ll - ll.max())
        post /= post.sum()
        post = np.where(rise >= STEP_RISE, post, 0.0)
        if post.max() > 0:
            total += np.log((1 - VIEW_WRONG) * post / flat + VIEW_WRONG)
            peaks.append(float(grid[post.argmax()]))
    for t, sigma, trust in marks:
        post = np.exp(-0.5 * ((grid - t) / sigma) ** 2)
        if post.max() < 0.1:
            continue
        total += np.log(trust * post / post.sum() / flat + 1 - trust)
        peaks.append(float(grid[post.argmax()]))
    if not peaks:
        return []
    out: list[tuple[float, float]] = []
    for i in np.argsort(-total, kind="stable"):
        if len(out) >= 8:
            break
        if all(abs(grid[i] - t) > PEAK_APART for t, _ in out) and any(abs(grid[i] - q) <= 0.5 for q in peaks):
            out.append((float(grid[i]), float(total[i])))
    return out
