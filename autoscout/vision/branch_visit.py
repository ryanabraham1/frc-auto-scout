"""Resolve a delayed branch observation against sustained visits in field coordinates."""
from __future__ import annotations

import numpy as np


def trajectories(ctx, alliance, teams):
    """Keep interpolations only between sightings of the same robot on the same track."""
    rows = {team: [] for team in teams}
    for slot, track in ctx.tracks.items():
        if slot[:-1] != alliance or not track:
            continue
        by_team = {team: [] for team in teams}
        for t, x, y, seen, *_ in track:
            team = ctx.team_at(slot, t)
            if team in by_team:
                by_team[team].append((t, x, y, seen))
        for team, points in by_team.items():
            p = np.asarray(points, float)
            if not len(p) or not p[:, 3].any():
                continue
            seen = p[p[:, 3] > 0, 0]
            j = np.searchsorted(seen, p[:, 0])
            left = seen[np.maximum(j - 1, 0)]
            right = seen[np.minimum(j, len(seen) - 1)]
            gap = right - left
            bounded = (left < p[:, 0]) & (p[:, 0] < right) & (gap <= 6)
            p[:, 3] = np.where(p[:, 3], 1., np.where(bounded, .9 * np.exp(-gap / 14), 0.))
            rows[team].extend(p[p[:, 3] > 0])
    return {team: np.array(v).reshape(-1, 4) for team, v in rows.items()}


def visit(tracks, pose, observed, start, end, posts):
    """Estimate placement from a short run of samples, allowing a delayed first clear frame.

    Compare adjacent samples to reject single-frame jumps. A scoreboard post can support an
    earlier visit, but a batched or missing post cannot veto a visible placement.
    """
    best = 0.
    result = None
    for team, p in tracks.items():
        t = p[:, 0]
        q = p[(t >= max(start, observed - 10)) & (t <= min(end, observed + 1.0))]
        if not len(q):
            continue
        t = q[:, 0]
        dist = np.linalg.norm(q[:, 1:3] - pose, axis=1)
        fit = q[:, 3] * np.exp(-.5 * (dist / .52) ** 2)
        # Symmetric 0.4 s window. Keep rapid placements even when adjacent samples are weaker.
        order = t.argsort()
        t, fit, q = t[order], fit[order], q[order]
        lo, hi = t.searchsorted(t - .21), t.searchsorted(t + .21)
        sums = np.r_[0., fit.cumsum()]
        support = .45 * fit + .55 * (sums[hi] - sums[lo]) / np.maximum(hi - lo, 3)
        near = np.r_[0, (fit > .25).cumsum()]
        support[near[hi] - near[lo] < 2] = 0.
        score = support * np.exp(-np.maximum(observed - t - .6, 0) / 5)
        # A distant, weak crossing is poor evidence for moving a fill several seconds.
        score[(t > observed + .5) & (q[:, 3] == 1)] = 0
        score[(observed - t > 2) & (support < .6)] = 0
        if len(posts):
            delta = np.min(np.abs(t[:, None] + 1 - np.asarray(posts)), axis=1)
            score *= .75 + .25 * np.exp(-delta / 1.5)
        i = int(score.argmax())
        if score[i] > best:
            best = score[i]
            result = (team, float(t[i]), float(support[i]), q[i, 3] < 1)
    return result


def isolated_robot(tracks, pose, t):
    """A unique nearby robot when both partners are repeatedly seen well away.

    Use measured field positions only. A gap in a partner's track is not evidence of absence.
    """
    distances = {}
    for team, p in tracks.items():
        window = p[(p[:, 0] >= t - 1.2) & (p[:, 0] <= t + .35) & (p[:, 3] == 1)]
        if len(window) < 3:
            return None
        distances[team] = float(np.partition(np.linalg.norm(window[:, 1:3] - pose, axis=1), 2)[2])
    if len(distances) < 2:
        return None
    winner, second = sorted(distances, key=distances.get)[:2]
    if distances[winner] < 1.0 and distances[second] > 1.7:
        return winner
    return None
