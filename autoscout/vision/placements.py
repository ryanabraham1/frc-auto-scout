"""Starter attribution for fixed targets that fill once and stay occupied.

The season adapter supplies the legal targets and the occupied subset. The observer supplies
per-camera probabilities in video seconds. No score jump is required for a placement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import branch_visit, spot_state


@dataclass(frozen=True)
class Target:
    alliance: str
    location: str
    level: str
    phase: str
    center_m: tuple[float, float, float]
    approach_m: tuple[float, float]
    start_s: float
    end_s: float


def _transition(times, views, target):
    """Reject a camera that is constantly full, empty, or covered during the change."""
    usable = []
    for view in views:
        p, cover = np.asarray(view["p"], float), np.asarray(view["cover"], float)
        if p.shape != times.shape or cover.shape != times.shape:
            raise ValueError("One probability and coverage value per video sample required")
        if not (np.isfinite(p).all() and np.isfinite(cover).all()):
            raise ValueError("Non-finite placement observation")
        visible = cover <= .35
        before = times[visible & (p < .3) & (times <= target.end_s)]
        after = times[visible & (p > .7) & (times >= target.start_s)]
        if len(before) >= 2 and len(after) >= 2 and before[1] < after[-2]:
            usable.append((p, cover))
    if not usable:
        return None, 0., target.start_s
    t, sharp = spot_state.resolved_fill(times, usable, target.start_s, target.end_s, .6)
    earliest = target.start_s
    if t is not None:
        # Bound the look-back using cameras that witnessed this same transition.
        # Require two clear empty frames so one noisy patch cannot rule out a visit.
        for p, cover in usable:
            empty = times[(times < t) & (cover <= .35) & (p < .3)]
            full = times[(times >= t) & (times <= t + 1.) & (cover <= .35) & (p > .7)]
            if len(empty) >= 2 and len(full) >= 2:
                earliest = max(earliest, float(empty[-2]))
    return t, sharp, earliest


def resolve(ctx, targets, observations):
    """Return one audit row per occupied target, including missing observations and ties."""
    times = np.asarray(observations.get("times", []), float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing video times")
    views = {}
    for v in observations.get("spots", []):
        key = (v["alliance"], v["location"], v["level"])
        cameras = views.setdefault(key, {})
        if v["view"] in cameras:
            raise ValueError(f"Duplicate camera for {key}")
        cameras[v["view"]] = v

    tracks, seen, rows = {}, set(), []
    for target in targets:
        a = target.alliance
        key = (a, target.location, target.level)
        if key in seen:
            raise ValueError(f"Duplicate single-fill target {key}")
        seen.add(key)
        if target.end_s <= target.start_s:
            raise ValueError(f"Empty placement window for {key}")
        observed, sharp, earliest = _transition(times, views.get(key, {}).values(), target)
        row = dict(alliance=a, location=target.location, level=target.level, phase=target.phase,
                   center_m=list(target.center_m), observed_t=observed, sharpness=sharp,
                   t=None, team=None, status="unresolved timing", candidates=[])
        rows.append(row)
        if observed is None or sharp < .6:
            continue
        row.update(t=observed, status="no robot")
        if a not in tracks:
            tracks[a] = branch_visit.trajectories(ctx, a, ctx.match.teams(a))
        # Check direct sightings before consulting bounded gaps. Among similarly timed
        # visits keep competing teams visible for review instead of guessing a winner.
        for measured in (True, False):
            candidates = []
            for team, samples in tracks[a].items():
                p = samples[samples[:, 3] == 1] if measured else samples
                found = branch_visit.visit({team: p}, target.approach_m, observed,
                                           earliest, target.end_s, ())
                if found is None:
                    continue
                _, t, support, inferred = found
                if support >= .5:
                    candidates.append(dict(team=team, t=t, support=support, inferred=bool(inferred)))
            if candidates:
                break
        if not candidates:
            continue
        row["candidates"] = candidates
        recent = [v for v in candidates if v["t"] >= observed - 2.]
        eligible = recent or candidates
        if len(eligible) != 1:
            row["status"] = "multiple robots"
            continue
        v = eligible[0]
        row.update(team=v["team"], t=min(observed, v["t"]),
                   status="interpolated" if v["inferred"] else "observed visit")
    return rows
