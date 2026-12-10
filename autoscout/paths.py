"""Each robot's path over a match, cleaned up from the saved tracks (no video work).

Only stretches where a camera really saw the robot become part of a path. The tracker also fills the
time a robot was hidden with a guess, which attribution needs but a path must not show as fact, so
those rows are left out and the gaps stay visible.

Path times are seconds since AUTO started, positions are field centimeters (x = 0 at the BLUE wall).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from .field import FieldModel

HZ = 5
MAX_GAP_S = 1.0  # a shorter gap between sightings is drawn straight through
MAX_SPEED = 6.5  # m/s, faster than FRC robots drive
JITTER_M = 0.4  # how far one sighting's position may be off
MIN_SIGHTINGS, MIN_RUN_S = 4, 0.4  # anything less is a stray detection
SHORT_RUN_S = 1.5  # a run this short must be reachable from the one before or after it
PRE_S, POST_S = 2.0, 1.0  # kept either side of the match
OUTSIDE_M = 0.8  # a position further than this outside the field is a bad one
SMOOTH_S = 0.2
OWN_HALF_S = 1.0  # robots start on their own half and can't have left it this soon


def _reachable(a, b) -> bool:
    return np.hypot(b[1] - a[1], b[2] - a[2]) <= MAX_SPEED * (b[0] - a[0]) + JITTER_M


def _joins(a, b) -> bool:
    return b[0] - a[0] <= MAX_GAP_S and _reachable(a, b)


def _runs(obs: list) -> list[np.ndarray]:
    """Sightings (t, x, y) in time order -> stretches of continuous, physically possible motion."""
    runs: list[list] = []
    for o in obs:
        if runs and _joins(runs[-1][-1], o):
            runs[-1].append(o)
        else:
            runs.append([o])
    runs = [r for r in runs if len(r) >= MIN_SIGHTINGS and r[-1][0] - r[0][0] >= MIN_RUN_S]
    merged: list[list] = []  # dropping a stray can leave the two sides of one run
    for r in runs:
        if merged and _joins(merged[-1][-1], r[0]):
            merged[-1].extend(r)
        else:
            merged.append(r)
    keep = []
    for i, r in enumerate(merged):
        before = [merged[i - 1]] if i else []
        after = merged[i + 1: i + 2]
        possible = any(_reachable(p[-1], r[0]) for p in before) or any(_reachable(r[-1], n[0]) for n in after)
        if r[-1][0] - r[0][0] >= SHORT_RUN_S or possible or not (before or after):
            keep.append(np.array(r, float))
    return keep


def _resample(run: np.ndarray, fm: FieldModel) -> list | None:
    """One run as [first sample number, [x, y, x, y, ...]] on the HZ grid."""
    k0, k1 = int(np.ceil(run[0, 0] * HZ)), int(np.floor(run[-1, 0] * HZ))
    if k1 <= k0:
        return None
    ts = np.arange(k0, k1 + 1) / HZ
    w = np.exp(-0.5 * ((ts[:, None] - run[None, :, 0]) / SMOOTH_S) ** 2)
    # a sample in the middle of a gap can sit too far from every sighting to average any
    far = w.sum(1) < 0.5
    out = np.empty((len(ts), 2))
    for c, limit in ((0, fm.length), (1, fm.width)):
        v = (w @ run[:, c + 1]) / np.maximum(w.sum(1), 1e-9)
        v[far] = np.interp(ts[far], run[:, 0], run[:, c + 1])
        out[:, c] = np.clip(v, 0, limit)
    return [k0, [int(v) for v in np.rint(out * 100).ravel()]]


def _seen(runs: list, t0: float, t1: float) -> float:
    """Share of [t0, t1) covered by runs."""
    n = max(1, int(round((t1 - t0) * HZ)))
    a = round(t0 * HZ)
    covered = sum(max(0, min(k + len(xy) // 2, a + n) - max(k, a)) for k, xy in runs)
    return round(covered / n, 3)


def match_paths(result: dict) -> dict | None:
    """Every robot's path in a processed match, or None if the match has nothing to draw."""
    tracks, clock = result.get("raw_tracks"), result.get("clock")
    if not tracks or not clock or not result.get("identity"):
        return None
    fm = FieldModel.load(result["year"])
    start = clock["auto_end_vt"] - clock["auto_len"]
    teleop, end = clock["teleop_end_vt"] - clock["teleop_len"] - start, clock["teleop_end_vt"] - start
    timeline = result.get("identity_timeline") or {}
    obs: dict[tuple, list] = {}
    for slot, rows in tracks.items():
        sightings = [(r[0], r[1], r[2]) for r in rows if r[3]]
        sightings += [(t, x, y) for t, s, x, y in result.get("fused_rows") or [] if s == slot]
        for vt, x, y in sightings:
            # a slot can hold a different team for part of the match
            team = next((m for a, b, m in timeline.get(slot, []) if a <= vt < b), result["identity"].get(slot))
            t = vt - start
            inside = -OUTSIDE_M <= x <= fm.length + OUTSIDE_M and -OUTSIDE_M <= y <= fm.width + OUTSIDE_M
            misread = t < OWN_HALF_S and (x > fm.length / 2) == slot.startswith("blue")
            if team is not None and inside and not misread and -PRE_S <= t <= end + POST_S:
                obs.setdefault((team, slot.rstrip("012")), []).append((t, x, y))
    robots = {}
    for (team, alliance), seen in obs.items():
        runs = [s for r in _runs(sorted(seen)) if (s := _resample(r, fm))]
        if runs:
            robots[f"frc{team}"] = {"alliance": alliance, "seen": _seen(runs, 0, end),
                                    "seen_auto": _seen(runs, 0, clock["auto_len"]), "runs": runs}
    if not robots:
        return None
    return {"version": 1, "hz": HZ, "field": [fm.length, fm.width], "auto_s": clock["auto_len"],
            "teleop_s": round(max(teleop, clock["auto_len"]), 2), "end_s": round(end, 2), "robots": robots}


def path_rows(match_key: str, paths: dict) -> Iterator[dict]:
    """The same paths as flat log rows, one per robot per sample."""
    for robot, p in paths["robots"].items():
        for run, (k0, xy) in enumerate(p["runs"]):
            for i in range(len(xy) // 2):
                t = (k0 + i) / paths["hz"]
                phase = "pre" if t < 0 else "auto" if t <= paths["auto_s"] else "teleop" if t <= paths["end_s"] else "post"
                yield {"match": match_key, "team": robot[3:], "alliance": p["alliance"], "run": run, "t": round(t, 2),
                       "phase": phase, "x_m": xy[2 * i] / 100, "y_m": xy[2 * i + 1] / 100}
