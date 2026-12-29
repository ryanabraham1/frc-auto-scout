"""Each robot's path over a match, cleaned up from the saved tracks (no video work).

Only stretches where a camera really saw the robot become part of a path ("runs"). The tracker also
fills the time a robot was hidden with a guess, which attribution needs but a path must not show as
fact, so those rows are left out and the gaps stay visible.

A robot lost for a moment and found again a couple of metres on did drive between the two places.
Gaps of up to LINK_GAP_S get a "link", kept apart from the runs so it can be drawn as an estimate: a curve that
leaves the one sighting the way the robot was driving and arrives at the other the way it drove on. A robot
behind a HUB or a referee for a few seconds is most often where that curve puts it: on 2026cur_qm8, marked by
hand, filling gaps up to 8 s instead of 2 s put 3.0% more of the marks on the right robot within a metre and
0.1% more on a wrong one. A link stays a guess. "seen" counts runs only; "covered" counts runs and links.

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
HANDOVER_M = 2.2  # two cameras can put one robot this far apart: more, between two stretches, is another robot
PRE_S, POST_S = 2.0, 1.0  # kept either side of the match
OUTSIDE_M = 0.8  # a position further than this outside the field is a bad one
SMOOTH_S = 0.2
FINE = 4  # the joined-up sightings are sampled this many times per path sample before smoothing
OWN_HALF_S = 1.0  # robots start on their own half and can't have left it this soon
LINK_GAP_S = 8.0  # a gap this short between two runs is linked: the robot drove from one to the other
LINK_SPEED = 4.5  # m/s a robot keeps up across a gap; faster and the two runs are not one drive
CARRY_S = 1.0  # a robot out of sight keeps its way for about this long; what it does after that is not known
WAY_S = 0.4  # its speed at the edge of a gap is taken over this long
SURE_S = 3.0  # a stretch this long with the robot's number read on it is that robot, even where its neighbours cannot reach it
# A robot is placed where its box meets the floor, its near bumper: its middle is this much further on. Measured without
# marked positions: 0.31 m by side cameras looking across the wide shot (scripts/fit_centre_depth.py, three events, 0.28
# to 0.36), 0.38 to 0.50 by the bumpers' colour in the picture, 0.43 on rendered robots. Hand marks ask for 0.2, but they
# sit in front of the bumpers (docs/2026_ACCURACY_WORK.md, "Half a metre"): do not tune this to them.
CENTRE_M = 0.35


def _camera_xy(result: dict) -> np.ndarray | None:
    """Where the event's wide camera stands on the floor plan, when the event has a solved camera."""
    try:
        from .vision import camera3d

        cam = camera3d.load_event_camera(result.get("event_key", ""))
    except Exception:  # paths are still worth drawing without it
        return None
    return None if cam is None else np.asarray(cam.centre[:2], float)


def _middle(x: float, y: float, cam: np.ndarray | None, on: float = CENTRE_M) -> tuple[float, float]:
    """The robot's middle, from the floor point under the edge of it the camera sees: `on` metres straight on from
    the camera."""
    if cam is None:
        return x, y
    d = np.array([x, y]) - cam
    n = float(np.hypot(*d))
    return (x, y) if n < 1e-6 else (x + d[0] / n * on, y + d[1] / n * on)


def _reachable(a, b) -> bool:
    return np.hypot(b[1] - a[1], b[2] - a[2]) <= MAX_SPEED * (b[0] - a[0]) + JITTER_M


def _hands_over(a, b) -> bool:
    return np.hypot(b[1] - a[1], b[2] - a[2]) <= MAX_SPEED * (b[0] - a[0]) + HANDOVER_M


def _drivable(a, b) -> bool:
    return np.hypot(b[1] - a[1], b[2] - a[2]) <= LINK_SPEED * (b[0] - a[0]) + JITTER_M


def _cut_back(p: list, before: list | None, after: list | None) -> list:
    """What is left of a stretch once the robot has had time to drive to it from the stretch kept before,
    and on from it to the one kept after."""
    while p and before is not None and not _drivable(before[-1], p[0]):
        p = p[1:]
    while p and after is not None and not _drivable(p[-1], after[0]):
        p = p[:-1]
    return p


def _stretches(obs: list) -> list[list]:
    """Sightings (t, x, y) in time order -> stretches of continuous motion. A sighting continues the nearest
    stretch it can reach. So one stray box does not break the stretch it interrupts, and two boxes that
    carry one robot's name at once (two cameras that disagree, or a box of another robot) make two stretches
    side by side, not one path that zigzags between them."""
    runs: list[list] = []
    live: list[list] = []
    for o in obs:
        live = [r for r in live if o[0] - r[-1][0] <= MAX_GAP_S]
        fits = [r for r in live if o[0] > r[-1][0] and _reachable(r[-1], o)]
        if fits:
            min(fits, key=lambda r: np.hypot(o[1] - r[-1][1], o[2] - r[-1][2])).append(o)
        else:
            runs.append([o])
            live.append(runs[-1])
    return runs


def _real(run: list) -> bool:
    return len(run) >= MIN_SIGHTINGS and run[-1][0] - run[0][0] >= MIN_RUN_S


def _runs(obs: list, read: list | None = None) -> list[np.ndarray]:
    """Sightings (t, x, y) in time order -> the stretches that make one path a robot could have driven.

    The longest stretches are the surest, so they are kept first. Each shorter one is kept only where no
    kept stretch already shows the robot, and only if the robot could have got to it from the kept stretch
    before and on to the one after: a robot is in one place at a time and does not cross the field in a
    frame. What fails is another robot's box, or a wrong position, and is left out (a gap, not a jump).

    Unless the robot's bumper number was read during it (`read`: the (from, to) times of those stretches).
    Then it is this robot, and the jump is the track's: the start and end of the stretch the robot could
    not have driven to in time are left out, and the rest is kept."""
    kept: list[list] = []
    for run in sorted((r for r in _stretches(obs) if _real(r)), key=lambda r: r[0][0] - r[-1][0]):
        pieces = [run]
        for k in kept:  # only the time no kept stretch covers
            pieces = [q for p in pieces for q in ([o for o in p if o[0] < k[0][0]], [o for o in p if o[0] > k[-1][0]]) if q]
        for p in pieces:
            if not _real(p):
                continue
            before = max((k for k in kept if k[-1][0] < p[0][0]), key=lambda k: k[-1][0], default=None)
            after = min((k for k in kept if k[0][0] > p[-1][0]), key=lambda k: k[0][0], default=None)
            if (before is None or _hands_over(before[-1], p[0])) and (after is None or _hands_over(p[-1], after[0])):
                kept.append(p)
            elif ((q := _cut_back(p, before, after)) and q[-1][0] - q[0][0] >= SURE_S
                  and any(a <= q[-1][0] and b >= q[0][0] for a, b in read or [])):
                kept.append(q)
    kept.sort(key=lambda r: r[0][0])
    merged: list[list] = []  # neighbours a short gap apart are one run (they can be reached, or were not kept)
    for r in kept:
        if merged and r[0][0] - merged[-1][-1][0] <= MAX_GAP_S:
            merged[-1] = merged[-1] + r
        else:
            merged.append(r)
    return [np.array(r, float) for r in merged]


def _resample(run: np.ndarray, fm: FieldModel) -> list | None:
    """One run as [first sample number, [x, y, x, y, ...]] on the HZ grid."""
    k0, k1 = int(np.ceil(run[0, 0] * HZ)), int(np.floor(run[-1, 0] * HZ))
    if k1 <= k0:
        return None
    ts = np.arange(k0, k1 + 1) / HZ
    # The robot drove straight across any moment it was not seen: the sightings are joined up first and
    # the line is smoothed after. (Averaging the sightings themselves turns each gap into a step: the
    # samples before its middle sit at one end and those after at the other.)
    fine = np.arange(k0 * FINE, k1 * FINE + 1) / (HZ * FINE)
    # Each sample is a straight line fitted to the moments around it, read off at the sample: a plain average
    # would hold back the first and last ones of a moving robot, which have moments on one side only.
    off = fine[None, :] - ts[:, None]
    w = np.exp(-0.5 * (off / SMOOTH_S) ** 2)
    w /= w.sum(1, keepdims=True)
    mean = (w * off).sum(1, keepdims=True)
    spread = (w * (off - mean) ** 2).sum(1, keepdims=True)
    w = w * (1 - mean * (off - mean) / np.maximum(spread, 1e-9))
    out = np.empty((len(ts), 2))
    for c, limit in ((0, fm.length), (1, fm.width)):
        out[:, c] = np.clip(w @ np.interp(fine, run[:, 0], run[:, c + 1]), 0, limit)
    return [k0, [int(v) for v in np.rint(out * 100).ravel()]]


def _links(runs: list, size=(float("inf"), float("inf"))) -> list:
    """Curves across the gaps between consecutive runs, in the runs' own form (the samples strictly inside each
    gap), inside a field of `size` metres. A gap the robot could not have driven across gets none."""
    out = []
    for (ka, a), (kb, b) in zip(runs, runs[1:]):
        A, B = np.array(a, float).reshape(-1, 2), np.array(b, float).reshape(-1, 2)
        end = ka + len(A) - 1  # last sample of the earlier run
        n, gap = kb - end - 1, (kb - end) / HZ
        p, q = A[-1], B[0]
        if n < 1 or gap > LINK_GAP_S or np.hypot(*(q - p)) / 100 > LINK_SPEED * gap + JITTER_M:
            continue
        k = round(WAY_S * HZ)
        ways = [(X[-1] - X[0]) / max(len(X) - 1, 1) * HZ for X in (A[-k - 1:], B[:k + 1])]
        va, vb = (v * min(1.0, LINK_SPEED * 100 / max(np.hypot(*v), 1e-9)) * min(gap, CARRY_S) for v in ways)
        s = np.arange(1, n + 1)[:, None] / (n + 1)
        xy = (2 * s**3 - 3 * s**2 + 1) * p + (s**3 - 2 * s**2 + s) * va + (3 * s**2 - 2 * s**3) * q + (s**3 - s**2) * vb
        out.append([end + 1, [int(v) for v in np.rint(np.clip(xy, 0, np.array(size) * 100)).ravel()]])
    return out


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
    cam = _camera_xy(result)
    # an event with a measured foot depth (vision/tracker.py) has had that much added already
    on = max(0.0, CENTRE_M - float((result.get("tracker") or {}).get("foot_depth") or 0.0))
    obs: dict[tuple, list] = {}
    read: dict[tuple, list] = {}

    def team_at(slot, vt):  # a slot can hold a different team for part of the match
        return next((m for a, b, m in timeline.get(slot, []) if a <= vt < b), result["identity"].get(slot))

    for slot, spans in (result.get("read_spans") or {}).items():
        for a, b in spans:
            read.setdefault((team_at(slot, (a + b) / 2), slot.rstrip("012")), []).append((a - start, b - start))
    for slot, rows in tracks.items():
        sightings = [(r[0], r[1], r[2]) for r in rows if r[3]]
        sightings += [(t, x, y) for t, s, x, y in result.get("fused_rows") or [] if s == slot]
        for vt, x, y in sightings:
            team = team_at(slot, vt)
            t = vt - start
            x, y = _middle(x, y, cam, on)
            inside = -OUTSIDE_M <= x <= fm.length + OUTSIDE_M and -OUTSIDE_M <= y <= fm.width + OUTSIDE_M
            misread = t < OWN_HALF_S and (x > fm.length / 2) == slot.startswith("blue")
            if team is not None and inside and not misread and -PRE_S <= t <= end + POST_S:
                obs.setdefault((team, slot.rstrip("012")), []).append((t, x, y))
    robots = {}
    for (team, alliance), seen in obs.items():
        runs = [s for r in _runs(sorted(seen), read.get((team, alliance))) if (s := _resample(r, fm))]
        if runs:
            links = _links(runs, (fm.length, fm.width))
            robots[f"frc{team}"] = {"alliance": alliance, "seen": _seen(runs, 0, end),
                                    "seen_auto": _seen(runs, 0, clock["auto_len"]), "runs": runs,
                                    "covered": _seen(runs + links, 0, end), "links": links}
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
