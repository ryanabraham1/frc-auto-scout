"""What the 3D replay needs beyond the results and paths the export already carries.

The replay (web/static/replay3d) draws a match from the export envelope alone. Three things it wants are
in a saved result but were never exported: the score as the broadcast showed it, moment by moment, which
way round the camera sees the field, and whether the clock is that of our own clip of the stream instead
of TBA's video. All are optional: the replay does without for results exported before this existed. docs/REPLAY_FORMAT.md describes the whole format.
"""
from __future__ import annotations

import numpy as np

from .boardsteps import coarse_ticks, saved_timeline

PRE_S, POST_S = 1.0, 4.0  # score readings kept either side of the match: later ones are another match or a recap


def _board(result: dict) -> dict:
    """What the broadcast's scoreboard showed, in seconds from AUTO start, each time it changed:
    `score` [[t, red, blue], ...] and `clock` [[t, seconds shown], ...] (boardsteps.py)."""
    line, clock = result.get("timeline") or {}, result.get("clock") or {}
    ts, reds, blues = line.get("t") or [], line.get("red") or [], line.get("blue") or []
    if not ts or not (len(ts) == len(reds) == len(blues)) or not {"auto_end_vt", "auto_len", "teleop_end_vt"} <= clock.keys():
        return {}
    start, stop = clock["auto_end_vt"] - clock["auto_len"], clock["teleop_end_vt"] + POST_S
    out: dict = {}
    if steps := result.get("scoreboard_steps"):
        rows = [(t, r, b) for t, r, b in steps.get("score") or [] if start - PRE_S <= t <= stop]
        out["clock"] = steps.get("clock") or []
    else:
        rows = [(t, r, b) for t, r, b in zip(ts, reds, blues) if start - PRE_S <= t <= stop and r is not None and b is not None]
        # a score shown for one reading only, with the same one before and after it, is a misread digit
        rows = [q for i, q in enumerate(rows) if not (0 < i < len(rows) - 1 and rows[i - 1][1:] == rows[i + 1][1:] != q[1:])]
        # read twice a second: it changed somewhere between two readings
        rows = [((rows[i - 1][0] + q[0]) / 2 if i and q[0] - rows[i - 1][0] <= 1 else q[0], *q[1:]) for i, q in enumerate(rows)]
        timeline = saved_timeline(result)
        out["clock"] = coarse_ticks(timeline) if timeline is not None else []
    score: list[list] = []
    for t, r, b in rows:
        if not score or score[-1][1:] != [r, b]:
            score.append([round(t - start, 2), int(r), int(b)])
    return {k: v for k, v in (("score", score), ("clock", [[round(t - start, 2), v] for t, v in out["clock"]])) if v}


def _red_on_right(result: dict) -> bool | None:
    """Whether the broadcast camera has the red alliance wall on its right, from the calibrated field points."""
    points = (result.get("calibration") or {}).get("points") or {}
    for name in ("hub", "reef"):
        red, blue = points.get(f"red_{name}_center"), points.get(f"blue_{name}_center")
        if red and blue:
            return bool(red[0] > blue[0])
    return None


def _headings(result: dict) -> dict | None:
    """Which way each robot faced (vision/headings.py), by robot: {"hz", "robots": {"frc4414": {"k0", "deg", "sure"}}},
    sample i at (k0 + i) / hz s from AUTO start, the clock of the paths."""
    saved, clock = result.get("headings") or {}, result.get("clock") or {}
    if not saved.get("robots") or not {"auto_end_vt", "auto_len"} <= clock.keys():
        return None
    hz, t0 = saved["hz"], saved["t0"]
    k0 = round((t0 - (clock["auto_end_vt"] - clock["auto_len"])) * hz)
    timeline, robots = result.get("identity_timeline") or {}, {}
    for slot, h in saved["robots"].items():
        for i, (deg, sure) in enumerate(zip(h["deg"], h["sure"])):
            if deg is None:
                continue
            vt = t0 + i / hz  # a slot can hold a different team for part of the match
            team = next((m for a, b, m in timeline.get(slot, []) if a <= vt < b), result.get("identity", {}).get(slot))
            if team is not None:
                r = robots.setdefault(f"frc{team}", {"k0": k0, "deg": [None] * len(h["deg"]), "sure": ["-"] * len(h["deg"])})
                r["deg"][i], r["sure"][i] = deg, sure
    return {"hz": hz, "robots": {k: {**r, "sure": "".join(r["sure"])} for k, r in robots.items()}} if robots else None


def wide_camera(result: dict):
    """(camera3d.Camera, the wide shot's rectangle in its picture, `tan`) as they stood for this match, or None where
    the event's camera is not solved. The replay films from the same place with a lens that does not bend, so `tan` is
    what matters to it: how far left, up, right and down (tangents from the line of sight; down is positive) the wide
    shot reaches once its lens is straightened."""
    try:
        from .field import Calibration
        from .vision import camera3d

        event = result.get("event_key", "")
        cam, cal = camera3d.load_event_camera(event), Calibration.load(event)
    except Exception:  # no camera, or one that cannot be read: the replay has its own view
        return None
    if cam is None or cal is None:
        return None
    dx, dy, tags = (*(result.get("cam3d_shift") or ()), 0, 0, 0)[:3]
    if tags:  # this match's picture sits a little beside the one the camera was solved on
        cam = cam.shifted(dx, dy)
    sx, sy = cam.size[0] / cal.frame_size[0], cam.size[1] / cal.frame_size[1]
    x, y, w, h = (v * k for v, k in zip(cal.view, (sx, sy, sx, sy)))
    # the largest upright rectangle of the straightened picture with no empty corner
    u, o = np.linspace(0, 1, 21), np.zeros(21)
    edge = lambda ax, ay: cam.straight(np.c_[x + ax * w, y + ay * h])  # noqa: E731
    tan = [edge(o, u)[:, 0].max(), edge(u, o)[:, 1].max(), edge(o + 1, u)[:, 0].min(), edge(u, o + 1)[:, 1].min()]
    if not (np.isfinite(tan).all() and tan[2] - tan[0] > 0.05 and tan[3] - tan[1] > 0.02):
        return None
    return cam, (x, y, w, h), tan


def _camera(result: dict) -> dict | None:
    if (found := wide_camera(result)) is None:
        return None
    cam, view, tan = found
    lens = {"f": cam.f, "cx": cam.cx, "cy": cam.cy, "aspect": cam.aspect}
    lens |= {"fish": list(cam.fish)} if cam.fish else {"div": cam.div} if cam.div else {"k1": cam.k1}
    fine = lambda v: [round(float(a), 5) for a in np.ravel(v)]  # noqa: E731
    return {"at": fine(cam.centre), "right": fine(cam.R[0]), "down": fine(cam.R[1]), "forward": fine(cam.R[2]),
            "tan": fine(tan), "lens": {k: fine(v) if isinstance(v, list) else round(float(v), 5) for k, v in lens.items()},
            "view": [round(v) for v in view], "frame": list(cam.size)}


def robot_heights(result: dict) -> dict:
    """How high (m) each robot stands, {"frc868": 0.5}: the top edge of its boxes in the wide shot, over a point a quarter
    of a metre behind its middle. Within 2 cm on average and 5 cm for one robot on simulated matches, whose heights are
    known: enough to tell a robot that fits under the TRENCH from a tall one, no more."""
    if result.get("year") != 2026 or (found := wide_camera(result)) is None:
        return {}
    cam, (x, y, w, _), _ = found
    k = cam.size[0] / ((result.get("calibration") or {}).get("frame_size") or cam.size)[0]
    out, z = {}, np.linspace(0, 1.6, 161)
    for slot, team in (result.get("identity") or {}).items():
        rows = [r for r in (result.get("raw_tracks") or {}).get(slot, []) if len(r) > 4 and r[3] and r[4]]
        tops = []
        for r in rows[:: max(1, len(rows) // 150)]:
            x0, y0, x1, y1 = (v * k for v in r[4])
            if y0 < y + 4 or x0 < x + 4 or x1 > x + w - 4:
                continue  # cut off by the picture's edge
            foot = cam.floor([((x0 + x1) / 2, y1)])[0]
            away = foot - cam.centre[:2]
            # the box's foot is the near bumper's: the robot's middle is half a robot further on
            back = foot + (0.42 + 0.25) * away / np.hypot(*away)
            if np.isfinite(back).all():
                tops.append(float(np.interp(-y0, -cam.project(np.c_[np.repeat([back], len(z), 0), z])[:, 1], z)))
        if len(tops) >= 30:
            out[f"frc{team}"] = round(float(np.median(tops)), 2)
    return out


def replay_extras(result: dict) -> dict:
    out: dict = {}
    if camera := _camera(result):
        out["camera"] = camera
    out |= _board(result)
    if (side := _red_on_right(result)) is not None:
        out["red_on_right"] = side
    if faced := _headings(result):
        out["headings"] = faced
    if tall := robot_heights(result):
        out["heights"] = tall
    if fuel := result.get("floor_fuel"):
        out["fuel"] = fuel
    if result.get("own_clip"):
        out["own_clip"] = True
    return out
