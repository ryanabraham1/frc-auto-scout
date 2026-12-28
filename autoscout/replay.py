"""What the 3D replay needs beyond the results and paths the export already carries.

The replay (web/static/replay3d) draws a match from the export envelope alone. Three things it wants are
in a saved result but were never exported: the score as the broadcast showed it, moment by moment, which
way round the camera sees the field, and whether the clock is that of our own clip of the stream instead
of TBA's video. All are optional: the replay does without for results exported before this existed. docs/REPLAY_FORMAT.md describes the whole format.
"""
from __future__ import annotations

PRE_S, POST_S = 1.0, 4.0  # score readings kept either side of the match: later ones are another match or a recap


def _score_steps(result: dict) -> list[list]:
    """[[seconds from AUTO start, red, blue], ...]: the broadcast score each time it changed."""
    line, clock = result.get("timeline") or {}, result.get("clock") or {}
    ts, reds, blues = line.get("t") or [], line.get("red") or [], line.get("blue") or []
    if not (len(ts) == len(reds) == len(blues)) or not {"auto_end_vt", "auto_len", "teleop_end_vt"} <= clock.keys():
        return []
    start = clock["auto_end_vt"] - clock["auto_len"]
    rows = [(t - start, r, b) for t, r, b in zip(ts, reds, blues)
            if start - PRE_S <= t <= clock["teleop_end_vt"] + POST_S and r is not None and b is not None]
    steps: list[list] = []
    for i, (t, r, b) in enumerate(rows):
        # a score shown for one reading only, with the same one before and after it, is a misread digit
        if 0 < i < len(rows) - 1 and rows[i - 1][1:] == rows[i + 1][1:] != (r, b):
            continue
        if not steps or steps[-1][1:] != [r, b]:
            steps.append([round(t, 1), int(r), int(b)])
    return steps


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


def replay_extras(result: dict) -> dict:
    out: dict = {}
    if steps := _score_steps(result):
        out["score"] = steps
    if (side := _red_on_right(result)) is not None:
        out["red_on_right"] = side
    if faced := _headings(result):
        out["headings"] = faced
    if result.get("own_clip"):
        out["own_clip"] = True
    return out
