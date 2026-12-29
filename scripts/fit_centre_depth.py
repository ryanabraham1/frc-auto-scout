"""How far behind the floor point of a wide-shot box the robot's middle is (paths.CENTRE_M), from the side cameras.

Nobody's marks are used. A side camera looks along the field, so it sees well where a robot stands on the wide
camera's line of sight, the one direction in which the wide shot is weak. For every side-camera box whose bumper
number was read, this is where the ray through the box's middle crosses the line from the wide camera through the
same robot's box: that many metres behind the foot. Naming the robot by its number, not by the nearest one, keeps
the answer from leaning towards the value already in use.

usage: python scripts/fit_centre_depth.py RESULT.json ... [--aims DIR]
RESULT.json are processed matches of events with solved side cameras; DIR (default <data>/cam3d_shift) holds the
<match>_aims.json the processing saved. Each match counts once in the mean.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout import config  # noqa: E402
from autoscout.field import Calibration  # noqa: E402
from autoscout.vision import camera3d as c3, multicam  # noqa: E402

READ_CONF = 0.8  # surer reads only: another robot's number would give any distance at all
CROSS = 0.6  # least sine between the two lines of sight: nearly parallel ones cross anywhere
NEAR, FAR = 1.0, 9.0  # m from the side camera
CUT = 6  # px: a box this near the picture's edge may be cut off


def crossing(foot, wide, side, ray) -> float | None:
    """How far behind `foot`, seen from `wide`, the line of sight from `side` along `ray` passes (all in plan)."""
    foot, wide, side = (np.asarray(p, float)[:2] for p in (foot, wide, side))
    u, v = foot - wide, np.asarray(ray, float)[:2]
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    if abs(u @ n) < CROSS or not NEAR < (foot - side) @ v < FAR:
        return None
    return float(-((foot - side) @ n) / (u @ n))


def depths(result: dict, aims: dict) -> list[float]:
    event = result["event_key"]
    cal, cam = Calibration.load(event), c3.load_event_camera(event)
    x0, _, w, _ = cal.view
    views = {v.name: v for v in multicam.load_views(event, cal.aux_views, cal.frame_size, aims)}
    slot = {team: s for s, team in result["identity"].items()}
    out = []
    for t, name, ax, ay, bx, by, _, team, conf in result["aux_boxes"]:
        view = views.get(name)
        if view is None or team is None or conf < READ_CONF or team not in slot:
            continue
        view.at(t)
        rx, _, rw, _ = view.rect
        row = min(result["raw_tracks"][slot[team]], key=lambda r: abs(r[0] - t))
        if view.cam is None or ax < rx + CUT or bx > rx + rw - CUT or abs(row[0] - t) > 0.06 or not row[3] or not row[4]:
            continue
        box = row[4]
        if box[0] < x0 + CUT or box[2] > x0 + w - CUT:
            continue
        foot = cal.to_field([((box[0] + box[2]) / 2, box[3])])[0]
        side, ray = view.cam.rays([((ax + bx) / 2, (ay + by) / 2)])
        if (d := crossing(foot, cam.centre, side, ray[0])) is not None:
            out.append(d)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--aims", type=Path, default=config.DATA_DIR / "cam3d_shift")
    a = ap.parse_args()
    each = []
    for f in a.results:
        r = json.loads(f.read_text(encoding="utf-8"))
        d = depths(r, json.loads((a.aims / f"{r['match_key']}_aims.json").read_text())["aims"])
        if not d:
            print(f"{r['match_key']}: no look with a read number")
            continue
        each.append(float(np.median(d)))
        print(f"{r['match_key']}: {each[-1]:.2f} m from {len(d)} looks (quarter to three quarters {np.percentile(d, 25):.2f} "
              f"to {np.percentile(d, 75):.2f})")
    if each:
        print(f"mean of {len(each)} matches: {np.mean(each):.2f} m")
