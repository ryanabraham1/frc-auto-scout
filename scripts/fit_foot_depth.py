"""Measure how far an event's wide-shot positions sit short of the robots' centres, toward the camera, and
save it (configs/events/<event>_foot.json, read by vision/tracker.py's foot_depth).

A box's bottom edge is the robot's near bumper, so its floor point is short of the robot's centre along the
camera's line of sight. How far depends on the event's floor calibration as much as on the robots: a map
made from AprilTags alone leaves the whole half-robot, a hand-placed one may already absorb part of it. So
measure it where the official record pins a robot down: when the FMS node map says a coral filled a branch
and one robot was clearly at that branch's spot as it landed, that robot's centre was at the spot
(reef3d.node_pose). The median of (spot - position) along the line of sight over all such placements is the
depth. For a pick-and-place game, any scoring location with a known robot stance works the same way.

usage: python scripts/fit_foot_depth.py EVENT [--results DIR] [--write]
Run after the event's matches are processed; reanalyze picks the value up (no video work).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout import config  # noqa: E402
from autoscout.vision import camera3d as c3, reef3d  # noqa: E402

MIN_AT_SPOT = 0.9  # the credited robot's at-spot weight: only placements where one robot was clearly there
WINDOW = 0.5  # s around the coral landing over which the robot's observed positions are averaged
MIN_N = 20  # fewer placements than this: not enough to trust, nothing saved


def placements(event: str, results: Path) -> tuple[list[float], dict]:
    cam = c3.load_event_camera(event)
    if cam is None:
        sys.exit(f"{event}: no 3D camera (scripts/calibrate_camera3d.py)")
    C = np.asarray(cam.centre, float)[:2]
    depths, sides = [], {"camera side": [], "far side": []}
    for p in sorted(results.glob(f"{event}_*.json")):
        if p.stem.count("_") != 1:
            continue
        r = json.loads(p.read_text())
        had = float((r.get("tracker") or {}).get("foot_depth", 0.0))
        tl = r.get("identity_timeline") or {}
        for e in r.get("events", []):
            n = e.get("node")
            if not n or n.get("timed") != "coral" or n.get("level") == "L1" or "t" not in n:
                continue
            team = str(e.get("team"))
            if n.get("at_spot", {}).get(team, 0.0) < MIN_AT_SPOT:
                continue
            pts = []
            for slot, track in r["raw_tracks"].items():
                for row in track:
                    if not row[3] or not row[4] or abs(row[0] - n["t"]) > WINDOW:
                        continue
                    if (len(row[4]) > 3 and row[4][3] is not None and row[4][3] > (r["calibration"]["view"][1] + r["calibration"]["view"][3] + 10)):
                        continue  # a close-up's box: another camera
                    who = next((tm for a, b, tm in tl.get(slot, []) if a <= row[0] < b), r["identity"].get(slot))
                    if str(who) == team:
                        pts.append(row[1:3])
            if not pts:
                continue
            spot = reef3d.node_pose(e["alliance"], n["branch"])
            u = (spot - C) / np.linalg.norm(spot - C)
            d = had - float(np.dot(np.mean(pts, axis=0) - spot, u))  # the depth that puts this robot on its spot
            depths.append(d)
            c = np.asarray(reef3d.F.REEF_CENTRE[e["alliance"]], float)
            sides["camera side" if np.dot(spot - c, C - c) > 0 else "far side"].append(d)
    return depths, sides


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--results", type=Path, default=config.DATA_DIR / "results")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    depths, sides = placements(a.event, a.results)
    if len(depths) < MIN_N:
        sys.exit(f"{a.event}: only {len(depths)} placements with one robot clearly at the spot (need {MIN_N})")
    depth = float(np.clip(np.median(depths), 0.0, 0.8))
    print(f"{a.event}: foot depth {depth:.2f} m from {len(depths)} placements (spread {np.percentile(depths, 25):.2f} to "
          f"{np.percentile(depths, 75):.2f}); " + ", ".join(f"{k} {np.median(v):.2f} m (n {len(v)})" for k, v in sides.items() if v))
    if a.write:
        out = config.EVENTS_DIR / f"{a.event}_foot.json"
        out.write_text(json.dumps({"foot_depth": round(depth, 3), "n": len(depths), "by": "scripts/fit_foot_depth.py"}, indent=1))
        print("wrote", out)
