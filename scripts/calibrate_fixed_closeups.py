"""Solve an event's two close-up cameras together, for close-ups that stand still all event.

scripts/calibrate_camera3d.py --views solves each close-up by itself, which works when a camera was turned
between matches (its tags then show at several places). Cameras that never move show the same four or five
tags at the same pixels in every match, and one alone cannot tell its lens's bend from its distance. The two
are the same make, so solved together, sharing the lens, they can (camera3d.solve_same_lens).

Tags are the median over every frame given. Each is then left out in turn and predicted from the rest: that
error is what the solve is worth. The cameras are saved in configs/events/<event>_cam3d.json as "fixed",
beside the wide shot's: robots are tracked through them (vision/multicam.py) and close-up bumper reads are
placed with them (vision/fusion.py). configs/events/<event>_reef_cams.json, which the CORAL is read with, is
not touched.

usage: python scripts/calibrate_fixed_closeups.py EVENT [--frames DIR] [--matches 11] [--cover X,Y,W,H ...] [--write]
  --frames  a folder of full-size stills (jpg/png); default: frames of the event's processed matches
  --bottom  where the close-ups' picture ends, px (default: the frame's bottom)
  --cover   a broadcast graphic over the close-ups (a caption): a robot's box ending there hides its feet
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from autoscout import config  # noqa: E402
from autoscout.field import Calibration  # noqa: E402
from autoscout.vision import camera3d as c3, reef3d  # noqa: E402
from autoscout.vision.aux_views import panels  # noqa: E402

MIN_SEEN = 0.02  # share of the frames a tag must be read in
MAX_SPREAD = 6.0  # px a fixed camera's tag may wander between frames (5th to 95th percentile)


def stills(event: str, folder: Path | None, matches: int):
    """The event's frames, one at a time."""
    if folder is not None:
        for p in sorted([*folder.glob(f"{event}*.jpg"), *folder.glob(f"{event}*.png")]):
            yield cv2.imread(str(p))
        return
    from calibrate_camera3d import event_matches, match_frames

    for key in event_matches(event, matches):
        yield from match_frames(key, 12)[1]


def observe(frames, regions: dict, band) -> tuple[dict, int]:
    """({view: {tag: [corners in each frame]}}, frames used): frames showing the usual two panels only."""
    seen: dict = {n: {} for n in regions}
    used = 0
    for f in frames:
        if f is None or len(panels(f, band)) != 2:
            continue
        used += 1
        for n, region in regions.items():
            for i, c in c3.detect_tags(f, region, scales=(1, 2)).items():
                seen[n].setdefault(i, []).append(c)
    return seen, used


def main(a) -> None:
    cal = Calibration.load(a.event)
    year, (w, h) = cal.year, cal.frame_size
    views = {n: [int(v) for v in r] for n, r in (cal.aux_views or {}).items()}
    bottom = a.bottom or h
    regions = {n: (x, y, x + vw, bottom) for n, (x, y, vw, vh) in views.items()}
    top = min(r[1] for r in views.values())
    seen, used = observe(stills(a.event, a.frames, a.matches), regions, (top, max(r[1] + r[3] for r in views.values()) - top))
    print(f"{used} frames")
    obs = {}
    for n, tags in seen.items():
        obs[n] = {}
        for i, cs in sorted(tags.items()):
            C = np.array(cs)
            spread = float(np.ptp(np.percentile(C.mean(1), [5, 95], axis=0), axis=0).max())
            keep = len(C) >= max(2, MIN_SEEN * used) and i in c3.tag_layout(year)[0] and i not in a.drop
            print(f"  {n} tag {i}: {len(C)} frames, moved {spread:.1f} px{'' if keep else ' (not used)'}")
            if keep and spread > MAX_SPREAD:
                sys.exit(f"{n} moved during the event: use scripts/calibrate_camera3d.py --views")
            if keep:
                obs[n][i] = np.median(C, axis=0)
    centres = {n: (x + vw / 2, y + vh / 2) for n, (x, y, vw, vh) in views.items()}
    starts = {}
    for n in views:
        old = c3.load_event_camera(a.event, n) or reef3d.views(a.event, n.split("_")[0]).get("cam")
        x, y, vw, vh = views[n]
        starts[n] = old or c3.solve_from_tags(obs[n], (vw, vh), year, fit_k1=False, centre=centres[n])
    if any(s is None for s in starts.values()):
        sys.exit("too few tags to start from")
    cams = c3.solve_same_lens(obs, centres, (w, h), year, starts)
    if cams is None:
        sys.exit("needs two close-ups with two tags or more each")

    def miss(cam, i, c):
        return float(np.sqrt(((cam.project(c3.tag_corners(year, i)) - c) ** 2).sum(1).mean()))

    left = {}
    for n in obs:
        for i in obs[n]:
            rest = {m: {j: c for j, c in o.items() if (m, j) != (n, i)} for m, o in obs.items()}
            got = c3.solve_same_lens(rest, centres, (w, h), year, starts)
            if got and n in got:
                left[f"{n}:{i}"] = miss(got[n], i, obs[n][i])
    for n, c in cams.items():
        print(f"{n}: f {c.f:.0f}, bend {c.div:+.3f}, middle row {c.cy:.0f}, camera at {np.round(c.centre, 2).tolist()}, tags fit to {c.rms:.2f} px")
        if not c.covers(regions[n]):
            print(f"  WARNING: this lens only holds {c.reach:.0f} px from its middle, short of the panel's corners")
    print("left out and predicted: " + ", ".join(f"{k} {v:.1f}" for k, v in left.items()) + f" px (median {np.median(list(left.values())):.1f})")
    if not a.write:
        return
    path = c3.event_camera_path(a.event)
    saved = json.loads(path.read_text()) if path.exists() else {}
    for n, c in cams.items():
        saved[n] = {"camera": c.to_dict(), "fixed": True, "region": list(regions[n]),
                    "covers": [v for v in a.cover if v[0] < regions[n][2] and v[0] + v[2] > regions[n][0]],
                    "ref_tags": {str(i): np.round(v, 2).tolist() for i, v in obs[n].items()},
                    "by": f"scripts/calibrate_fixed_closeups.py, {used} frames; a tag left out is predicted to "
                          f"{np.median([v for k, v in left.items() if k.startswith(n)]):.1f} px (median)"}
    path.write_text(json.dumps(saved, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--frames", type=Path)
    ap.add_argument("--matches", type=int, default=11)
    ap.add_argument("--bottom", type=int)
    ap.add_argument("--drop", type=int, action="append", default=[], help="a tag to leave out")
    ap.add_argument("--cover", action="append", default=[], type=lambda s: [int(v) for v in s.split(",")], metavar="X,Y,W,H")
    ap.add_argument("--write", action="store_true")
    main(ap.parse_args())
