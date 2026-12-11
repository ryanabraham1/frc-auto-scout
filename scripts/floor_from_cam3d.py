"""Replace an event's clicked floor map with the one its 3D camera gives (autoscout/vision/camera3d.py).

The floor calibration is a handful of clicked landmarks, and the ones a wide shot offers are poor: a HUB's
centre is hidden under the HUB, and four points leave nothing to average. The 3D camera is solved from
dozens of AprilTag corners. Every floor landmark is projected through it and written as the event's
calibration points, so robot positions, zones and element regions all come from the 3D solve with no other
change. The camera's source match becomes the reference frame that other matches are aligned to.

A lens that bends lines (k1) cannot be a floor map exactly; the fit error printed is what that costs.

usage: python scripts/floor_from_cam3d.py EVENT [--dry-run]
"""
import argparse
import json
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from autoscout.field import Calibration, FieldModel  # noqa: E402
from autoscout.vision import camera3d as c3  # noqa: E402


def floor_points(cam: c3.Camera, fm: FieldModel, region) -> dict[str, tuple[float, float]]:
    """{landmark: pixel} for the floor landmarks the camera's picture shows."""
    names = list(fm.landmarks)
    P = np.array([(*fm.landmarks[n], 0.0) for n in names], float)
    px = cam.project(P)
    x0, y0, x1, y1 = region
    ok = (cam.depth(P) > 0) & (px[:, 0] >= x0) & (px[:, 0] <= x1) & (px[:, 1] >= y0) & (px[:, 1] <= y1)
    # a lens that bends a lot folds points from outside its picture back into it: a landmark is in view
    # only if its pixel leads back to it
    with np.errstate(invalid="ignore"):
        ok &= np.hypot(*(cam.floor(px)[:, :2] - P[:, :2]).T) < 0.05
    return {n: (float(p[0]), float(p[1])) for n, p, k in zip(names, px, ok) if k}


def floor_error(cal: Calibration, cam: c3.Camera, fm: FieldModel) -> np.ndarray:
    """How far (m) the floor map puts each point of a grid over the field from where the camera does."""
    gx, gy = np.meshgrid(np.linspace(0.3, fm.length - 0.3, 14), np.linspace(0.3, fm.width - 0.3, 7))
    P = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    return np.hypot(*(cal.to_field(cam.project(P)) - P[:, :2]).T)


def write_points(event: str, points: dict) -> None:
    """Swap the points block of the event's yaml, keeping its comments and everything else."""
    p = Calibration.path_for(event)
    block = "points:\n  # floor landmarks seen through the 3D camera (scripts/floor_from_cam3d.py)\n" + "".join(
        f"  {k}: [{v[0]:.1f}, {v[1]:.1f}]\n" for k, v in points.items())
    text, n = re.subn(r"^points:\n(?:[ \t]+.*\n|\n)*", block, p.read_text(), count=1, flags=re.M)
    if not n:
        raise ValueError(f"{p} has no points block")
    p.write_text(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cal = Calibration.load(a.event)
    fm = FieldModel.load(cal.year)
    saved = json.loads(c3.event_camera_path(a.event).read_text())["wide"]
    cam = c3.Camera.from_dict(saved["camera"])
    if tuple(cam.size) != tuple(cal.frame_size):
        sys.exit(f"camera solved at {cam.size}, calibration drawn at {cal.frame_size}")
    old = floor_error(cal, cam, fm)
    points = floor_points(cam, fm, saved["region"])
    if len(points) < 6:
        sys.exit(f"only {len(points)} floor landmarks in view")
    new_cal = Calibration(event_key=cal.event_key, year=cal.year, view=cal.view, points=points,
                          frame_size=cal.frame_size)
    new = floor_error(new_cal, cam, fm)
    print(f"{a.event}: clicked map vs 3D camera: median {np.median(old):.2f} m, worst {old.max():.2f} m")
    print(f"{a.event}: map from the camera ({len(points)} landmarks, k1 {cam.k1:.3f}): median {np.median(new):.2f} m, "
          f"worst {new.max():.2f} m")
    if a.dry_run:
        sys.exit(0)
    write_points(a.event, points)
    if not cal.reference:
        from align_event import set_reference  # the camera's own match is framed like the camera

        print("reference frame:", set_reference(a.event, saved["from_match"]))
    print("wrote", Calibration.path_for(a.event))
