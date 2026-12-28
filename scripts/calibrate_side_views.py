"""Solve the two side cameras of the 2026 Championship screen layout (Houston, and the events that share it).

Both are one make of camera with one lens. Each view is that camera's 960 x 540 picture with its lower part cut
off, so the lens's middle is far below the middle of what is shown (row 1002 of a 1080-row frame), and a solve
that takes the shown panel's middle bends the picture wrongly. With the lens known, the two or three tags a view
shows settle where the camera stands and points. The lens and its middle were measured by FRC Vision Scout on 78
stretches of video (side_views.py, https://github.com/jonathannorris/frc-vision-scout, MIT).

usage: python scripts/calibrate_side_views.py MATCH_KEY [--draw out.jpg] [--write]
Tags are gathered over the match; the stretch in which the camera stood still longest is the event's reference.
Run scripts/calibrate_camera3d.py for the wide shot first. Prints the fit; --write puts it in <event>_cam3d.json."""
import argparse
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from calibrate_camera3d import draw, match_frames  # noqa: E402
from autoscout.field import Calibration, FieldModel  # noqa: E402
from autoscout.vision import camera3d as c3  # noqa: E402

FOCAL, K1, K2, ROW = 680.0, -0.364, 0.094, 1002.0  # px and rows of a 1920 x 1080 frame
BANNER = [510, 982, 900, 76]  # the division's name plate over both views (x, y, w, h): it hides the feet of near robots
CENTRES = {0: 480.0, 1: 1440.0}  # the lens's middle column, for the left and the right view


def division_bend() -> float:
    """The lens's bend in the division model (Camera.div), which never folds over."""
    u = np.linspace(0, 1.1, 200)  # straight, in focal lengths
    r = u * (1 + K1 * u ** 2 + K2 * u ** 4)
    fit = least_squares(lambda p: r / (1 + p[0] * r ** 2) - u, [-0.3])
    print(f"division bend {fit.x[0]:.3f}, off by at most {FOCAL * np.abs(r / (1 + fit.x[0] * r ** 2) - u).max():.1f} px")
    return float(fit.x[0])


def solve_pose(obs, centre, div, size, year, scale):
    tags, _ = c3.tag_layout(year)
    ids = sorted(i for i in obs if i in tags)
    if len(ids) < 2:
        return None
    obj = np.concatenate([c3.tag_corners(year, i) for i in ids])
    img = np.concatenate([np.asarray(obs[i], float) for i in ids])
    f = FOCAL * scale
    lens = c3.Camera(f, *centre, 0.0, np.zeros(3), np.zeros(3), size, div=div)
    flat = lens.straight(img)
    best = None
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rv, tv = cv2.solvePnP(obj, flat.reshape(-1, 1, 2), np.eye(3), None, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        cam = lambda p: c3.Camera(f * np.exp(p[6]), *centre, 0.0, p[:3], p[3:6], size, div=div)  # noqa: E731
        sol = least_squares(lambda p: np.r_[(cam(p).project(obj) - img).ravel(), 100 * p[6]], np.r_[rv.ravel(), tv.ravel(), 0.0],
                            loss="soft_l1", f_scale=2.0, x_scale=np.r_[[0.1] * 3, [1.0] * 3, 0.05])
        c = cam(sol.x)
        c.rms = float(np.sqrt(((c.project(obj) - img) ** 2).sum(1).mean()))
        c.n_points, c.tags = len(obj), ids
        if c.depth(obj).min() > 0 and (best is None or c.rms < best.rms):
            best = c
    return best


def still_of(frames, region, year):
    """The view as it stood for most of the match, averaged: frames whose tags sit where they mostly do."""
    seen = [c3.detect_tags(f, region, scales=(1, 2)) for f in frames]
    ids = {}
    for o in seen:
        for i, c in o.items():
            ids.setdefault(i, []).append(c.mean(0))
    mid = {i: np.median(v, 0) for i, v in ids.items() if len(v) >= 3}
    keep = [f for f, o in zip(frames, seen) if any(i in mid for i in o)
            and all(np.linalg.norm(o[i].mean(0) - mid[i]) < 1.5 for i in o if i in mid)]
    return (np.median(np.array(keep), 0).astype(np.uint8), keep) if len(keep) >= 5 else (None, [])


def refine(cam, still, region, year, read, verbose=""):
    """The near tags a view decodes say little about how far it tilts, and a camera 0.6 m up turns a tilt of half a
    degree into a metre of floor. The field's far tags, too small to decode, are found by drawing them where the
    camera shows them (calibrate_wide_lines.match_tags) and the camera is fitted to all of them."""
    from calibrate_wide_lines import match_tags

    for half in (30, 14, 6, 4):
        tags = {**match_tags(still, cam, year, region, half), **read}
        ids = sorted(tags)
        obj = np.concatenate([c3.tag_corners(year, i) for i in ids])
        img = np.concatenate([np.asarray(tags[i], float) for i in ids])
        build = lambda p, base=cam: base.like(base.f * np.exp(p[6]), p[:3], p[3:6], cx=base.cx + p[7], cy=base.cy + p[8], div=base.div + p[9])  # noqa: E731
        free = len(ids) >= 6  # few tags: only where it stands and points
        tie = np.r_[1 / 0.03, 1 / 15.0, 1 / 25.0, 1 / 0.05] if free else np.full(4, 1e4)
        sol = least_squares(lambda p: np.r_[(build(p).project(obj) - img).ravel(), tie * p[6:]], np.r_[np.ravel(cam.rvec), np.ravel(cam.tvec), np.zeros(4)],
                            loss="soft_l1", f_scale=1.0, x_scale=np.r_[[0.05] * 3, [0.3] * 3, 0.02, 10, 10, 0.05])
        cam = build(sol.x)
        err = np.linalg.norm(cam.project(obj) - img, axis=1).reshape(-1, 4).mean(1)
        cam.rms, cam.n_points, cam.tags = float(np.sqrt((err ** 2).mean())), len(obj), ids
        if verbose:
            print(f"  {verbose} +-{half} px: tags {dict(zip(ids, np.round(err, 1).tolist()))}, f {cam.f:.0f}, middle {cam.cx:.0f},{cam.cy:.0f}, "
                  f"at {np.round(cam.centre, 2).tolist()}")
    return cam, tags


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--video", help="the match's video, when it has not been processed yet")
    ap.add_argument("--no-banner", action="store_true", help="the broadcast puts no name plate over the views")
    ap.add_argument("--draw")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    event = a.match.split("_")[0]
    year = int(event[:4])
    if a.video:
        from calibrate_wide_lines import frames_of

        frames = frames_of(a.video, 90)
    else:
        frames = match_frames(a.match, 90)[1]
    cal, fm, div = Calibration.load(event), FieldModel.load(year), division_bend()
    h, w = frames[0].shape[:2]
    s = w / 1920
    p = c3.event_camera_path(event)
    out = json.loads(p.read_text()) if p.exists() else {}
    img = np.median(np.array(frames), axis=0).astype(np.uint8)
    for name, r in cal.aux_views.items():
        x, y, pw, ph = [int(v * w / cal.frame_size[0]) for v in r]
        region = (x, y, x + pw, y + ph)
        still, same = still_of(frames, region, year)
        if still is None:
            print(f"{name}: no stretch where the camera stood still")
            continue
        obs = {i: c for i, c in c3.observe_tags(same[::3] + [still], region, scales=(1, 2, 3)).items() if i in c3.tag_layout(year)[0]}
        cam = solve_pose(obs, (CENTRES[int(x > w / 3)] * s, ROW * s), div, (int(960 * s), int(540 * s)), year, s)
        if cam is None:
            print(f"{name}: too few tags {sorted(obs)}")
            continue
        cam, obs = refine(cam, still, region, year, obs, name)
        print(f"{name}: tags {cam.tags}, {cam.rms:.2f} px, f {cam.f:.0f}, camera at {np.round(cam.centre, 2).tolist()}, whole panel {cam.covers(region)}")
        out[name] = {"camera": cam.to_dict(), "from_match": a.match, "region": list(region),
                     "ref_tags": {str(i): np.round(c, 2).tolist() for i, c in obs.items()},
                     "covers": [] if a.no_banner else [[int(v * s) for v in BANNER]]}
        panel = draw(cam, still.copy(), fm, year, obs)
        img[y: y + ph, x: x + pw] = panel[y: y + ph, x: x + pw]
    if a.draw:
        cv2.imwrite(a.draw, img[int(740 * s):])
    if a.write:
        p.write_text(json.dumps(out, indent=1))
        print("wrote", p)
