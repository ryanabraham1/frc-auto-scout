"""Solve an event's wide-shot camera in 3D from the field's AprilTags (autoscout/vision/camera3d.py).

Tags big enough to decode are found by themselves. In a wide shot of the whole field the wall tags are
often too small to decode but easy to see: give each one's centre with --click ID:X,Y (full-frame px),
which pins down the camera's distance and focal length (hub tags alone all lie in one plane).

usage: python scripts/calibrate_camera3d.py MATCH_KEY [--click 13:142.6,528 ...] [--bottom 645] [--draw out.jpg]
       python scripts/calibrate_camera3d.py MATCH_KEY --views      # the close-up cameras only, wide shot kept
Writes configs/events/<event>_cam3d.json: "wide", plus one camera per close-up view of the event's
calibration (aux_views) that shows enough tags. Close-ups show the hub tags large, so they solve unaided.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from autoscout import config  # noqa: E402
from autoscout.field import Calibration, FieldModel  # noqa: E402
from autoscout.vision import camera3d as c3  # noqa: E402


def video_path(result: dict) -> str:
    v = str(result["video"])
    for p in (Path(v), config.DATA_DIR / "videos" / f"{v}.mp4", config.DATA_DIR / "integration" / "clips" / f"{v}.mp4"):
        if p.exists():
            return str(p)
    raise FileNotFoundError(v)


def match_frames(match_key: str, n: int = 30) -> tuple[dict, list]:
    d = json.loads((config.DATA_DIR / "results" / f"{match_key}.json").read_text())
    cap = cv2.VideoCapture(video_path(d))
    c = d["clock"]
    out = []
    for t in np.linspace(c["auto_end_vt"] - 15, c["teleop_end_vt"] - 5, n):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            out.append(f)
    return d, out


def draw(cam, img, fm, year, seen=()):
    L, W = fm.length, fm.width

    def line(a, b, col):
        P = cam.project([np.array(a) + (np.array(b) - np.array(a)) * s for s in np.linspace(0, 1, 30)]).astype(np.int32)
        cv2.polylines(img, [P], False, col, 1)

    edges = [((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (L, W, 0)), ((L, W, 0), (0, W, 0)), ((0, W, 0), (0, 0, 0)),
             ((L / 2, 0, 0), (L / 2, W, 0))]
    edges += [((x, y, 0), (x, y, 2)) for x in (0, L) for y in (0, W)]
    for a, b in edges:
        line(a, b, (0, 255, 255))
    tags, _ = c3.tag_layout(year)
    for i in tags:
        cv2.polylines(img, [cam.project(c3.tag_corners(year, i)).astype(np.int32)], True,
                      (0, 255, 0) if i in seen else (0, 140, 255), 1)
    return img


def warn_fold(cam, region):
    """A strong k1 fitted to tags near the middle can fold the picture over before its corners."""
    if not cam.covers(region):
        print(f"  WARNING: this lens folds over {cam.reach:.0f} px from its middle, inside the picture: no floor "
              "position past that. More tags near the edges would settle it")


def solve_wide(a, res, frames, cal, year):
    h, w = frames[0].shape[:2]
    bottom = a.bottom or min(h, cal.view[1] + cal.view[3] + 3)
    region = (0, 0, w, bottom)
    obs = {i: c for i, c in c3.observe_tags(frames, region).items() if i not in a.drop}
    tags, _ = c3.tag_layout(year)
    clicks = {int(c.split(":")[0]): [float(v) for v in c.split(":")[1].split(",")] for c in a.click}
    extra = [(tags[i][:3], px) for i, px in clicks.items()]
    cam = c3.solve_best(obs, (w, h), year, extra=extra, centre=(w / 2, bottom / 2))
    if cam is None:
        sys.exit(f"not enough tags: decoded {sorted(obs)}, clicked {sorted(clicks)}")
    print(f"decoded {sorted(obs)} clicked {sorted(clicks)}: rms {cam.rms:.2f} px over {cam.n_points} points, "
          f"f {cam.f:.0f}, k1 {cam.k1:.3f}, camera at {np.round(cam.centre, 2).tolist()}")
    warn_fold(cam, region)
    return {"camera": cam.to_dict(), "from_match": a.match, "region": list(region),
            "ref_tags": {str(i): np.round(c, 2).tolist() for i, c in obs.items()},
            "clicks": {str(i): v for i, v in clicks.items()}}, cam, obs, bottom


def event_matches(event: str, n: int = 8) -> list[str]:
    """Up to n of the event's processed matches whose video is at hand, spread across the event."""
    keys = []
    for p in (config.DATA_DIR / "results").glob(f"{event}_qm*.json"):
        if p.stem.count("_") == 1:
            try:
                video_path(json.loads(p.read_text()))
                keys.append(p.stem)
            except (FileNotFoundError, KeyError, ValueError):
                pass
    keys.sort(key=lambda k: int(k.split("qm")[1]))
    return [keys[i] for i in sorted({int(round(v)) for v in np.linspace(0, len(keys) - 1, min(n, len(keys)))})]


GHOST_AIM = 250.0  # px: a match whose close-up points further than this from the reference shows too little of the same picture
GHOST_MATCHES = 4  # fewer matches than this cannot tell a parked robot from the field


def as_aimed(pane_frame, region, cam, ref):
    """(A frame's close-up panel as `ref` would have shown it, which of its pixels the frame shows): the
    same camera, turned (`cam`)."""
    x0, y0, x1, y1 = region
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    src = c3.repoint(ref, cam, np.c_[gx.ravel(), gy.ravel()]).astype(np.float32)
    # outside the panel the frame shows another camera: leave those pixels black
    inside = (src[:, 0] >= x0) & (src[:, 0] < x1 - 1) & (src[:, 1] >= y0) & (src[:, 1] < y1 - 1)
    src[~inside] = -1
    return cv2.remap(pane_frame, src[:, 0].reshape(gx.shape), src[:, 1].reshape(gx.shape), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT), inside.reshape(gx.shape)


def solve_views(a, res, frames, cal, year) -> dict:
    """One camera per close-up view, from the tags several of the event's matches show (the named match
    first: its aim is the reference). Each view is its own picture inside the frame, so its lens centre
    is the middle of its panel."""
    h, w = frames[0].shape[:2]
    sx, sy = w / cal.frame_size[0], h / cal.frame_size[1]
    per = {a.match: frames[::3]}
    for k in event_matches(res["event_key"]):
        if k not in per:
            per[k] = match_frames(k, 8)[1]
    keys = [k for k, fr in per.items() if fr and fr[0].shape[:2] == (h, w)]
    out, cams = {}, {}
    for name, r in (cal.aux_views or {}).items():
        x, y, pw, ph = int(r[0] * sx), int(r[1] * sy), int(r[2] * sx), int(r[3] * sy)
        region = (x, y, x + pw, y + ph)
        seen = [{i: c for i, c in c3.observe_tags(per[k], region, scales=(1, 2)).items() if i not in a.drop} for k in keys]
        try:
            got = c3.solve_shared(seen, (pw, ph), year, centre=(x + pw / 2, y + ph / 2))
        except cv2.error:  # too few points spread too little: like too few tags
            got = None
        ref = got[1][0] if got else None
        if ref is None or ref.rms > 3.0:
            print(f"{name}: not solved (tags in {a.match}: {sorted(seen[0])})")
            continue
        print(f"{name}: f {ref.f:.0f}, k1 {ref.k1:.3f}, camera at {np.round(ref.centre, 2).tolist()}; tags missed by "
              + ", ".join(f"{k.split('_')[1]} {c.rms:.2f}" for k, c in zip(keys, got[1]) if c is not None) + " px")
        warn_fold(ref, region)
        out[name] = {"camera": ref.to_dict(), "from_match": a.match, "region": list(region),
                     "ref_tags": {str(i): np.round(c, 2).tolist() for i, c in seen[0].items()}}
        cams[name] = dict(zip(keys, got[1]))
    if out:  # what the robot detector boxes on the empty field, so a match can ignore it
        from autoscout.vision import multicam
        from autoscout.vision.detect import RobotDetector, find_weights

        det = RobotDetector(find_weights())
        for name, v in out.items():
            x0, y0, x1, y1 = region = v["region"]
            ref = cams[name][a.match]
            mid = ref.project([[8.27, 4.03, 0.5]])[0]  # the field's middle: how far each match's aim is from the reference
            panes, shown, used = [], [], 0
            for k in keys:
                cam = cams[name][k]
                if cam is None or cam.rms > multicam.REAIM_RMS or np.linalg.norm(cam.project([[8.27, 4.03, 0.5]])[0] - mid) > GHOST_AIM:
                    continue
                used += 1
                for f in per[k][:: max(1, len(per[k]) // 6)]:
                    img, ok = as_aimed(f, region, cam, ref)
                    panes.append(img)
                    shown.append(ok)
            if used < GHOST_MATCHES:
                print(f"{name}: too few matches aimed like {a.match} for its empty-field boxes ({used}): matches find their own")
                continue
            # where a turned camera did not look, show what the others saw there
            stack = np.where(np.array(shown)[..., None], np.array(panes, np.float32), np.nan)
            with np.errstate(all="ignore"):
                fill = np.nan_to_num(np.nanmedian(stack, axis=0)).astype(np.uint8)
            panes = [np.where(ok[..., None], img, fill) for img, ok in zip(panes, shown)]
            boxes = multicam.empty_field_boxes(det, [np.ascontiguousarray(p) for p in panes])
            v["ghosts"] = [[round(b.x0 + x0, 1), round(b.y0 + y0, 1), round(b.x1 + x0, 1), round(b.y1 + y0, 1)] for b in boxes]
            print(f"{name}: {len(boxes)} empty-field boxes from {len(panes)} frames")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--click", action="append", default=[], help="ID:X,Y centre of a tag too small to decode")
    ap.add_argument("--drop", type=int, action="append", default=[], help="decoded tag id to ignore (a misread)")
    ap.add_argument("--bottom", type=int, help="last frame row of the wide shot (default: bottom of the calibrated view)")
    ap.add_argument("--views", action="store_true", help="solve the close-up cameras and keep the saved wide shot")
    ap.add_argument("--draw", type=Path)
    a = ap.parse_args()
    res, frames = match_frames(a.match)
    event, year = res["event_key"], res["year"]
    cal, fm = Calibration.load(event), FieldModel.load(year)
    p = c3.event_camera_path(event)
    out = json.loads(p.read_text()) if p.exists() else {}
    if not a.views or "wide" not in out:
        out["wide"], cam, obs, bottom = solve_wide(a, res, frames, cal, year)
        if a.draw:
            img = draw(cam, np.median(np.array(frames), axis=0).astype(np.uint8), fm, year, obs)
            cv2.imwrite(str(a.draw), img[:bottom], [cv2.IMWRITE_JPEG_QUALITY, 92])
    out.update(solve_views(a, res, frames, cal, year))
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)
