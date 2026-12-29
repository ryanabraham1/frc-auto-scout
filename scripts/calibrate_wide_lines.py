"""Refine an event's wide camera on the field's long straight edges, with a lens that can bend the way real ones do.

AprilTags sit in the middle of the wide shot, so a camera solved from them alone is loose at the ends of the
field: at the 2026 Championship our tag-only cameras put robots by the ALLIANCE WALLs up to 0.6 m off. The tops of
the two guardrails, the carpet's edge and the CENTER LINE run the whole width of the picture. Starting from the event's
saved camera they are traced a few pixels either side of where it shows them, and tags and traces are fitted
together: place, aim, focal length, pixel aspect, the lens's middle and a three-number fisheye bend. The method (what
to trace, the three narrowing passes, the weak pull towards a straight lens) is FRC Vision Scout's
(field_landmarks.py, field.py, https://github.com/jonathannorris/frc-vision-scout, MIT, (c) Jonathan Norris).
No marked robot positions are used.

usage: python scripts/calibrate_wide_lines.py MATCH_KEY [--draw out.jpg] [--write]
Run scripts/calibrate_camera3d.py first; afterwards run scripts/floor_from_cam3d.py EVENT. Prints the fit and how
far off, on the floor, points left out of it land."""
import argparse
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from calibrate_camera3d import draw, match_frames  # noqa: E402
from autoscout.field import FieldModel  # noqa: E402
from autoscout.vision import camera3d as c3  # noqa: E402

RAIL = 0.508  # m, the guardrail's top
PASSES = ((14, 5.0), (6, 3.0), (3, 2.0))  # (px searched either side, px off the fit that is dropped)
HIDERS = [("hub", 1.2, 1.83), ("reef", 1.0, 1.85)]  # half width (m) and height of what stands on the floor and hides lines behind it
SPACING = 12.0  # px between traced samples
BEND_AT = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])  # rad, where the lens is pulled weakly towards a straight one


def edges(fm, near_low):
    """name -> (points along it, bright or dark, least contrast, px it is trusted to)."""
    s = np.linspace(0, 1, 900)[:, None]
    L, W = fm.length, fm.width
    seg = lambda a, b: np.array(a, float) + s * (np.array(b, float) - np.array(a, float))  # noqa: E731
    far = W if near_low else 0.0
    if fm.year == 2025:
        # the rails end at the CORAL STATIONS; the BARGE stands on the CENTER LINE; the black STARTING LINES are 2 in of
        # tape whose inner edge is the landmark's x
        a, b = 1.75, L - 1.75
        blue, red = fm.landmarks["blue_start_line_y0"][0] + 0.025, fm.landmarks["red_start_line_y0"][0] - 0.025
        return {"rail y=0": (seg((a, 0, RAIL), (b, 0, RAIL)), "bright", 25, 1.0),
                "rail y=W": (seg((a, W, RAIL), (b, W, RAIL)), "bright", 25, 1.0),
                "blue starting line": (seg((blue, 0, 0), (blue, W, 0)), "dark", 12, 1.0),
                "red starting line": (seg((red, 0, 0), (red, W, 0)), "dark", 12, 1.0)}
    return {"rail y=0": (seg((0, 0, RAIL), (L, 0, RAIL)), "bright", 25, 1.0),
            "rail y=W": (seg((0, W, RAIL), (L, W, RAIL)), "bright", 25, 1.0),
            "far carpet edge": (seg((0, far, 0), (L, far, 0)), "dark", 12, 1.5),
            "center line": (seg((L / 2, 0, 0), (L / 2, W, 0)), "bright", 25, 1.0)}


def hidden(cam, fm, pts, uv):
    out = np.zeros(len(pts), bool)
    for name, e in fm.elements.items():
        for key, half, h in HIDERS:
            if key not in name:
                continue
            c = np.array(e["center"], float)
            box = np.array([[c[0] + i * half, c[1] + j * half, z] for i in (-1, 1) for j in (-1, 1) for z in (0, h)])
            hull = cv2.convexHull(cam.project(box).astype(np.float32))
            near = np.linalg.norm(np.r_[c, h / 2] - cam.centre)
            out |= [(np.linalg.norm(p - cam.centre) > near) and cv2.pointPolygonTest(hull, (float(u), float(v)), True) > -4
                    for p, (u, v) in zip(pts, uv)]
    return out


def trace(gray, cam, fm, pts, kind, contrast, half, region):
    """Pixels on a thin bright (or dark) edge near where `cam` shows it, to a fraction of a pixel."""
    uv = cam.project(pts)
    m = half + 3
    ok = (cam.depth(pts) > 0.1) & (uv[:, 0] > m) & (uv[:, 0] < region[2] - m) & (uv[:, 1] > region[1] + m) & (uv[:, 1] < region[3] - m)
    if cam.fish or cam.k1:  # a folded lens shows far points inside the picture
        with np.errstate(invalid="ignore"):
            ok &= np.linalg.norm(cam.project(pts) - uv, axis=1) < 1
    ok &= ~hidden(cam, fm, pts, uv)
    out, last = [], None
    for i in np.flatnonzero(ok):
        u, v = uv[i]
        if last is not None and np.hypot(u - last[0], v - last[1]) < SPACING:
            continue
        last = (u, v)
        du, dv = uv[min(i + 1, len(uv) - 1)] - uv[max(i - 1, 0)]
        ui, vi = int(round(u)), int(round(v))
        across = abs(du) >= abs(dv)
        lo = (vi if across else ui) - half
        prof = gray[lo:lo + 2 * half + 1, ui - 1:ui + 2].mean(1) if across else gray[vi - 1:vi + 2, lo:lo + 2 * half + 1].mean(0)
        prof = -prof if kind == "dark" else prof
        t = int(np.argmax(prof))
        if prof[t] - np.median(prof) < contrast or t in (0, len(prof) - 1):
            continue
        a, b, c = prof[t - 1:t + 2]
        s = lo + t + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0)
        out.append((ui, s) if across else (s, vi))
    return np.array(out, float).reshape(-1, 2)


TAG_FIT, TAG_CLEAR = 0.8, 0.1  # how alike picture and drawn tag must be (0-1), and by how much the next best place must be less so
UP = 4  # tags are matched in a picture enlarged this much


def printed(tag: int) -> np.ndarray:
    """An AprilTag as it hangs on the field, white border included, 16 px a cell."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    p = cv2.aruco.generateImageMarker(d, tag, 8 * 16, borderBits=1)
    return cv2.copyMakeBorder(p, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)


def match_tags(still, cam, year, region, half) -> dict[int, np.ndarray]:
    """Tags too small to decode, found by drawing each where `cam` shows it and sliding the drawing over the picture.
    {tag: 4x2 corners}. A tag 6 px across is lost to a decoder; which of the field's tags hangs there is known."""
    gray = cv2.cvtColor(still, cv2.COLOR_BGR2GRAY)
    out = {}
    for i, c in c3.tags_as_seen(cam, year, (region[0] + 8, region[1] + 8, region[2] - 8, region[3] - 8)).items():
        across = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])
        if min(across) < 5 or np.linalg.det([c[1] - c[0], c[3] - c[0]]) <= 0:  # too small, or seen from behind
            continue
        grow = c.mean(0) + (c - c.mean(0)) * 10 / 8
        x0, y0 = np.floor(grow.min(0)).astype(int) - 1
        x1, y1 = np.ceil(grow.max(0)).astype(int) + 2
        w, h = x1 - x0, y1 - y0
        X0, Y0, X1, Y1 = x0 - half, y0 - half, x1 + half, y1 + half
        if X0 < region[0] or Y0 < region[1] or X1 > region[2] or Y1 > region[3]:
            continue
        cells = np.array([[0, 0], [160, 0], [160, 160], [0, 160]], np.float32)
        H = cv2.getPerspectiveTransform(cells, ((grow - (x0, y0)) * UP).astype(np.float32))
        fine = cv2.warpPerspective(printed(i), H, (w * UP, h * UP), flags=cv2.INTER_AREA, borderValue=128)
        fine = cv2.GaussianBlur(fine, (0, 0), 0.6 * UP).astype(np.float32)
        mask = cv2.warpPerspective(np.full((160, 160), 1, np.float32), H, (w * UP, h * UP), flags=cv2.INTER_NEAREST)
        area = cv2.resize(gray[Y0:Y1, X0:X1], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        score = np.nan_to_num(cv2.matchTemplate(area, fine, cv2.TM_CCOEFF_NORMED, mask=mask), nan=-1, posinf=-1, neginf=-1)
        y, x = np.unravel_index(np.argmax(score), score.shape)
        best = float(score[y, x])
        rest = score.copy()
        k = int(max(across) / 8 * 2 * UP)  # two cells: a tag moved by less still looks like itself
        rest[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1] = -1
        if best < TAG_FIT or best - rest.max() < TAG_CLEAR or x in (0, score.shape[1] - 1) or y in (0, score.shape[0] - 1):
            continue
        sub = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0  # noqa: E731
        dx = (x + sub(score[y, x - 1], best, score[y, x + 1])) / UP - half
        dy = (y + sub(score[y - 1, x], best, score[y + 1, x])) / UP - half
        out[i] = c + (dx, dy)
    return out


def camera(p, like):
    return like.like(float(np.exp(p[6])), p[:3].copy(), p[3:6].copy(), cx=float(p[8]), cy=float(p[9]), k1=0.0, div=0.0,
                     aspect=float(np.exp(p[7])), fish=tuple(p[10:13]))


def off_line(cam, pts, uv):
    """How far (px, signed) each pixel is from an edge as `cam` shows it."""
    line = cam.project(pts)
    i = np.clip(np.argmin(np.hypot(uv[:, None, 0] - line[None, :, 0], uv[:, None, 1] - line[None, :, 1]), 1), 1, len(line) - 2)
    d = line[i + 1] - line[i - 1]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    r = uv - line[i]
    return r[:, 0] * -d[:, 1] + r[:, 1] * d[:, 0]


def fit(cam0, obj, img, sig, lines, middle):
    def res(p):
        cam = camera(p, cam0)
        out = [((cam.project(obj) - img) / sig[:, None]).ravel()] + [off_line(cam, P, uv) / s for P, uv, s in lines]
        bend = cam._fish_bend(BEND_AT) / np.tan(BEND_AT) - 1
        a = np.linspace(0.05, 1.1, 22)
        slope = (cam._fish_bend(a + 1e-4) - cam._fish_bend(a - 1e-4)) / 2e-4
        out.append(np.r_[p[7] / 0.02, (p[8] - middle[0]) / 40, (p[9] - middle[1]) / 60, bend / 0.05, np.minimum(slope - 0.1, 0) / 0.01])
        return np.concatenate(out)

    p0 = np.r_[np.ravel(cam0.rvec), np.ravel(cam0.tvec), np.log(cam0.f), np.log(cam0.aspect), cam0.cx, cam0.cy,
               cam0.fish or (1 / 3 + cam0.k1, 2 / 15 + cam0.k1, 17 / 315)]
    sol = least_squares(res, p0, loss="soft_l1", f_scale=2.0, x_scale=np.r_[[0.05] * 3, [0.5] * 3, 0.1, 0.02, 30, 30, [0.1] * 3], max_nfev=400)
    return camera(sol.x, cam0)


def solve(cam, still, fm, year, read, extra, region, verbose=True):
    gray = cv2.GaussianBlur(cv2.cvtColor(still, cv2.COLOR_BGR2GRAY).astype(float), (3, 3), 0)
    best = None
    for half, gate in PASSES:
        tags = {**match_tags(still, cam, year, region, half), **read}
        cam, got, pts = one_pass(cam, gray, fm, year, tags, extra, region, half, gate, verbose)
        e = left_out(cam, got, pts)
        if verbose:
            print(f"     left out: floor moves {np.nanmedian(e) * 100:.1f} cm (median), {np.nanquantile(e, .95) * 100:.1f} cm (19 in 20)")
        # a narrow window drops an edge that runs beside where the fit has it, and then nothing holds that end of the
        # picture: the pass whose fit best predicts what it did not see is kept
        if best is None or np.nanquantile(e, .95) < best[0]:
            best = np.nanquantile(e, .95), cam, got, pts, tags
    return best[1:]


def one_pass(cam, gray, fm, year, tags, extra, region, half, gate, verbose):
    obj = np.concatenate([c3.tag_corners(year, i) for i in tags] + ([np.array([e[0] for e in extra])] if extra else []))
    img = np.concatenate([np.asarray(tags[i], float) for i in tags] + ([np.array([e[1] for e in extra])] if extra else []))
    sig = np.r_[np.full(4 * len(tags), 0.5), np.full(len(extra), 1.5)]
    middle = ((region[0] + region[2]) / 2, 430.0)  # a wide shot is cut from the top of the camera's own picture
    keep = np.ones(len(obj), bool)
    got = []
    for name, (P, kind, mc, s) in edges(fm, cam.centre[1] < fm.width / 2).items():
        uv = trace(gray, cam, fm, P, kind, mc, half, region)
        if len(uv) >= 3:
            got.append([name, P, uv, s])
    for _ in range(2):
        cam = fit(cam, obj[keep], img[keep], sig[keep], [(P, uv, s) for _, P, uv, s in got], middle)
        err = np.linalg.norm(cam.project(obj) - img, axis=1)
        keep = err < np.maximum(5 * sig, 2.5)
        for g in got:
            g[2] = g[2][np.abs(off_line(cam, g[1], g[2])) < gate]
        got = [g for g in got if len(g[2]) >= 3]
    r = np.concatenate([err[keep]] + [off_line(cam, P, uv) for _, P, uv, _ in got])
    cam.rms, cam.n_points = float(np.sqrt((r ** 2).mean())), len(r)
    if verbose:
        print(f"  +-{half} px: {({n: len(uv) for n, _, uv, _ in got})}, tags {sorted(tags)}, points {keep.sum()}/{len(keep)}, rms {cam.rms:.2f} px, "
              f"f {cam.f:.0f}, aspect {cam.aspect:.3f}, middle {cam.cx:.0f},{cam.cy:.0f}, at {np.round(cam.centre, 2).tolist()}")
    return cam, got, (obj, img, sig, keep, middle)


def left_out(cam, got, pts):
    """Every fifth of the points left out in turn: how far (m, on the floor at robot height) they then land."""
    obj, img, sig, keep, middle = pts
    out = []
    for k in range(5):
        tr = keep & (np.arange(len(obj)) // 4 % 5 != k)
        c = fit(cam, obj[tr], img[tr], sig[tr], [(P, uv[np.arange(len(uv)) // 6 % 5 != k], s) for _, P, uv, s in got], middle)
        px = np.concatenate([img[keep & ~tr]] + [uv[np.arange(len(uv)) // 6 % 5 == k] for _, _, uv, _ in got])
        out.append(np.linalg.norm(c.floor(px, 0.1)[:, :2] - cam.floor(px, 0.1)[:, :2], axis=1))
    return np.concatenate(out)


def frames_of(video, n):
    cap = cv2.VideoCapture(video)
    out = []
    for i in np.linspace(0.12, 0.85, n) * cap.get(cv2.CAP_PROP_FRAME_COUNT):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(f)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--video", help="the match's video, when it has not been processed yet")
    ap.add_argument("--start", help="another event whose saved camera to start from")
    ap.add_argument("--draw")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    event = a.match.split("_")[0]
    year = int(event[:4])
    frames = frames_of(a.video, 120) if a.video else match_frames(a.match, 120)[1]
    path = c3.event_camera_path(event)
    spec = json.loads(path.read_text())
    wide = spec["wide"]
    region, cam0, fm = wide["region"], c3.Camera.from_dict(wide["camera"]), FieldModel.load(year)
    still = np.median(np.array([f[:region[3]] for f in frames]), 0).astype(np.uint8)
    known, _ = c3.tag_layout(year)
    # the small tags of a wide shot decode in a picture averaged over time (no noise, no robots) more often than in any frame
    calm = [np.median(np.array([f[:region[3]] for f in frames[k::12]]), 0).astype(np.uint8) for k in range(12)]
    tags = {i: c for i, c in c3.observe_tags(calm, tuple(region)).items() if i in known}
    if a.start:
        cam0 = c3.reaim(c3.load_event_camera(a.start), tags, year) or c3.load_event_camera(a.start)
    extra = [(known[int(i)][:3], px) for i, px in wide.get("clicks", {}).items()]
    print(f"{event}: tags {sorted(tags)}, {len(extra)} clicked; saved camera at {np.round(cam0.centre, 2).tolist()}, rms {cam0.rms}")
    cam, got, pts, tags = solve(cam0, still, fm, year, tags, extra, region)
    cam.tags = sorted(tags)
    if pts[3].mean() < 0.7:
        sys.exit("the tags do not fit the traced lines: the starting camera was too far off, nothing written")
    print(f"kept: rms {cam.rms:.2f} px, whole picture covered: {cam.covers(region)}")
    if a.draw:
        img = draw(cam, still.copy(), fm, year, set(tags))
        for _, P, uv, _ in got:
            for u, v in uv:
                cv2.circle(img, (int(round(u)), int(round(v))), 2, (255, 0, 255), -1)
            cv2.polylines(img, [cam.project(P).astype(np.int32)], False, (0, 255, 0), 1)
        cv2.imwrite(a.draw, img)
    if a.write:
        wide.update(camera=cam.to_dict(), from_match=a.match, ref_tags={str(i): np.round(c, 2).tolist() for i, c in tags.items()},
                    traced={n: len(uv) for n, _, uv, _ in got})
        wide.pop("floor_points_from", None)
        path.write_text(json.dumps(spec, indent=1))
        print("wrote", path)
