"""A full 3D model of a broadcast camera, solved from the field's AprilTags.

The floor homography (field.Calibration) only says where a pixel lands on the carpet. Anything above the
carpet (a ball in flight, the top of a robot, a HUB opening) needs the whole camera: where it stands,
where it looks, its focal length and how much its lens bends straight lines. Every AprilTag on the field
has a published 3D pose, so a few tags seen in a view give all of that, with no clicking.

    cam = solve_from_tags(observe_tags(frames, region), frame_size, year)
    cam.project(points_3d)        -> pixels
    cam.floor(pixels, z=0.0)      -> field (x, y) where each pixel's ray meets height z
    cam.rays(pixels)              -> camera centre, unit ray directions

Coordinates are the repo's field frame (configs/fields/<year>.yaml): metres, x from the blue wall,
z up from the carpet. Pixels are full-frame.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from .. import config

# cv2.aruco reports a tag's corners starting from the corner that is bottom-right for a viewer facing the
# tag as it hangs on the field (see tag_corners). Found by fitting every rotation; the others miss by ~20 px.
CORNER_ORDER = ("br", "bl", "tl", "tr")


@lru_cache(maxsize=None)
def tag_layout(year: int) -> tuple[dict[int, tuple], float]:
    """({tag id: (x, y, z, yaw deg, pitch deg)}, tag edge length in m) for a season's field."""
    d = json.loads((config.FIELDS_DIR / f"{year}_tags.json").read_text())
    return {int(k): tuple(v) for k, v in d["tags"].items()}, float(d["tag_size"])


def tag_corners(year: int, tid: int, order=CORNER_ORDER) -> np.ndarray:
    """4x3 world corners of a tag, in the order cv2.aruco reports them."""
    tags, size = tag_layout(year)
    x, y, z, yaw, pitch = tags[tid]
    a, p = np.radians(yaw), np.radians(pitch)
    n = np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), np.sin(p)])  # the way the tag faces
    right = np.cross(-n, [0.0, 0.0, 1.0])  # the viewer's right, facing the tag
    right /= np.linalg.norm(right)
    up = np.cross(right, -n)
    c, h = np.array([x, y, z]), size / 2
    pt = {"tl": c - right * h + up * h, "tr": c + right * h + up * h,
          "br": c + right * h - up * h, "bl": c - right * h - up * h}
    return np.array([pt[k] for k in order])


def _fish_bend(fish: tuple, a):
    return a * (1 + sum(k * a ** (2 * i) for i, k in enumerate(fish, start=1)))


@lru_cache(maxsize=256)
def _fish_table(fish: tuple) -> tuple:
    """(the angle up to which this fisheye bend keeps growing, the bent angle there, 400 angles up to it, those bent).
    Worked out once per lens: it is asked for with every point put through the lens, and doing it anew each time was
    most of the time spent placing robots and FUEL on a 2026 match."""
    a = np.linspace(0, 1.5, 1501)
    bent = _fish_bend(fish, a)
    down = np.flatnonzero(np.diff(bent) <= 0)
    i = int(down[0]) if len(down) else len(a) - 1
    grid = np.linspace(0, float(a[i]), 400)
    on_grid = _fish_bend(fish, grid)
    grid.flags.writeable = on_grid.flags.writeable = False  # shared by every caller
    return float(a[i]), float(bent[i]), grid, on_grid


@dataclass
class Camera:
    f: float
    cx: float
    cy: float
    k1: float
    rvec: np.ndarray
    tvec: np.ndarray
    size: tuple[int, int]
    rms: float = 0.0  # px, over the points it was solved from
    n_points: int = 0
    tags: list = field(default_factory=list)
    # The lens bend, one of two ways. k1 (OpenCV's) turns back on itself when it is strongly negative: past
    # `reach` px from the middle the picture folds over, and pixels there have no answer. `div` (the division
    # model: straight = bent / (1 + div * bent^2), in focal lengths) never does. When set, k1 is not used.
    div: float = 0.0
    # Or a wide lens measured on many points: `fish` (OpenCV's fisheye polynomial, bent angle = a (1 + k1 a^2 +
    # k2 a^4 + ...) for a ray at angle a to the axis) and `aspect`, how much taller than wide its pixels show
    # things (a broadcast squeezes a camera's picture into its panel). When set, k1 and div are not used.
    fish: tuple = ()
    aspect: float = 1.0

    def like(self, f: float | None = None, rvec=None, tvec=None, **kw) -> "Camera":
        """This camera's lens, zoomed to `f` and standing and pointing elsewhere."""
        return replace(self, f=self.f if f is None else f, rvec=self.rvec if rvec is None else rvec,
                       tvec=self.tvec if tvec is None else tvec, **kw)

    def _fish_top(self) -> tuple[float, float]:
        """(the angle up to which the fisheye bend keeps growing, the bent angle there)."""
        return _fish_table(tuple(self.fish))[:2]

    def _fish_bend(self, a):
        return _fish_bend(self.fish, a)

    @property
    def reach(self) -> float:
        """How far from the lens's middle (px) this lens model holds; inf when it holds everywhere."""
        if self.fish:
            return self.f * self._fish_top()[1]
        if self.div:
            return self.f / np.sqrt(-self.div) if self.div < 0 else np.inf
        return self.f * 2 / 3 * np.sqrt(-1 / (3 * self.k1)) if self.k1 < 0 else np.inf

    def covers(self, region) -> bool:
        """Does the lens model hold over the whole of a picture (x0, y0, x1, y1)?"""
        x0, y0, x1, y1 = region
        return bool(max(np.hypot(x - self.cx, y - self.cy) for x in (x0, x1) for y in (y0, y1)) < self.reach)

    def straight(self, px) -> np.ndarray:
        """Pixels -> where a lens that does not bend shows them, in focal lengths from the middle. Past
        `reach` the direction stops at the last one the model has."""
        d = (np.asarray(px, np.float64).reshape(-1, 2) - (self.cx, self.cy)) / (self.f, self.f * self.aspect)
        if self.fish:
            top, last, grid, on_grid = _fish_table(tuple(self.fish))
            r = np.linalg.norm(d, axis=1, keepdims=True)
            want = np.minimum(r, last)
            a = np.interp(want, on_grid, grid)
            for _ in range(6):  # Newton from a table look-up
                slope = 1 + sum((2 * i + 1) * k * a ** (2 * i) for i, k in enumerate(self.fish, start=1))
                a = np.clip(a - (self._fish_bend(a) - want) / np.maximum(slope, 1e-6), 0.0, top)
            return d * (np.tan(a) / np.maximum(r, 1e-12))
        if self.div:
            r2 = np.minimum((d ** 2).sum(1, keepdims=True), (0.999 * self.reach / self.f) ** 2)
            return d / (1 + self.div * r2)
        if not self.k1:
            return d
        # u * (1 + k1 u^2) = r, by Newton. cv2.undistortPoints stops after five rounds, which near the
        # fold is up to tens of pixels short.
        r = np.linalg.norm(d, axis=1, keepdims=True)
        top = np.sqrt(-1 / (3 * self.k1)) if self.k1 < 0 else np.inf
        u = np.minimum(r, top * 0.999)
        for _ in range(30):
            last = u
            u = np.clip(u - (u * (1 + self.k1 * u * u) - r) / np.maximum(1 + 3 * self.k1 * u * u, 1e-6), 0.0, top)
            if not len(u) or np.abs(u - last).max() < 1e-14:  # settled, mostly after four or five rounds
                break
        return d * (u / np.maximum(r, 1e-12))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f * self.aspect, self.cy], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, 0.0, 0.0, 0.0, 0.0])

    @property
    def R(self) -> np.ndarray:
        import cv2

        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ np.asarray(self.tvec, float).reshape(3)

    def project(self, pts) -> np.ndarray:
        import cv2

        p = np.asarray(pts, np.float64).reshape(-1, 1, 3)
        if not len(p):
            return np.zeros((0, 2))
        if self.div or self.fish:
            q = p.reshape(-1, 3) @ self.R.T + np.asarray(self.tvec, float).reshape(3)
            u = q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-9, 1e-9, q[:, 2:])
            if self.fish:
                r = np.linalg.norm(u, axis=1, keepdims=True)
                a = np.minimum(np.arctan(r), self._fish_top()[0])  # past the lens's edge: at its edge
                return u * (self._fish_bend(a) / np.maximum(r, 1e-12)) * (self.f, self.f * self.aspect) + (self.cx, self.cy)
            bend = 2 / (1 + np.sqrt(np.maximum(1 - 4 * self.div * (u ** 2).sum(1, keepdims=True), 0.0)))
            return self.f * bend * u + (self.cx, self.cy)
        out, _ = cv2.projectPoints(p, np.asarray(self.rvec, float), np.asarray(self.tvec, float), self.K, self.dist)
        return out.reshape(-1, 2)

    def depth(self, pts) -> np.ndarray:
        """Distance along the optical axis (m); <= 0 is behind the camera."""
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        return (self.R @ p.T).T[:, 2] + float(np.asarray(self.tvec).reshape(3)[2])

    def rays(self, px) -> tuple[np.ndarray, np.ndarray]:
        """(camera centre, Nx3 unit directions in the field frame) of the rays through pixels."""
        n = self.straight(px)
        d = np.c_[n, np.ones(len(n))] @ self.R  # R.T @ d for every row
        return self.centre, d / np.linalg.norm(d, axis=1, keepdims=True)

    def floor(self, px, z: float = 0.0) -> np.ndarray:
        """Field (x, y) where each pixel's ray meets the horizontal plane at height z (nan above the horizon, and
        where the lens model does not reach)."""
        c, d = self.rays(px)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (z - c[2]) / d[:, 2]
        out = c[:2] + lam[:, None] * d[:, :2]
        far = np.hypot(*((np.asarray(px, np.float64).reshape(-1, 2) - (self.cx, self.cy)) / (1, self.aspect)).T) >= self.reach
        out[~(lam > 0) | far] = np.nan
        return out

    def to_dict(self) -> dict:
        return {"f": round(float(self.f), 3), "cx": round(float(self.cx), 2), "cy": round(float(self.cy), 2),
                "k1": round(float(self.k1), 5), **({"div": round(float(self.div), 5)} if self.div else {}),
                **({"fish": [round(float(k), 6) for k in self.fish], "aspect": round(float(self.aspect), 6)} if self.fish else {}),
                "rvec": [round(float(v), 6) for v in np.ravel(self.rvec)],
                "tvec": [round(float(v), 5) for v in np.ravel(self.tvec)], "size": list(self.size),
                "rms": round(float(self.rms), 3), "n_points": int(self.n_points), "tags": list(self.tags)}

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(f=d["f"], cx=d["cx"], cy=d["cy"], k1=d.get("k1", 0.0), rvec=np.array(d["rvec"], float),
                   tvec=np.array(d["tvec"], float), size=tuple(d["size"]), rms=d.get("rms", 0.0),
                   n_points=d.get("n_points", 0), tags=d.get("tags", []), div=d.get("div", 0.0),
                   fish=tuple(d.get("fish", ())), aspect=d.get("aspect", 1.0))

    def shifted(self, dx: float, dy: float) -> "Camera":
        """The same camera for a picture moved (dx, dy) px inside the frame (a re-laid-out broadcast)."""
        return replace(self, cx=self.cx + dx, cy=self.cy + dy)


def detect_tags(frame, region=None, scales=(1, 2, 3, 4)) -> dict[int, np.ndarray]:
    """{tag id: 4x2 corners, full-frame px} in one frame. Small tags only decode enlarged, so several
    scales are tried and the largest scale that found a tag gives its corners."""
    import cv2

    x0, y0, x1, y1 = region if region is not None else (0, 0, frame.shape[1], frame.shape[0])
    g = frame[y0:y1, x0:x1]
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    out = {}
    for det in _detectors():
        for s in scales:
            gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s != 1 else g
            corners, ids, _ = det.detectMarkers(gs)
            for c, i in zip(corners, ids.flatten() if ids is not None else []):
                # OpenCV puts pixel centres at integer coordinates: undo the resize about the half-pixel
                out[int(i)] = (c.reshape(4, 2) + 0.5) / s - 0.5 + [x0, y0]
    return out


_tag_readers = threading.local()


def _detectors() -> tuple:
    """The stock detector, then one tuned for tags only ~15 px across (a wide shot of the whole field):
    finer threshold windows, smaller allowed outlines, sub-pixel corners. The tuned one runs last so its
    corners are the ones kept."""
    import cv2

    if hasattr(_tag_readers, "pair"):
        return _tag_readers.pair
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 53, 4
    p.minMarkerPerimeterRate = 0.005
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    _tag_readers.pair = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters()), cv2.aruco.ArucoDetector(d, p)
    return _tag_readers.pair


def observe_tags(frames, region=None, min_seen: int = 2, scales=(1, 2, 3, 4)) -> dict[int, np.ndarray]:
    """Tag corners over several frames of a fixed camera: {id: median 4x2 corners}. Robots and people
    cover tags part of the time, and a single frame's corners jitter by a pixel or so. A tag seen in
    two places (the same tag in the wide shot and in a close-up) must be separated by `region`."""
    seen: dict[int, list] = {}
    for f in frames:
        for i, c in detect_tags(f, region, scales).items():
            seen.setdefault(i, []).append(c)
    out = {}
    for i, cs in seen.items():
        cs = np.array(cs)
        if len(cs) < min_seen:
            continue
        med = np.median(cs, axis=0)
        keep = np.abs(cs - med).reshape(len(cs), -1).max(1) < 4.0  # same place: drop misreads of another tag
        if keep.sum() >= min_seen:
            out[i] = np.median(cs[keep], axis=0)
    return out


def _residuals(params, obj, img, size, fit_k1, fit_cy):
    import cv2

    f, k1, cy_off = params[0], params[1] if fit_k1 else 0.0, params[2] if fit_cy else 0.0
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2 + cy_off], [0, 0, 1.0]])
    pr, _ = cv2.projectPoints(obj, params[3:6], params[6:9], K, np.array([k1, 0, 0, 0, 0.0]))
    return (pr.reshape(-1, 2) - img).ravel()


def solve(obj, img, size, fit_k1: bool = True, fit_cy: bool = False, f_range=(400, 8000), centre=None) -> Camera | None:
    """Camera from 3D points and their pixels. The principal point is the middle of `size` (the picture
    the camera made, which for a broadcast panel is that panel, not the whole frame): pass `centre` for
    a panel that sits elsewhere in the frame."""
    import cv2
    from scipy.optimize import least_squares

    obj = np.asarray(obj, np.float64).reshape(-1, 3)
    img = np.asarray(img, np.float64).reshape(-1, 2)
    if len(obj) < 6:
        return None
    cx, cy = centre if centre is not None else (size[0] / 2, size[1] / 2)
    shift = np.array([cx - size[0] / 2, cy - size[1] / 2])
    img0 = img - shift  # solve as if the panel were centred in `size`
    best = None
    for f in np.geomspace(*f_range, 40):
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(obj, img0, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.sqrt(((pr.reshape(-1, 2) - img0) ** 2).sum(1).mean()))
        if (R := cv2.Rodrigues(rv)[0]) is not None and ((R @ obj.T).T[:, 2] + tv[2]).min() <= 0:
            continue  # a mirror solution with the field behind the camera
        if best is None or err < best[0]:
            best = (err, f, rv.ravel(), tv.ravel())
    if best is None:
        return None
    _, f, rv, tv = best
    x0 = np.r_[f, 0.0, 0.0, rv, tv]
    # far fewer points than a calibration target: only let the lens bend when the points can show it
    fit_k1 = fit_k1 and len(obj) >= 16
    lo = np.r_[f_range[0], -0.6 if fit_k1 else -1e-9, -0.35 * size[1] if fit_cy else -1e-9, [-np.inf] * 6]
    hi = np.r_[f_range[1], 0.6 if fit_k1 else 1e-9, 0.35 * size[1] if fit_cy else 1e-9, [np.inf] * 6]
    sol = least_squares(_residuals, x0, args=(obj, img0, size, fit_k1, fit_cy), bounds=(lo, hi), loss="soft_l1",
                        f_scale=2.0, x_scale=np.r_[f, 0.1, 50.0, [0.1] * 3, [1.0] * 3])
    p = sol.x
    res = _residuals(p, obj, img0, size, fit_k1, fit_cy).reshape(-1, 2)
    return Camera(f=float(p[0]), cx=float(cx), cy=float(cy + (p[2] if fit_cy else 0.0)), k1=float(p[1] if fit_k1 else 0.0),
                  rvec=p[3:6].copy(), tvec=p[6:9].copy(), size=tuple(size),
                  rms=float(np.sqrt((res ** 2).sum(1).mean())), n_points=len(obj))


def solve_from_tags(obs: dict[int, np.ndarray], size, year: int, extra=None, **kw) -> Camera | None:
    """Camera from observe_tags output. `extra`: [(xyz, pixel)] other known points (clicked landmarks)."""
    tags, _ = tag_layout(year)
    ids = sorted(i for i in obs if i in tags)
    if len(ids) < 2:
        return None
    obj = np.concatenate([tag_corners(year, i) for i in ids])
    img = np.concatenate([np.asarray(obs[i], float) for i in ids])
    if extra:
        obj = np.vstack([obj, [e[0] for e in extra]])
        img = np.vstack([img, [e[1] for e in extra]])
    cam = solve(obj, img, size, **kw)
    if cam is not None:
        cam.tags = ids
    return cam


def solve_best(obs: dict[int, np.ndarray], size, year: int, extra=None, centre=None) -> Camera | None:
    """The simplest camera that fits: lens distortion and a shifted principal point are only kept when
    they cut the error by a quarter. With a dozen points a freer model fits noise, and a camera that
    fits noise is wrong everywhere the points are not."""
    best = None
    for fit_k1, fit_cy in ((False, False), (True, False), (True, True)):
        cam = solve_from_tags(obs, size, year, extra=extra, fit_k1=fit_k1, fit_cy=fit_cy, centre=centre)
        if cam is not None and (best is None or cam.rms < 0.75 * best.rms):
            best = cam
    return best


ZOOM = 0.15  # how far a match's focal length may sit from the event's: a nudged zoom ring, not another lens
TAG_OFF = 3.0  # px: one tag this far off while the others fit was read wrong (half hidden, or its neighbour)


def reaim(cam: Camera, obs: dict[int, np.ndarray], year: int, zoom: float = ZOOM) -> Camera | None:
    """The same camera as a match's tags show it: `obs` is observe_tags output.

    A broadcast camera stays on its tripod, but it is turned and its zoom nudged between matches, and
    sometimes during one (a close-up at 2026cosp sat 228 px away by qm14, an 18 degree pan; one at
    2026mttd went from f 860 to 827). Its place and lens bend are kept from the event's solve; where it
    points and its focal length are fitted, four numbers, so two visible tags are plenty. One tag that
    will not fit while the rest do is left out. None when fewer than two known tags are seen."""
    import cv2
    from scipy.optimize import least_squares

    tags, _ = tag_layout(year)
    ids = sorted(i for i in obs if i in tags)
    if len(ids) < 2:
        return None
    centre, R0 = cam.centre, cam.R
    # start from the event's aim turned by how far the tags sit from where it would show them
    every = np.concatenate([tag_corners(year, i) for i in ids])
    ok = cam.depth(every) > 0.1
    dx, dy = (np.concatenate([np.asarray(obs[i], float) for i in ids])[ok] - cam.project(every[ok])).mean(0) if ok.any() else (0.0, 0.0)
    th, ph = np.arctan2(dx, cam.f), -np.arctan2(dy, cam.f)
    turn = (np.array([[1, 0, 0], [0, np.cos(ph), -np.sin(ph)], [0, np.sin(ph), np.cos(ph)]])
            @ np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]))
    starts = [cv2.Rodrigues(turn @ R0)[0].ravel(), np.asarray(cam.rvec, float).ravel()]
    span = max(zoom, 1e-9) * cam.f

    def fit(ids):
        obj = np.concatenate([tag_corners(year, i) for i in ids])
        img = np.concatenate([np.asarray(obs[i], float) for i in ids])

        def res(p):
            R = cv2.Rodrigues(p[:3])[0]
            aimed = cam.like(p[3], p[:3], -R @ centre)
            return (aimed.project(obj) - img).ravel()

        sol = min((least_squares(res, np.r_[rv, cam.f], bounds=(np.r_[[-np.inf] * 3, cam.f - span], np.r_[[np.inf] * 3, cam.f + span]),
                                 loss="soft_l1", f_scale=2.0, x_scale=np.r_[[0.1] * 3, cam.f]) for rv in starts),
                  key=lambda r: r.cost)
        err = np.sqrt((res(sol.x).reshape(-1, 4, 2) ** 2).sum(2).mean(1))  # per tag
        R = cv2.Rodrigues(sol.x[:3])[0]
        out = cam.like(float(sol.x[3]), sol.x[:3].copy(), -R @ centre, rms=float(np.sqrt((err ** 2).mean())),
                       n_points=len(obj), tags=list(ids))
        return out, err

    out, err = fit(ids)
    if len(ids) >= 3 and err.max() > TAG_OFF:  # which tag is wrong shows in the fit without it
        best = min((fit([i for i in ids if i != left])[0] for left in ids), key=lambda c: c.rms)
        if best.rms < 0.5 * out.rms:
            out = best
    return out


def tags_as_seen(cam: Camera, year: int, region=None) -> dict[int, np.ndarray]:
    """{tag id: 4x2 corners} where `cam` shows each of the field's tags that faces it, inside `region`
    (x0, y0, x1, y1) when given."""
    tags, _ = tag_layout(year)
    out = {}
    for i in tags:
        c = tag_corners(year, i)
        if cam.depth(c).min() <= 0.1:
            continue
        px = cam.project(c)
        if region is None or (px[:, 0].min() >= region[0] and px[:, 1].min() >= region[1]
                              and px[:, 0].max() < region[2] and px[:, 1].max() < region[3]):
            out[i] = px
    return out


def repoint(src: Camera, dst: Camera, px) -> np.ndarray:
    """Where `dst` shows what `src` shows at pixels `px`, for two aims of one camera (same place, so
    the answer does not depend on how far away the thing is)."""
    c, d = src.rays(px)
    return dst.project(c + 1000.0 * d)


ZOOM_TIE = 20.0  # px of error a match's zoom costs per unit it differs from the event's (5% = one px)


def solve_shared(views: list[dict[int, np.ndarray]], size, year: int, centre=None,
                 clean: bool = True) -> tuple[Camera, list[Camera | None]] | None:
    """One camera from several matches' tags (each observe_tags output): the tripod's place and the
    lens bend are the same in all of them; where it points differs, and its zoom a little. A close-up
    sees three to five tags, which in one match leaves focal length and distance free to trade against
    each other (solves of one camera from single matches came out metres apart); a camera that was
    turned between matches shows the same tags at different places in its picture, and that settles
    it. Returns (the camera as the first usable match aims it, the camera as each match aims it; None
    where a match shows too few tags). With `clean`, a tag that will not fit in a match while the rest
    do (read wrong, or half hidden) is left out and the solve repeated."""
    import cv2
    from scipy.optimize import least_squares

    tags, _ = tag_layout(year)
    sets = []
    for obs in views:
        ids = sorted(i for i in obs if i in tags)
        sets.append(None if len(ids) < 2 else (ids, np.concatenate([tag_corners(year, i) for i in ids]),
                                               np.concatenate([np.asarray(obs[i], float) for i in ids])))
    use = [i for i, v in enumerate(sets) if v is not None]
    if not use:
        return None
    first = max(use, key=lambda i: len(sets[i][0]))
    start = solve_best(views[first], size, year, centre=centre)
    if start is None:
        return None
    aims = {i: reaim(start, views[i], year, zoom=0.0) for i in use}
    use = [i for i in use if aims[i] is not None]
    cx, cy = start.cx, start.cy
    fit_k1 = sum(len(sets[i][1]) for i in use) >= 16

    def unpack(p):
        per = p[5:].reshape(-1, 4)
        return p[0], (p[1] if fit_k1 else 0.0), p[2:5], per[:, :3], p[0] * np.exp(per[:, 3])

    def res(p, tie=True):
        _, k1, C, rvs, fs = unpack(p)
        out = []
        for i, rv, f in zip(use, rvs, fs):
            R = cv2.Rodrigues(rv)[0]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            pr, _ = cv2.projectPoints(sets[i][1], rv, -R @ C, K, np.array([k1, 0, 0, 0, 0.0]))
            out.append((pr.reshape(-1, 2) - sets[i][2]).ravel())
        return np.concatenate(out + ([ZOOM_TIE * p[5:].reshape(-1, 4)[:, 3]] if tie else []))

    x0 = np.r_[start.f, start.k1 if fit_k1 else 0.0, start.centre, np.concatenate([np.r_[np.ravel(aims[i].rvec), 0.0] for i in use])]
    n = 4 * len(use)
    lo = np.r_[400, -0.6 if fit_k1 else -1e-9, [-np.inf] * 3, np.tile([-np.inf] * 3 + [-ZOOM], len(use))]
    hi = np.r_[8000, 0.6 if fit_k1 else 1e-9, [np.inf] * 3, np.tile([np.inf] * 3 + [ZOOM], len(use))]
    sol = least_squares(res, x0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0,
                        x_scale=np.r_[start.f, 0.1, [1.0] * 3, np.tile([0.1] * 3 + [0.05], len(use))])
    _, k1, C, rvs, fs = unpack(sol.x)
    cams: list = [None] * len(views)
    errs = {}
    for i, rv, f in zip(use, rvs, fs):
        R = cv2.Rodrigues(rv)[0]
        cam = Camera(float(f), cx, cy, float(k1), rv.copy(), -R @ C, tuple(size), 0.0, len(sets[i][1]), sets[i][0])
        err = np.sqrt(((cam.project(sets[i][1]) - sets[i][2]) ** 2).sum(1).reshape(-1, 4).mean(1))  # per tag
        cam.rms = float(np.sqrt((err ** 2).mean()))
        cams[i] = cam
        errs.update({(i, t): e for t, e in zip(sets[i][0], err)})
    if clean and len(errs) > 4:
        typical = float(np.median(list(errs.values())))
        bad = [k for k, e in errs.items() if e > TAG_OFF and e > 3 * typical]
        if bad:
            kept = [{t: c for t, c in o.items() if (i, t) not in bad} for i, o in enumerate(views)]
            return solve_shared(kept, size, year, centre, clean=False)
    return cams[use[0]], cams


def solve_same_lens(views: dict[str, dict[int, np.ndarray]], centres: dict[str, tuple[float, float]], size, year: int,
                    starts: dict[str, Camera]) -> dict[str, Camera] | None:
    """Several fixed cameras of one make, solved together: each has its own place and aim, and they share
    focal length, lens bend and how far the picture's middle sits from the lens's (`centres`: each panel's
    middle; only the height is fitted). A broadcast's two REEF close-ups show four or five tags each. Alone
    that cannot tell a lens's bend from its distance, and the two solves come out metres of floor apart;
    together it can: at 2025casj a tag left out of the solve is then predicted to 1.6 px (median), against
    5 px with a straight lens. The bend is the division model's: k1 fits the tags as well, but folds the
    picture over 442 px from the middle, and the panels' corners are 571 px out.
    `views`: {name: observe_tags output}; `starts`: a rough camera for each."""
    from scipy.optimize import least_squares

    tags, _ = tag_layout(year)
    names = [n for n in views if n in starts and sum(i in tags for i in views[n]) >= 2]
    pts = {n: (np.concatenate([tag_corners(year, i) for i in sorted(views[n]) if i in tags]),
               np.concatenate([np.asarray(views[n][i], float) for i in sorted(views[n]) if i in tags])) for n in names}
    if len(names) < 2 or 2 * sum(len(o) for o, _ in pts.values()) < 2 * (3 + 6 * len(names)):
        return None

    def cams(p):
        return {n: Camera(float(p[0]), centres[n][0], centres[n][1] + float(p[2]), 0.0, p[3 + 6 * k: 6 + 6 * k],
                          p[6 + 6 * k: 9 + 6 * k], tuple(size), div=float(p[1])) for k, n in enumerate(names)}

    def res(p):
        c = cams(p)
        return np.concatenate([(c[n].project(pts[n][0]) - pts[n][1]).ravel() for n in names])

    f0 = float(np.mean([starts[n].f for n in names]))
    pose = np.concatenate([np.r_[np.ravel(starts[n].rvec), np.ravel(starts[n].tvec)] for n in names])
    lo = np.r_[0.5 * f0, -1.2, -400.0, np.full(len(pose), -np.inf)]
    hi = np.r_[2.0 * f0, 0.4, 400.0, np.full(len(pose), np.inf)]
    fits = [least_squares(res, np.r_[f0, bend, dy, pose], bounds=(lo, hi), loss="soft_l1", f_scale=2.0,
                          x_scale=np.r_[f0, 0.1, 50.0, np.tile([0.1] * 3 + [1.0] * 3, len(names))])
            for bend, dy in ((0.0, 0.0), (-0.3, 70.0))]
    out = cams(min(fits, key=lambda s: s.cost).x)
    for n, c in out.items():
        c.rvec, c.tvec = c.rvec.copy(), c.tvec.copy()
        c.rms = float(np.sqrt(((c.project(pts[n][0]) - pts[n][1]) ** 2).sum(1).mean()))
        c.n_points, c.tags = len(pts[n][0]), [i for i in sorted(views[n]) if i in tags]
    return out


def event_camera_path(event_key: str):
    return config.EVENTS_DIR / f"{event_key}_cam3d.json"


@lru_cache(maxsize=None)
def _read(path):
    return json.loads(path.read_text()) if path.exists() else None


def _event_file(event_key: str):
    return _read(event_camera_path(event_key))  # by its path: the folder can be another one (tests)


def load_event_camera(event_key: str, view: str = "wide") -> Camera | None:
    """The event's solved camera for a view (scripts/calibrate_camera3d.py), or None."""
    d = _event_file(event_key)
    return Camera.from_dict(d[view]["camera"]) if d and view in d else None


def view_spec(event_key: str, view: str = "wide") -> dict:
    """Everything saved for one of the event's cameras ({} when it was never solved)."""
    d = _event_file(event_key)
    return d.get(view, {}) if d else {}


def reference_tags(event_key: str, view: str = "wide") -> dict[int, np.ndarray]:
    d = _event_file(event_key)
    return {int(k): np.array(v, float) for k, v in d[view].get("ref_tags", {}).items()} if d and view in d else {}


def frame_shift(event_key: str, frames, region=None, view: str = "wide", scales=(1, 2, 3, 4)) -> tuple[float, float, int]:
    """(dx, dy, tags used): how far this video's picture sits from the one the event camera was solved
    on, from the tags both show. Broadcast framing moves between matches (a bumped tripod, a re-laid-out
    stream); the tags don't."""
    ref = reference_tags(event_key, view)
    obs = observe_tags(frames, region, min_seen=1, scales=scales)
    d = [np.mean(obs[i] - ref[i], axis=0) for i in obs if i in ref]
    if not d:
        return 0.0, 0.0, 0
    dx, dy = np.median(np.array(d), axis=0)
    return float(dx), float(dy), len(d)
