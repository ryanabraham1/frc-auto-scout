"""Field geometry: season field models and per-event camera calibration.

A calibration maps the broadcast's wide-angle shot to field coordinates (meters) with a
homography fitted from >= 4 named landmarks. The wide shot is fixed for a whole event, so
one calibration covers every match; small per-video shifts (re-framing, different stream
encodes) are absorbed by aligning each video to the calibration's reference frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import config


@dataclass
class FieldModel:
    name: str
    year: int
    length: float
    width: float
    auto_len: int
    teleop_len: int
    landmarks: dict[str, tuple[float, float]]
    zones: dict[str, tuple[float, float, float, float]]
    elements: dict[str, dict]
    game_pieces: dict[str, dict]
    robot_margin: float = 0.6  # m outside the field edge a detected robot's ground point may map to

    @classmethod
    def load(cls, year: int) -> "FieldModel":
        d = yaml.safe_load((config.FIELDS_DIR / f"{year}.yaml").read_text())
        return cls(
            name=d["name"], year=d["year"], length=d["length"], width=d["width"],
            auto_len=d["auto_len"], teleop_len=d["teleop_len"],
            landmarks={k: tuple(v) for k, v in d["landmarks"].items()},
            zones={k: tuple(v) for k, v in d["zones"].items()},
            elements=d.get("elements", {}), game_pieces=d.get("game_pieces", {}),
            robot_margin=d.get("robot_margin", 0.6),
        )

    def inside_solid(self, p, inset: float = 0.15) -> bool:
        """Is a field point inside an element no robot can stand in (e.g. a REEF), by more than inset m?"""
        for e in self.elements.values():
            if e.get("solid") and "radius" in e:
                if np.linalg.norm(np.asarray(p, float) - np.asarray(e["center"], float)) < e["radius"] - inset:
                    return True
        return False

    def zone_of(self, p) -> str | None:
        x, y = p
        for name, (x0, y0, x1, y1) in self.zones.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def element_center(self, name: str) -> np.ndarray:
        return np.array(self.elements[name]["center"], dtype=float)

    def dist_to_element(self, p, name: str) -> float:
        """Distance from a field point to the edge of an element (0 if inside)."""
        e = self.elements[name]
        c = np.array(e["center"], dtype=float)
        if "radius" in e:
            return max(0.0, float(np.linalg.norm(np.asarray(p) - c)) - e["radius"])
        half = np.array(e["size"], dtype=float) / 2
        d = np.maximum(np.abs(np.asarray(p) - c) - half, 0)
        return float(np.linalg.norm(d))

    def in_field(self, p, margin: float = 0.3) -> bool:
        return -margin <= p[0] <= self.length + margin and -margin <= p[1] <= self.width + margin


LENS_K1 = 0.1  # a lens bent less than this is treated as straight (its floor map is within centimetres)


def _event_lens(event_key: str, frame_size) -> tuple | None:
    """The lens of the event's 3D wide camera at this frame size, when it bends lines enough to matter."""
    try:
        from .vision import camera3d

        cam = camera3d.load_event_camera(event_key)
    except Exception:  # no camera file, or one that cannot be read: a plain floor map
        return None
    if cam is None or (abs(cam.k1) < LENS_K1 and not cam.fish):
        return None
    sx, sy = frame_size[0] / cam.size[0], frame_size[1] / cam.size[1]
    if cam.fish:
        return (cam.f * sx, cam.cx * sx, cam.cy * sy, 0.0, cam.aspect * sy / sx, *cam.fish)
    return (cam.f * sx, cam.cx * sx, cam.cy * sy, cam.k1)


@dataclass
class Calibration:
    """Per-event camera calibration for the wide shot."""
    event_key: str
    year: int
    view: tuple[int, int, int, int]  # x, y, w, h of the wide shot in the full frame
    points: dict[str, tuple[float, float]]  # landmark name -> pixel (full-frame coords)
    frame_size: tuple[int, int] = (1920, 1080)
    reference: str | None = None  # path to reference frame (for per-video alignment)
    overlay: dict | None = None  # cached OverlayLayout for this event
    # Extra broadcast views (picture-in-picture close-ups), keyed by the field element they show,
    # e.g. {"blue_reef": [x, y, w, h]}. Used to read which robot is at that element.
    aux_views: dict | None = None
    aux_watch: dict | None = None  # close-up view -> [x0, y0, x1, y1] (full frame) of the element it shows
    H: np.ndarray = field(default=None, repr=False)
    # (f, cx, cy, k1) of a wide-angle lens, in frame_size pixels. A floor map is a straight-line map, and
    # such a lens bends lines: pixels are straightened first, so the map still holds across the field.
    # Left out, it is taken from the event's 3D camera when that camera's lens bends enough to matter.
    # A lens measured on many points carries more: (f, cx, cy, 0, aspect, and camera3d.Camera's three `fish` numbers).
    lens: tuple | None = None

    def __post_init__(self):
        if self.lens is None:
            self.lens = _event_lens(self.event_key, self.frame_size)
        if self.H is None and len(self.points) >= 4:
            self.fit()

    def _lens_only(self):
        """The lens as a camera at the origin, looking along z."""
        if getattr(self, "_lens_of", None) is not self.lens:  # asked for with every point placed: made once per lens
            from .vision.camera3d import Camera

            f, cx, cy, k1, *rest = self.lens
            self._lens_cam = Camera(f, cx, cy, k1, np.zeros(3), np.zeros(3), self.frame_size,
                                    aspect=rest[0] if rest else 1.0, fish=tuple(rest[1:]))
            self._lens_of = self.lens
        return self._lens_cam

    def _straight(self, px: np.ndarray) -> np.ndarray:
        """Pixels as a lens that does not bend would have shown them."""
        if self.lens is None:
            return px
        return (self._lens_only().straight(px) * self.lens[0] + self.lens[1:3]).reshape(px.shape)

    def _bent(self, px: np.ndarray) -> np.ndarray:
        """The other way: where this lens shows a straightened pixel."""
        if self.lens is None:
            return px
        n = np.c_[(px.reshape(-1, 2) - self.lens[1:3]) / self.lens[0], np.ones(px.size // 2)]
        return self._lens_only().project(n).reshape(px.shape)

    def fit(self, fm: FieldModel | None = None) -> float:
        fm = fm or FieldModel.load(self.year)
        names = [n for n in self.points if n in fm.landmarks]
        src = self._straight(np.array([self.points[n] for n in names], dtype=np.float64))
        dst = np.array([fm.landmarks[n] for n in names], dtype=np.float64)
        if len(names) < 4:
            raise ValueError("need >= 4 landmarks")
        self.H, _ = cv2.findHomography(src, dst, 0)
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), self.H).reshape(-1, 2)
        return float(np.sqrt(((proj - dst) ** 2).sum(1)).mean())  # reprojection error (m)

    @property
    def H_inv(self) -> np.ndarray:
        if getattr(self, "_inv_of", None) is not self.H:  # asked for per robot box: inverted once per fit
            self._inv, self._inv_of = np.linalg.inv(self.H), self.H
        return self._inv

    def scaled(self, frame_size: tuple[int, int]) -> "Calibration":
        """Same calibration for a different video resolution."""
        sx = frame_size[0] / self.frame_size[0]
        sy = frame_size[1] / self.frame_size[1]
        if abs(sx - 1) < 1e-6 and abs(sy - 1) < 1e-6:
            return self
        v = self.view
        return Calibration(
            event_key=self.event_key, year=self.year,
            view=(int(v[0] * sx), int(v[1] * sy), int(v[2] * sx), int(v[3] * sy)),
            points={k: (p[0] * sx, p[1] * sy) for k, p in self.points.items()},
            frame_size=frame_size, reference=self.reference, overlay=None,
            lens=None if self.lens is None else (self.lens[0] * sx, self.lens[1] * sx, self.lens[2] * sy, self.lens[3],
                                                *(self.lens[4] * sy / sx if i == 4 else v for i, v in enumerate(self.lens[4:], 4))),
        )

    def shifted(self, dx: float, dy: float) -> "Calibration":
        """The same camera when a video's picture sits (dx, dy) px from the calibrated one."""
        import dataclasses

        lens = None if self.lens is None else (self.lens[0], self.lens[1] + dx, self.lens[2] + dy, *self.lens[3:])
        return dataclasses.replace(self, points={k: (x + dx, y + dy) for k, (x, y) in self.points.items()}, lens=lens, H=None)

    def to_field(self, pts) -> np.ndarray:
        a = self._straight(np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2))
        return cv2.perspectiveTransform(a, self.H).reshape(-1, 2)

    def to_image(self, pts) -> np.ndarray:
        a = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return self._bent(cv2.perspectiveTransform(a, self.H_inv)).reshape(-1, 2)

    def px_per_meter(self, img_pt) -> float:
        """Approximate image scale (pixels per meter) around an image point."""
        return float(self.px_per_meter_at([img_pt])[0])

    def px_per_meter_at(self, img_pts) -> np.ndarray:
        """px_per_meter of many image points at once."""
        f = self.to_field(img_pts)
        a = self.to_image(np.concatenate([f, f + [0.5, 0], f + [0, 0.5]])).reshape(3, -1, 2)
        return np.linalg.norm(a[1] - a[0], axis=1) + np.linalg.norm(a[2] - a[0], axis=1)

    def px_per_meter_x(self, field_pt) -> float:
        """Image pixels per meter along the field's length axis at a field point."""
        a = self.to_image([field_pt, (field_pt[0] + 0.5, field_pt[1])])
        return float(np.linalg.norm(a[1] - a[0]) * 2)

    def field_polygon_image(self, fm: FieldModel, margin: float = 0.0) -> np.ndarray:
        m = margin
        corners = [(-m, -m), (fm.length + m, -m), (fm.length + m, fm.width + m), (-m, fm.width + m)]
        # densify edges so the polygon follows the (projective) field boundary
        pts = []
        for i in range(4):
            a, b = np.array(corners[i]), np.array(corners[(i + 1) % 4])
            for s in np.linspace(0, 1, 12, endpoint=False):
                pts.append(a + s * (b - a))
        return self.to_image(pts).astype(np.int32)

    # ---- persistence -----------------------------------------------------------------
    @staticmethod
    def path_for(event_key: str) -> Path:
        return config.EVENTS_DIR / f"{event_key}.yaml"

    def save(self) -> Path:
        p = self.path_for(self.event_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = {
            "event_key": self.event_key, "year": self.year, "view": list(self.view),
            "frame_size": list(self.frame_size),
            "points": {k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in self.points.items()},
            "reference": self.reference, "overlay": self.overlay,
        }
        if self.aux_views:
            d["aux_views"] = {k: [int(v) for v in r] for k, r in self.aux_views.items()}
        if self.aux_watch:
            d["aux_watch"] = {k: [int(v) for v in r] for k, r in self.aux_watch.items()}
        p.write_text(yaml.safe_dump(d, sort_keys=False))
        return p

    @classmethod
    def load(cls, event_key: str) -> "Calibration | None":
        p = cls.path_for(event_key)
        if not p.exists():
            return None
        d = yaml.safe_load(p.read_text())
        return cls(
            event_key=d["event_key"], year=d["year"], view=tuple(d["view"]),
            points={k: tuple(v) for k, v in d["points"].items()},
            frame_size=tuple(d.get("frame_size", (1920, 1080))),
            reference=d.get("reference"), overlay=d.get("overlay"), aux_views=d.get("aux_views"),
            aux_watch=d.get("aux_watch"),
        )


def align_to_reference(cal: Calibration, frame: np.ndarray, ref: np.ndarray, strict: bool = False) -> Calibration | None:
    """Re-fit the calibration for a video whose framing moved slightly vs. the reference.

    ORB features in the wide-shot view are matched between this video's frame and the
    reference frame; the resulting image->image homography moves the landmark pixels.
    When the two cannot be matched the calibration comes back unchanged, or None with `strict`.
    """
    failed = None if strict else cal
    x, y, w, h = cal.view
    a = cv2.cvtColor(ref[y: y + h, x: x + w], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(frame[y: y + h, x: x + w], cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return failed
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < 30:
        return failed
    pa = np.float32([ka[m.queryIdx].pt for m in matches]) + [x, y]
    pb = np.float32([kb[m.trainIdx].pt for m in matches]) + [x, y]
    M, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    if M is None or inl.sum() < 25:
        return failed
    names = list(cal.points)
    moved = cv2.perspectiveTransform(np.float64([cal.points[n] for n in names]).reshape(-1, 1, 2), M).reshape(-1, 2)
    if np.abs(moved - np.float64([cal.points[n] for n in names])).max() < 0.5:
        return cal
    return Calibration(event_key=cal.event_key, year=cal.year, view=cal.view,
                       points={n: tuple(p) for n, p in zip(names, moved)},
                       frame_size=cal.frame_size, reference=cal.reference, overlay=cal.overlay)


class MoveWatch:
    """Notices a wide shot that is moved while a match is being played (a bumped tripod, an operator
    re-framing) and gives the calibration that fits from then on. Between matches align_to_reference
    does this once per video; this is the same check repeated through the match.

    Two checks in a row must agree before anything changes: robots and FUEL crossing the picture move
    the measured landmarks by a pixel or two (up to 2.6 px over 49 checks of seven matches, none of
    which moved)."""

    MOVE_PX = 6.0

    def __init__(self, cal: Calibration, ref: np.ndarray, every: float = 8.0):
        self.base, self.cal, self.ref, self.every = cal, cal, ref, every  # base fits `ref`
        self.due = float("-inf")
        self.pending: Calibration | None = None
        self.moves: list = []  # [(video t, px)]

    @staticmethod
    def _apart(a: Calibration, b: Calibration) -> float:
        return float(max(np.abs(np.subtract(a.points[n], b.points[n])).max() for n in a.points))

    def check(self, t: float, frame: np.ndarray) -> Calibration | None:
        """The new calibration when the camera has just been found moved, else None."""
        if t < self.due or self.ref is None:
            return None
        self.due = t + self.every
        now = align_to_reference(self.base, frame, self.ref, strict=True)
        if now is None or self._apart(now, self.cal) <= self.MOVE_PX:
            self.pending = None
            return None
        if self.pending is not None and self._apart(now, self.pending) <= self.MOVE_PX / 2:
            self.moves.append((round(float(t), 1), round(self._apart(now, self.cal), 1)))
            self.cal, self.pending = now, None
            return now
        self.pending, self.due = now, t + 1.0  # look again shortly: a move stays, a glitch does not
        return None


def view_similarity(frame: np.ndarray, ref: np.ndarray, view) -> float:
    """0..1 similarity of the wide-shot region to the reference (detects camera cuts)."""
    x, y, w, h = view
    a = cv2.resize(cv2.cvtColor(frame[y: y + h, x: x + w], cv2.COLOR_BGR2GRAY), (160, 90))
    b = cv2.resize(cv2.cvtColor(ref[y: y + h, x: x + w], cv2.COLOR_BGR2GRAY), (160, 90))
    a = cv2.GaussianBlur(a, (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(b, (5, 5), 0).astype(np.float32)
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
