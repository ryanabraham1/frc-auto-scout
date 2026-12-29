"""Robots seen by an event's close-up cameras, as positions on the field.

The wide shot loses robots behind a HUB, a referee or a pile of FUEL, and its detector misses the ones
whose hopper is full. The broadcast's two corner cameras look along the field from the other end of each
HUB and see many of them large and clear. Each camera is solved in 3D from the AprilTags
(camera3d, scripts/calibrate_camera3d.py --views), so a robot's box in a close-up gives a ray, and the
ray meets the carpet where the robot stands.

A close-up camera sits low (about 0.6 m up), so the carpet runs away from it at a shallow angle: one
pixel of box bottom is 3 cm of distance at 4 m and 13 cm at 8 m. Sideways the position is always good.
Every sighting therefore carries its range, and the tracker trusts a far one less (range_slack).

Positions follow the wide shot's convention, the floor under the middle of the box's bottom edge as the
wide camera would see it, so one robot seen by two cameras lands on one spot.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from . import camera3d
from .detect import Det, StaticSuppressor, alliance_from_pixels, iou, nms_merge

ROBOT_HALF = 0.40  # m from the edge of a robot nearest a camera to its middle
MAX_RANGE = 10.0  # m: past this a box bottom says too little about distance
MIN_BOX_W = 28  # px: smaller boxes in a close-up are robots at the far end (the wide shot's business)
EDGE = 4  # px: a box touching the bottom of the picture hides where the robot stands
COVER_EDGE = 12  # px: and one ending this near a graphic over the picture
# A robot whose bumpers are out of the picture or behind a graphic is placed by how wide it looks: this wide on
# average (m, bumper to bumper, turned any way). On 164 such boxes of robots marked by hand (2026cur, 2026hop) the
# mean of that distance and the box bottom's, which is never too near, is 0.44 m off in the middle case and
# within 1 m 83 times in 100; the box bottom alone 0.67 m and 68.
LOOKS_WIDE = 1.15
# Such a robot's box ends above its bumpers' lowest edge, never on the carpet, so the box's bottom is followed only down to
# that height (m; the rules let bumpers hang no lower than 2.5 in). From a camera 0.7 m up that is a tenth nearer. 2025
# keeps the carpet: its tracks were measured with that, and side cameras place half of their sightings this way there.
BUMPER_LOW = 0.064
HIDDEN_FOOT_SLACK = 1.5  # m added to such a sighting's range: it is trusted like one from farther off
CONF = 0.15  # weakest close-up box worth passing on (the tracker only lets it extend a tracked robot)
# The detector learned robots as the wide shot shows them, 60-100 px across. A robot near a close-up
# camera is 200-400 px across and goes unseen at the panel's own size; shrunk to a third it is found.
# Robots at the far end of the panel still need the larger size.
SIZES = (320, 640)
COLOUR = 0.7  # share of bumper-coloured pixels that overrules the detector's alliance
GHOST_CONF = 0.03  # anything the detector makes of the empty field is no robot, however faint
GHOST_IOU = 0.35
SAME_ACROSS = 0.9  # m across the ray: two cameras' sightings this close are one robot
SAME_ALONG = 0.7  # m along the ray, plus range_slack
# The same for a robot whose feet are hidden: placed by its width it is as good across and within 0.5 m along, and
# HIDDEN_FOOT_SLACK in its range must not widen this. With the numbers above, a robot that people hid from the wide
# shot was taken for its partner beside it in 27% of the looks where both had been read (2025casj), and dropped.
SAME_HIDDEN = (0.7, 1.0)
TWO_ROBOTS = 0.6  # m between two boxes of one close-up that are two robots, not one boxed twice


def range_slack(rng: float) -> float:
    """How far (m) along its ray a close-up sighting at this range may be off."""
    return 0.02 * rng * rng


@dataclass
class View:
    name: str
    cam: camera3d.Camera
    rect: tuple[int, int, int, int]  # x, y, w, h of the camera's picture in the frame
    ghosts: list | None = None  # the event's empty-field boxes (panel px), None when never measured
    plan: list | None = None  # [(from t, camera or None, ghosts)] when the camera was moved during the match
    covers: tuple = ()  # broadcast graphics over the picture (x, y, w, h, full-frame px)
    low: float = 0.0  # height (m) the bottom of a box with hidden feet is followed down to

    def at(self, t: float) -> None:
        """Use the camera as it stood at video time t (None while its tags are lost)."""
        for start, cam, ghosts in self.plan or ():
            if t >= start:
                self.cam, self.ghosts = cam, ghosts

    def robot(self, d: Det, wide_centre=None):
        """(field xy, range m) of a robot from its box (full-frame px): by the box's bottom, or by how wide it is
        when the robot's feet are hidden. None when the box doesn't show where it stands."""
        x, _y, w, _h = self.rect
        if self.cam is None or d.w < MIN_BOX_W:
            return None
        if self.feet_hidden(d):
            if d.x0 <= x + EDGE or d.x1 >= x + w - EDGE:
                return None  # cut off at the side too: its width says nothing
            return by_width(self.cam, d, wide_centre, MAX_RANGE, self.low)
        return near_edge(self.cam, d.foot, wide_centre, MAX_RANGE)

    def feet_hidden(self, d: Det) -> bool:
        return d.y1 >= self.rect[1] + self.rect[3] - EDGE or self._foot_covered(d)

    def _foot_covered(self, d: Det) -> bool:
        """Does the box end where a broadcast graphic (`covers`) begins, or behind it? Then its bottom is the
        graphic's edge, not where the robot stands. A quarter of its width behind the graphic is enough: the
        detector ends such a box at the graphic too (at 2026cmptx that put a robot 1.3 m off)."""
        return any(min(d.x1, cx + cw) - max(d.x0, cx) > 0.25 * d.w and cy - COVER_EDGE <= d.y1 < cy + ch
                   for cx, cy, cw, ch in self.covers)


def near_edge(cam: camera3d.Camera, foot, wide_centre=None, max_range: float = MAX_RANGE):
    """(field xy, range m) of the robot whose box has its bottom middle at pixel `foot` in a close-up: its
    middle, or the edge of it nearest `wide_centre`, which is the point the wide shot's boxes give. None
    when that pixel is not on the floor within `max_range` m."""
    a = cam.floor([foot])[0]
    if not np.all(np.isfinite(a)):
        return None
    c = cam.centre[:2]
    rng = float(np.linalg.norm(a - c))
    if rng > max_range or rng < 0.3:
        return None
    return _wide_edge(a + ROBOT_HALF * (a - c) / rng, wide_centre), rng


def by_width(cam: camera3d.Camera, d: Det, wide_centre=None, max_range: float = MAX_RANGE, low: float = 0.0):
    """`near_edge` for a robot whose box does not reach down to its feet, from how wide it looks."""
    row = (d.y0 + d.y1) / 2
    left, mid, right = (v[:2] / max(np.hypot(*v[:2]), 1e-9) for v in cam.rays([(d.x0, row), (d.foot[0], row), (d.x1, row)])[1])
    angle = float(np.arccos(np.clip(left @ right, -1, 1)))
    if angle < 1e-3:
        return None
    c = cam.centre[:2]
    away = LOOKS_WIDE / (2 * np.tan(angle / 2))
    end = cam.floor([d.foot], low)[0]
    if np.all(np.isfinite(end)):  # the robot goes on below its box, so it is no farther than the box's bottom says
        far = float(np.hypot(*(end - c))) + ROBOT_HALF
        away = min((away + far) / 2, far)
    if away > max_range:
        return None
    return _wide_edge(c + away * mid, wide_centre), away + HIDDEN_FOOT_SLACK


def _wide_edge(mid, wide_centre):
    """A robot's middle -> the edge of it the wide camera sees, which is where that camera's boxes put it."""
    if wide_centre is not None:  # the edge the wide camera sees
        u = mid - np.asarray(wide_centre[:2], float)
        mid = mid - ROBOT_HALF * u / max(np.linalg.norm(u), 1e-6)
    return mid


REAIM_RMS = 2.5  # px: a re-aimed camera that misses its tags by more than this is not that camera any more
MOVE_PX = 4.0  # tags this far from where the match's earlier frames had them: the camera was moved
MAX_AIMS = 4  # more aims than this in one match and the camera is being steered, not nudged
AIM_FRAMES = 14  # frames across a match that are checked for where each close-up points


def _typical(found: list[dict]) -> dict:
    """{tag: median corners} over a few frames' detect_tags output."""
    seen: dict[int, list] = {}
    for obs in found:
        for i, c in obs.items():
            seen.setdefault(i, []).append(c)
    return {i: np.median(np.array(cs), axis=0) for i, cs in seen.items()}


def _moved(obs: dict, ref: dict) -> bool | None:
    """Do one frame's tags sit somewhere else than `ref`'s? None when the two share no tag."""
    common = [i for i in obs if i in ref]
    if not common:
        return None
    return float(np.linalg.norm(np.median([np.mean(obs[i] - ref[i], axis=0) for i in common], axis=0))) > MOVE_PX


def aim_segments(samples: list, look=None, fill=None) -> list:
    """[(from t, {tag: corners})]: the stretches of a match over which a camera held still.

    samples: [(t, detect_tags output)] in time order. A robot or referee in front of a tag changes
    nothing, and one frame's misread is not a move: a stretch needs two frames, unless it is the match's
    last. `look(t)` reads the tags at another time, to find when between two samples the camera moved.
    `fill(tags)` adds where the other tags would be for a camera showing these, so a frame in which
    different tags happen to be in view can still be compared."""
    fill = fill or (lambda ref: ref)
    segs: list = []  # [from t, [obs], last t]
    for t, obs in samples:
        if not obs:
            continue
        if not segs:
            segs.append([float("-inf"), [obs], t])
            continue
        ref = fill(_typical(segs[-1][1]))
        if not _moved(obs, ref):
            segs[-1][1].append(obs)
            segs[-1][2] = t
            continue
        lo, hi = segs[-1][2], t
        for _ in range(4 if look is not None else 0):
            mid = (lo + hi) / 2
            moved = _moved(look(mid), ref)
            if moved is None:
                break
            lo, hi = (lo, mid) if moved else (mid, hi)
        segs.append([(lo + hi) / 2, [obs], t])
    k = 1
    while k < len(segs) - 1:  # a single odd frame between two stretches that agree
        if len(segs[k][1]) == 1 and not _moved(_typical(segs[k + 1][1]), fill(_typical(segs[k - 1][1]))):
            segs[k - 1][1] += segs[k + 1][1]
            segs[k - 1][2] = segs[k + 1][2]
            del segs[k: k + 2]
        else:
            k += 1
    return [(s[0], _typical(s[1])) for s in segs]


def measure_aims(event_key: str, rects: dict, samples: list, year: int, grab=None) -> dict:
    """{view: [{"t", "f", "rvec", "tvec", "rms", "tags"} or {"t", "lost": True}, ...]}: where each close-up
    camera points over this match, from the tags its panel shows (camera3d.reaim). samples: [(video t,
    frame)] across the match; `grab(t)` fetches another frame. A camera that held still has one entry;
    one moved during the match has one per stretch; one whose tags do not fit is `lost` for that stretch
    and its robots go unused. A view with no tags in sight, or steered all match, is left out."""
    out = {}
    for name, rect in (rects or {}).items():
        cam = camera3d.load_event_camera(event_key, name)
        if cam is None:
            continue
        if camera3d.view_spec(event_key, name).get("fixed"):  # bolted down: solved over many matches, nothing to measure
            out[name] = [{"t": 0.0, "f": cam.f, "rvec": [float(v) for v in cam.rvec], "tvec": [float(v) for v in cam.tvec],
                          "rms": cam.rms, "tags": cam.tags}]
            continue
        x, y, w, h = [int(v) for v in rect]
        region = (x, y, x + w, y + h)
        # a close-up shows its tags large: no need to enlarge the picture to decode them
        look = lambda t: camera3d.detect_tags(f, region, scales=(1, 2)) if (f := grab(t)) is not None else {}  # noqa: E731

        def fill(ref, cam=cam):
            aimed = camera3d.reaim(cam, ref, year)
            if aimed is None or aimed.rms > REAIM_RMS:
                return ref
            return {**camera3d.tags_as_seen(aimed, year, region), **ref}

        def observe(sample):
            t, frame = sample
            return t, camera3d.detect_tags(frame, region, scales=(1, 2))

        # Preserve the temporal order. Only the independent, already decoded frames run
        # concurrently. Midpoint seeks still belong to the owner of the video decoder.
        with ThreadPoolExecutor(max_workers=4) as pool:
            observations = list(pool.map(observe, samples))
        segs = aim_segments(observations, look if grab is not None else None, fill)
        if not segs or len(segs) > MAX_AIMS:
            continue
        aims = []
        for start, obs in segs:
            aimed = camera3d.reaim(cam, obs, year)
            t = 0.0 if start == float("-inf") else round(float(start), 2)
            if aimed is None or aimed.rms > REAIM_RMS:
                aims.append({"t": t, "lost": True})
            else:
                aims.append({"t": t, "f": round(aimed.f, 2), "rvec": [round(float(v), 6) for v in aimed.rvec],
                             "tvec": [round(float(v), 5) for v in aimed.tvec], "rms": round(aimed.rms, 2), "tags": aimed.tags})
        if any("lost" not in a for a in aims):
            out[name] = aims
    return out


def load_views(event_key: str, rects: dict, frame_size, aims: dict | None = None) -> list[View]:
    """The event's solved close-up cameras for a video of `frame_size`, each as this match aims it
    (measure_aims). A view with no aim is left out: nothing says the camera still points where the
    event's solve had it."""
    from ..field import Calibration

    out = []
    if tuple(frame_size) != tuple(Calibration.load(event_key).frame_size):
        return out  # cameras are solved in full-frame pixels of the calibration's frame size
    for name, rect in (rects or {}).items():
        ref = camera3d.load_event_camera(event_key, name)
        if ref is None or not (aims or {}).get(name):
            continue
        rect = tuple(int(v) for v in rect)
        spec = camera3d.view_spec(event_key, name)
        saved, covers = spec.get("ghosts"), tuple(tuple(c) for c in spec.get("covers", ()))
        plan = []
        for aim in aims[name]:
            if aim.get("lost"):
                plan.append((aim["t"], None, None))
                continue
            cam = ref.like(aim.get("f", ref.f), np.array(aim["rvec"], float), np.array(aim["tvec"], float),
                           rms=aim.get("rms", 0.0), tags=aim.get("tags", []))
            plan.append((aim["t"], cam, None if saved is None else _ghosts_as_aimed(saved, ref, cam, rect)))
        first = next(p for p in plan if p[1] is not None)
        out.append(View(name, first[1], rect, first[2], plan if len(plan) > 1 else None, covers,
                        BUMPER_LOW if int(event_key[:4]) > 2025 else 0.0))
    return out


def _ghosts_as_aimed(saved, ref: camera3d.Camera, cam: camera3d.Camera, rect) -> list[Det]:
    """The event's empty-field boxes (full-frame px as `ref` aims) where `cam`, the same camera turned,
    shows them, in panel px. Ones turned out of the picture are dropped."""
    x, y, w, h = rect
    out = []
    for g in saved:
        c = camera3d.repoint(ref, cam, [(g[0], g[1]), (g[2], g[1]), (g[2], g[3]), (g[0], g[3])]) - (x, y)
        x0, y0, x1, y1 = c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()
        if x1 > 0 and y1 > 0 and x0 < w and y0 < h:
            out.append(Det(float(x0), float(y0), float(x1), float(y1), 0.0, ""))
    return out


def same_robot(p, q, cam_centre, rng: float, hidden: bool = False) -> bool:
    """Is close-up sighting p (at range rng from its camera) the robot another camera puts at q? hidden: its
    feet were not in the picture (placed `by_width`)."""
    u = (np.asarray(p, float) - cam_centre[:2]) / max(rng, 1e-6)
    d = np.asarray(q, float) - np.asarray(p, float)
    along = float(d @ u)
    across = float(abs(d[0] * u[1] - d[1] * u[0]))
    if hidden:
        return across <= SAME_HIDDEN[0] and abs(along) <= SAME_HIDDEN[1]
    return across <= SAME_ACROSS and abs(along) <= SAME_ALONG + range_slack(rng)


def _twins(found: list[Det], wide: list[Det], wide_xy) -> dict[int, Det]:
    """{id of a close-up box: the wide shot's box of the same robot}. A wide box is one robot, so of the robots
    one close-up shows near it only the nearest is that one: another is a robot the wide shot missed."""
    pairs = sorted(((float(np.hypot(*(np.asarray(d.field, float) - q))), i, j)
                    for i, d in enumerate(found) for j, (w, q) in enumerate(zip(wide, wide_xy))
                    if (not w.alliance or not d.alliance or w.alliance == d.alliance)
                    and same_robot(d.field, q, d.cam_centre, d.range, d.feet_hidden)))
    out: dict[int, Det] = {}
    taken: dict[tuple, Det] = {}  # (close-up, wide box) -> the close-up's box of it
    for _dist, i, j in pairs:
        d = found[i]
        if id(d) in out:
            continue
        other = taken.setdefault((d.view, j), d)
        if other is d or np.hypot(*(np.asarray(d.field, float) - other.field)) < TWO_ROBOTS:
            out[id(d)] = wide[j]
    return out


def closeup_sightings(views: list[View], dets: dict[str, list[Det]], wide: list[Det], wide_xy, wide_centre=None,
                      maps: dict | None = None):
    """Close-up detections the wide shot has no box for, as Dets with .field, .view and .range set.

    dets: {view name: boxes in full-frame px}. wide / wide_xy: the wide shot's boxes and their field
    points. maps: {view name: fusion.SolvedView} for an event whose wide shot's floor map is not the true
    field; a sighting is then put where that map would have it, beside its own robot's wide boxes.
    A close-up box of a robot the wide shot also boxed is dropped (the wide box places it better)
    after lending that box its confidence: two cameras agreeing is a robot. Of two close-ups showing one
    robot the nearer is kept.
    """
    found = []
    for v in views:
        for d in dets.get(v.name, []):
            got = v.robot(d, wide_centre)
            if got is not None and v.name in (maps or {}):
                on_map = maps[v.name].on_wide_map(got[0])
                got = None if on_map is None else (np.array(on_map), got[1])
            if got is None:
                continue
            d.field, d.range, d.view, d.cam_centre = got[0], got[1], v.name, v.cam.centre
            d.feet_hidden = v.feet_hidden(d)
            found.append(d)
    found.sort(key=lambda d: d.range)
    out: list[Det] = []
    twins = _twins(found, wide, wide_xy)
    for d in found:
        twin = twins.get(id(d))
        if twin is not None:
            twin.conf = max(twin.conf, d.conf)
            continue
        if any(o.view != d.view and (o.alliance == d.alliance) and same_robot(d.field, o.field, d.cam_centre, d.range, d.feet_hidden)
               for o in out):
            continue
        out.append(d)
    return out


def detect_panes(detector, panes: list, sizes=SIZES, conf: float = CONF, by_shape: bool = False) -> list[list[Det]]:
    """Robots in each close-up panel (panel pixels), from every size the panel is looked at.

    by_shape: panels of different shapes go in separately. Together, each is padded to a full square first (two views
    ten pixels apart in width: 640 x 640 for a picture of 640 x 256), and most of the work goes into the padding."""
    if by_shape and len(shapes := list(dict.fromkeys(p.shape for p in panes))) > 1:
        out: list = [None] * len(panes)
        for shape in shapes:
            at = [i for i, p in enumerate(panes) if p.shape == shape]
            for i, found in zip(at, detect_panes(detector, [panes[i] for i in at], sizes, conf)):
                out[i] = found
        return out
    per_size = [detector(panes, conf=conf, imgsz=size) for size in sizes]
    return [nms_merge([d for found in per_size for d in found[i]]) for i in range(len(panes))]


def empty_field_boxes(detector, panes: list, sizes=SIZES) -> list[Det]:
    """Boxes (panel px) the detector draws on a close-up of the field with no robots on it.

    A close-up shows the bumps beside a HUB, the HUB's lit top and signs behind the far wall large, and in
    alliance colours: the detector boxes them, faintly but all match. Standing still does not tell them
    from a robot (a robot can park in front of a close-up camera for half a match). But the median of
    frames from several matches is the field alone, so whatever is boxed there is furniture.
    `panes`: the same panel from frames of different matches. They are also split three ways, since a
    faint box comes and goes with the FUEL lying about."""
    if len(panes) < 3:
        return []
    groups = [panes] + ([panes[k::3] for k in range(3)] if len(panes) >= 9 else [])
    medians = [np.ascontiguousarray(np.median(np.array(g), axis=0).astype(np.uint8)) for g in groups]
    return nms_merge([d for found in detect_panes(detector, medians, sizes, GHOST_CONF) for d in found])


def match_ghosts(detector, frames, views: list[View], sizes=SIZES) -> dict[str, list[Det]]:
    """{view: empty-field boxes (panel px)} from one match's own frames, for an event whose close-ups were
    solved without them (calibrate_camera3d.py stores the event's). One match cannot show the field
    without its robots where one parked, so only what is boxed in each third of the match counts."""
    frames = list(frames)
    out: dict[str, list[Det]] = {v.name: [] for v in views}
    if len(frames) < 9:
        return out
    k = len(frames) // 3
    for v in views:
        x, y, w, h = v.rect
        panes = [np.ascontiguousarray(f[y: y + h, x: x + w]) for f in frames]
        parts = [empty_field_boxes(detector, panes[i * k: (i + 1) * k if i < 2 else None], sizes) for i in range(3)]
        out[v.name] = [g for g in parts[0] if all(is_ghost(g, part) for part in parts[1:])]
    return out


def still_boxes(detect, images: list) -> list[Det]:
    """What `detect(image)` boxes in a picture all match long: `images` are the same view at times spread
    over a match, and a box counts when it is found in the median of each third of them (moving robots
    and FUEL average out; a robot parked for part of the match is in one third, not all). In the wide shot
    these are a HUB's lit top, a BUMP, a sign: never a robot, however the detector scores them."""
    if len(images) < 9:
        return []
    k = len(images) // 3
    parts = [detect(np.ascontiguousarray(np.median(np.array(images[i * k: (i + 1) * k if i < 2 else None]), axis=0).astype(np.uint8)))
             for i in range(3)]
    return [g for g in parts[0] if all(is_ghost(g, part) for part in parts[1:])]


def is_ghost(d: Det, ghosts) -> bool:
    return any(iou(d, g) >= GHOST_IOU for g in ghosts)


class Closeups:
    """A match's close-up cameras: finds the robots in each and hands the tracker the ones the wide shot
    has no box for. Built once per match; `detect` on every tracked frame, then `sightings`."""

    def __init__(self, views: list[View], detector, wide_centre=None, expected_frames: int = 0, frames=(), maps=None):
        self.views = views
        self.maps = maps or {}
        # one model at one scale: a panel is small already
        self.detector = getattr(detector, "detector", None) or getattr(detector, "detectors", [detector])[0]
        # an engine's size is fixed
        self.sizes = (None,) if str(self.detector.weights).endswith(".engine") else SIZES
        self.wide_centre = wide_centre
        self.by_shape = False  # see detect_panes: 2025 matches are looked at as they always were
        # a HUB's lit top or a banner that passes for a robot sits still all match
        self.static = {v.name: StaticSuppressor(expected_frames=expected_frames) for v in views}
        self.dets: dict[str, list[Det]] = {}
        self.used = 0
        # an event solved without its empty-field boxes: this match's own, for a camera that held still
        self.own_ghosts = {} if any(v.ghosts is not None or v.plan for v in views) else \
            match_ghosts(self.detector, frames, views, self.sizes)

    def own_detector(self) -> bool:
        """Give the panels their own copy of the model, so they can be looked at in a thread while the
        wide shot is looked at in another (one model cannot be shared between threads). False when the
        detector is of a kind that cannot be copied: the caller then keeps to one thread."""
        from .detect import RobotDetector

        if not isinstance(self.detector, RobotDetector):
            return False
        self.detector = RobotDetector(self.detector.weights, conf=self.detector.conf, imgsz=self.detector.imgsz)
        return True

    def detect(self, frame: np.ndarray, t: float = 0.0) -> tuple:
        """Find the robots in each panel of `frame`. Returns what was seen, for `sightings`: the caller
        that looks at the next frame before the tracker has used this one passes it back in."""
        return self.detect_many([(frame, t)])[0]

    def detect_many(self, frames: list) -> list[tuple]:
        """`detect` for several (frame, t) in time order, the panels of all of them looked at together."""
        panes, live, aimed = [], [], []
        for k, (frame, t) in enumerate(frames):
            for v in self.views:
                v.at(t)
            # the cameras as they were aimed for this frame (`at` re-aims them for the next)
            aimed.append([replace(v) for v in self.views])
            for v in aimed[-1]:
                if v.cam is not None:
                    x, y, w, h = v.rect
                    panes.append(np.ascontiguousarray(frame[y: y + h, x: x + w]))
                    live.append((k, v))
        found = detect_panes(self.detector, panes, self.sizes, by_shape=self.by_shape) if panes else []
        seen = [{} for _ in frames]
        for (k, v), pane, dets in zip(live, panes, found):
            ghosts = v.ghosts if v.ghosts is not None else self.own_ghosts.get(v.name) or ()
            keep = []
            for d in dets:
                col, frac = alliance_from_pixels(pane, d)
                if col and frac >= COLOUR:
                    d.alliance = col
                if not d.alliance or is_ghost(d, ghosts):
                    continue
                d.x0 += v.rect[0]; d.x1 += v.rect[0]; d.y0 += v.rect[1]; d.y1 += v.rect[1]
                keep.append(d)
            seen[k][v.name] = self.static[v.name](keep)
        out = list(zip(aimed, seen))
        if out:
            self.seen, self.dets = out[-1], out[-1][1]
        return out

    def sightings(self, wide: list[Det], wide_xy, seen: tuple | None = None) -> list[Det]:
        """`seen`: what `detect` returned for the frame (default: the last frame looked at)."""
        views, dets = seen if seen is not None else (self.views, self.dets)
        out = closeup_sightings(views, dets, wide, wide_xy, self.wide_centre, self.maps)
        self.used += len(out)
        return out


def match_closeups(event_key: str, rects: dict | None, frame_size, samples, detector, year: int,
                   expected_frames: int = 0, cache=None, grab=None, maps: dict | None = None) -> Closeups | None:
    """The close-up cameras for one match, or None when the event has none solved or none can be found
    in this video. samples: [(video t, frame)] from across the match, to see where each camera points
    and whether it was moved part-way (tags don't move, cameras do); `grab(t)` fetches another frame.
    cache: a json path that keeps the measured aims. maps: see closeup_sightings."""
    import json

    if not rects or not any(camera3d.load_event_camera(event_key, n) for n in rects):
        return None
    # aims are of the event's cameras as solved now: a re-solved event measures again
    solved = {n: [round(float(v), 3) for v in (c.f, c.div or c.k1, *c.centre)] for n in rects
              if (c := camera3d.load_event_camera(event_key, n)) is not None}
    saved = json.loads(cache.read_text()) if cache is not None and cache.exists() else {}
    aims = saved.get("aims") if saved.get("cameras") == solved else None
    if aims is None:
        aims = measure_aims(event_key, rects, samples, year, grab)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"cameras": solved, "aims": aims}))
    views = load_views(event_key, rects, frame_size, aims)
    if not views:
        return None
    wide = camera3d.load_event_camera(event_key)
    out = Closeups(views, detector, None if wide is None else wide.centre, expected_frames, [f for _, f in samples], maps)
    out.aims = aims
    out.by_shape = year > 2025
    return out
