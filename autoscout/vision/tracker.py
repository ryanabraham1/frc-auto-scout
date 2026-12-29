"""Team-labelled robot tracker.

An FRC match has exactly three robots per alliance, but a greedy online tracker swaps two robots
whenever they meet (same alliance robots often look alike to a colour histogram), and one swap
smears a robot's stats onto a teammate for the rest of the match. Since a whole match is
processed at once, tracking is done offline in two stages:

  1. while the video plays: link detections into short, *pure* tracklets in field coordinates,
     cutting them whenever two robots get close enough to be confused, and read bumper numbers
     on each tracklet (every READ_EVERY s),
  2. at the end (`finalize`): attach close-up camera reads to tracklets, then label every tracklet
     with a team (or none, for false detections) by minimising motion discontinuity per team,
     alliance-colour mismatch and bumper-read disagreement, with no team in two places at once.

The output keeps the old shape: one track per station slot ("red0" = red's first team).
"""
from __future__ import annotations

import bisect
import itertools
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import Det
from .multicam import LOOKS_WIDE
from . import ridge

MAX_SPEED = 5.5  # m/s, generous upper bound for FRC robots


@dataclass
class Slot:
    """One station's robot: its track over the match as (t, x, y, observed, box) rows."""
    alliance: str
    index: int
    last_t: float = -1.0
    track: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.alliance}{self.index}"


READ_EVERY = 0.5  # s between bumper reads (and appearance crops) of one tracklet
COLOUR_RUN = 8  # boxes: a tracklet whose bumpers show the other colour for this long is on another robot
COLOUR_PURE = 0.6  # each side's lead of its own colour over the other: 0.6 = four boxes in five
CUT_EDGE = 3  # px: a box this near the wide shot's side edge is a robot partly out of the picture
READ_SURE = 1.0  # summed bumper read that makes a tracklet surely its team (one clear read)
APP_SIZE = 96  # px, appearance crop size
APP_MARGIN = 0.05  # similarity margin over the next team that counts as a confident match
APP_WEIGHT = 4.0  # cost scale of appearance evidence for a long tracklet
# Within-match appearance: robots whose bumper was read (or that a person labelled) show what each
# team looks like in this very match, lighting and camera included. Same-alliance robots are told
# apart this way about 6 times in 7, which motion alone can't do when they meet.
# A box that moves less than STEADY_STEP of its own width from one look to the next, with no look missing for more than
# STEADY_GAP_S seconds, stayed on one robot.
STEADY_STEP, STEADY_GAP_S = 0.35, 0.45
# How a close-up's bumper read is kept off the partner of the robot it was read on (add_calibrated_reads)
READS_JOINT, READS_STEADY = True, True
# A number read in a close-up where no tracklet stands is that robot, seen there: READS_FOUND makes it one of its own
# from two reads on, each within FOUND_GAP_S of the last.
READS_FOUND, FOUND_GAP_S = True, 0.75
MATCH_APP_MARGIN = 0.02  # similarity margin over the next teammate that counts as a confident match
MATCH_APP_WEIGHT = 8.0
NEAREST_GALLERY = os.getenv("AUTOSCOUT_NEAREST_GALLERY") == "1"
ANCHOR_BRIDGE = os.getenv("AUTOSCOUT_ANCHOR_BRIDGE") == "1"
READ_PRIORITY = os.getenv("AUTOSCOUT_READ_PRIORITY") == "1"
MATCH_APP_CAP = 30  # observations at which the evidence stops growing
MATCH_APP_TOP = 3  # a team's similarity: mean of its closest anchors
ANCHOR_COST = 10.0  # cost per unit of clear bumper read for labelling that tracklet as anyone else
NOT_ROBOT = 0  # manual label: the tracklet is not a robot (a person, a cart...)
NEAR = 0.8  # m: two robots this close can be confused, so their tracklets are cut
NEAR_PART = 1.0  # m: two that were that close have parted again
# When the two are cut: "meet" = as they come together and as they part, so the time side by side is a piece
# of its own; "never"; "every" = each frame they stay close, which leaves one-frame pieces that the labelling
# drops, so both robots vanish for as long as they stand together (A/B runs only). Bumper colours keep two
# robots of opposing alliances apart, so those are not cut.
CUT_PARTNERS = "meet"
CUT_OPPONENTS = "never"
PART_HEIGHT, PART_BOTTOM = 0.6, 0.25  # a box under this share of a robot's height, this near its bottom, is its bumpers
PART_WIDTH, PART_INSIDE = 0.6, 0.8  # a box this much narrower, standing on the same line and this much inside, is its side
LINK_GAP = 0.3  # s: longest miss a tracklet continues across
# Track-guided detection: the detector runs at a low threshold, and a detection below STRONG_CONF
# extends a robot already tracked, where its motion says it should be (half hidden behind a ramp,
# buried in a pile of pieces). On its own it starts nothing, so weak false positives elsewhere don't
# become robots. A robot the model never scores highly would then never be tracked at all (at
# 2026mttd hopper robots sat at 0.08-0.15 for a whole auto, and their shots went to whichever robot
# had a box), so weak boxes that repeat in one place with their alliance's bumper colour start one.
STRONG_CONF = 0.3
WEAK_CONF = 0.06
# A robot the detector barely makes out (hopper full of FUEL, grey and low on a BUMP, half behind a referee)
# is boxed fainter than this, or with no bumper colour to be read. Such boxes never touch live tracking;
# they are kept for `recover`, which only uses them to join two sightings of one robot.
FAINT_CONF = 0.03
CONFIRM_FRAMES = 4  # weak sightings that make a robot
CONFIRM_WINDOW = 1.2  # s without a sighting before a candidate is forgotten
CONFIRM_DIST = 0.7  # m between sightings of one candidate
LINK_SPEED = 4.0  # m/s for the online link gate (MAX_SPEED stays the bound for offline joins)
HIDE_NEAR = 1.0  # m from a tall element's edge: a robot that vanishes this close is behind it
HIDE_HEIGHT = 1.2  # m: elements at least this tall can hide a robot from the wide shot
HIDE_MIN_GAP = 0.6  # s: shorter gaps are detector misses, not occlusion
TRAVEL_SPEED = 2.5  # m/s, typical robot speed when crossing a gap
CLOSEUP_MARGIN = 0.3  # m outside the field a close-up camera's robot may map to
# Recovering a robot between two of its sightings (RobotTracker.recover): boxes too weak or too scattered
# to track on their own are a robot when they lead from where it was lost to where it was found again.
RECOVER_MIN = 3  # boxes that make a recovered stretch
RECOVER_LOOK = 5.0  # s: longest stretch with no box at all inside a recovered path
RECOVER_CLEAR = 0.9  # m, a robot's width: a box this close to another tracked robot is that robot's (two robots cannot stand closer)
RECOVER = True  # fill the holes in a team's sightings from leftover boxes at all
RECOVER_SPEED = None  # m/s a robot drives between two leftover boxes (None: LINK_SPEED)
RECOVER_AROUND = True  # a step across a solid element is as long as the way round it
ROBOT_HALF = 0.45  # m: half a robot with bumpers, the room it needs beside a solid element
FAINT_SIZE = (0.6, 1.6)  # a faint box must be about as big as the robot's own boxes either side of the gap
RECOVER_STEP = 0.35  # m a box may jump between frames, on top of driving
ON_INSET = 0.1  # m inside a tall element's outline the ray through a box's bottom must pass to be on it
# The largest a robot can look where its box stands: a ROBOT_EXTENT m square footprint (frame, bumpers and
# slack) up to ROBOT_TALL m high, projected by the event's 3D camera. A box more than OVERSIZE times that, in
# width or height, is not one robot: on a 2026-12-12 sim stream the detector put one low-confidence box round
# the refs, volunteers and scoring table at the near rail, its bottom on the view's edge, and the tracker gave
# it a team. On 20 real 2025casj matches 6 of 103,357 tracked boxes pass 1.25x and none 1.5x.
ROBOT_EXTENT, ROBOT_TALL, OVERSIZE = 1.2, 2.2, 1.5
# A wide-shot box's bottom edge is the robot's near bumper, not its middle: the floor point under it sits
# short of the robot, toward the camera. How far depends on the event's calibration as much as on robots:
# a floor map made from AprilTags alone leaves the whole half-robot (sim streams, 2026-12-12: 0.40 m;
# moving positions 0.4 m away from the camera cut the median error from 0.41 m to 0.13 m), while 2025casj's
# hand-placed REEF points had already absorbed most of it (0.15 m). So each event measures its own
# (scripts/fit_foot_depth.py: where robots stand when the official record says their piece landed) into
# configs/events/<event>_foot.json. FOOT_DEPTH, when set, overrides that (A/B runs).
FOOT_DEPTH: float | None = None


def foot_depth(event_key: str | None) -> float:
    """m to move a wide-shot box's floor point away from the camera to reach the robot's centre."""
    if FOOT_DEPTH is not None:
        return float(FOOT_DEPTH)
    if not event_key:
        return 0.0
    import json
    from .. import config
    p = config.EVENTS_DIR / f"{event_key}_foot.json"
    return float(json.loads(p.read_text())["foot_depth"]) if p.exists() else 0.0


def colour_change(colours: list) -> int | None:
    """Where in a tracklet's boxes ("red", "blue" or None each) the bumpers change colour for good: the first box
    of the other colour, or None. Single boxes are often misread, two robots in one box more so, so both sides
    must be long and nearly all of one colour."""
    c = np.array([1 if a == "red" else -1 if a == "blue" else 0 for a in colours])
    if min((c > 0).sum(), (c < 0).sum()) < COLOUR_RUN:
        return None
    before = np.r_[0, np.cumsum(c)]
    change = np.abs(2 * before - before[-1])  # |colour before - colour after| for a cut in front of each box
    k = int(change.argmax())
    sides = (c[:k], c[k:])
    if all((n := np.abs(x).sum()) >= COLOUR_RUN and abs(x.sum()) >= COLOUR_PURE * n for x in sides) \
            and np.sign(sides[0].sum()) != np.sign(sides[1].sum()):
        return k
    return None


def whole_feet(boxes, cal) -> list[tuple[float, float]]:
    """The floor pixel under each wide-shot box (x0, y0, x1, y1): the middle of its bottom edge. A robot half
    out of the picture shows only its inner part, whose middle is not the robot's: such a box is taken to go on
    past the picture's edge until it is as wide as a robot looks there."""
    feet = [((b[0] + b[2]) / 2, b[3]) for b in boxes]
    x0, x1 = cal.view[0] + CUT_EDGE, cal.view[0] + cal.view[2] - CUT_EDGE
    cut = [i for i, b in enumerate(boxes) if (b[0] <= x0) != (b[2] >= x1)]
    if cut:
        for i, scale in zip(cut, cal.px_per_meter_at([feet[i] for i in cut])):
            b, wide = boxes[i], LOOKS_WIDE * float(scale)
            if np.isfinite(wide) and b[2] - b[0] < wide:
                feet[i] = (b[2] - wide / 2 if b[0] <= x0 else b[0] + wide / 2, b[3])
    return feet


def deepen(points, cam, depth: float) -> np.ndarray:
    """Floor points (N x 2) moved `depth` m further from the camera, in plan."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if cam is None or not depth or not len(pts):
        return pts
    away = pts - np.asarray(cam.centre, float)[:2]
    n = np.linalg.norm(away, axis=1, keepdims=True)
    return pts + depth * away / np.maximum(n, 1e-6)


def at_event_depth(tracks: dict, event_key: str | None, had: float) -> dict:
    """Saved slot tracks ({slot: rows (t, x, y, ...)}) whose positions were made with foot depth `had`,
    moved to the event's current depth. Anything fitted to wide-shot positions (close-up homographies,
    the REEF model) must see them at the depth the tracker now uses, or the two disagree by the difference."""
    want = foot_depth(event_key)
    if abs(want - had) < 1e-9:
        return tracks
    from . import camera3d
    cam = camera3d.load_event_camera(event_key)
    if cam is None:
        return tracks
    return {k: [(r[0], *map(float, deepen([r[1:3]], cam, want - had)[0]), *r[3:]) for r in v] for k, v in tracks.items()}


SLIVER = 3.5  # a box this many times longer one way than the other is not a robot
RECOVER_SHORT = 1.0  # s: a gap this short has room for only a box or two, so one on the way is enough
_KEEP = object()


def obs_view(o) -> str | None:
    """The close-up camera an observation came from (None: the wide shot)."""
    return o[5] if len(o) > 5 else None


def range_slack_m(c) -> float:
    """Extra distance (m) a row's position may be off: something for a close-up camera's, nothing for the
    wide shot's. Rows are observations or spare boxes; the camera is their sixth field."""
    return 0.25 if len(c) > 5 and c[5] is not None else 0.0


def range_slack(d: Det, tr=None) -> float:
    """Extra distance (m) a close-up camera's position may be off (vision/multicam.py), for a box from one
    or a tracklet last seen by one."""
    from .multicam import range_slack as slack

    r = getattr(d, "range", None)
    return slack(r) if r is not None else 0.5


@dataclass
class Tracklet:
    id: int
    obs: list = field(default_factory=list)  # (t, x, y, box, alliance, view): view None = the wide shot
    reads: dict = field(default_factory=dict)  # team -> bumper evidence
    read_log: list = field(default_factory=list)  # (t, team, evidence) of each read, for splitting
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_read: float = -9.0
    team: int | None = None
    manual: int | None = None  # team a person labelled this robot as (NOT_ROBOT for a false detection)
    crops: list = field(default_factory=list, repr=False)  # robot crops for appearance (in memory only)
    thumb: np.ndarray | None = field(default=None, repr=False)  # largest view, for the labelling page
    thumb_area: int = 0
    emb: np.ndarray | None = field(default=None, repr=False)  # appearance feature (unit length)
    recovered: bool = False  # built by RobotTracker.recover from spare boxes, after labelling
    app: dict = field(default_factory=dict)  # team -> appearance evidence from the event bank
    mapp: dict = field(default_factory=dict)  # team -> appearance evidence from this match's anchors

    @property
    def t0(self):
        return self.obs[0][0]

    @property
    def t1(self):
        return self.obs[-1][0]

    @property
    def p0(self):
        return np.array(self.obs[0][1:3])

    @property
    def p1(self):
        return np.array(self.obs[-1][1:3])

    def predicted(self, t):
        return self.p1 + self.vel * min(max(t - self.t1, 0.0), 0.5)

    def _vel(self, obs) -> np.ndarray:
        if len(obs) < 2 or obs[-1][0] - obs[0][0] < 1e-3:
            return np.zeros(2)
        v = (np.array(obs[-1][1:3]) - np.array(obs[0][1:3])) / (obs[-1][0] - obs[0][0])
        sp = np.linalg.norm(v)
        return v / sp * MAX_SPEED if sp > MAX_SPEED else v

    def end_vel(self) -> np.ndarray:
        """Velocity over the last ~1 s (m/s)."""
        return self._vel([o for o in self.obs[-40:] if o[0] >= self.t1 - 1.0])

    def start_vel(self) -> np.ndarray:
        return self._vel([o for o in self.obs[:40] if o[0] <= self.t0 + 1.0])

    def alliance_frac(self, a: str) -> float:
        votes = [o[4] for o in self.obs if o[4]]
        return sum(v == a for v in votes) / len(votes) if votes else 0.5


class RobotTracker:
    def __init__(self, cal, field_model, teams: dict[str, list[int]]):
        self.cal = cal
        self.fm = field_model
        self.teams = teams
        self.all_teams = teams["red"] + teams["blue"]
        self.alliance_of = {t: a for a in ("red", "blue") for t in teams[a]}
        self.active: list[Tracklet] = []
        self.done: list[Tracklet] = []
        self.times: list[float] = []
        self._next = 0
        self.slots: dict[str, Slot] = {f"{a}{i}": Slot(a, i) for a in ("red", "blue") for i in range(3)}
        self.stats: dict = {}
        self.ridge_identity = False
        self.read_spans: dict = {}  # slot -> [[from, to], ...] video times its robot's number was read (paths.py)
        self._honor_anchors = False  # clear bumper reads carry ANCHOR_COST only during the repair pass
        self._together: set = set()  # pairs {id, id} of tracklets that came within NEAR and have not parted
        self.spare: list = []  # boxes no tracklet took: (t, x, y, box, alliance, view, conf)
        # Bumper reads are only used once the match has played (finalize), and they are the slowest part
        # of an update. Set to a workers.InOrder, each frame's reads run behind the tracker on its thread,
        # in frame order; `wait_reads` before anything looks at them. None: read inside update.
        self.reads_later = None

    # ---- stage 1: tracklets ----------------------------------------------------------------
    def _is_solid_skirt(self, d: Det) -> bool:
        """A box as wide as a solid element (a REEF) over its base: the element itself, not a robot
        (robots are narrower than a REEF)."""
        if not hasattr(self, "_solid_boxes"):
            from .element_changes import element_region
            self._solid_boxes = [r for k, e in self.fm.elements.items() if e.get("solid")
                                 if (r := element_region(self.cal, self.fm, k, height_k=0.5))]
        for bx0, by0, bx1, by1 in self._solid_boxes:
            ix = max(0.0, min(d.x1, bx1) - max(d.x0, bx0))
            iy = max(0.0, min(d.y1, by1) - max(d.y0, by0))
            if ix * iy > 0.3 * d.w * d.h and d.w > 0.85 * (bx1 - bx0):
                return True
        return False

    def _on_element(self, d: Det) -> bool:
        """Is the bottom of a wide-shot box on a tall field element instead of the floor?

        The floor map sends every pixel to the floor. A box round a HUB's lit top has its bottom edge up on
        the HUB, and the floor point behind that pixel is open carpet on the HUB's far side: a robot that
        never moves, and takes a team's name. The event's 3D camera knows better: the ray through that pixel
        runs into the HUB before it reaches the floor. Only elements the field marks `opaque` count: a REEF
        is pipes above its base, and a robot seen through them really is on the floor behind.
        (Without a 3D camera nothing is ruled out.)"""
        if not hasattr(self, "_tall"):
            from . import camera3d
            cam = camera3d.load_event_camera(self.cal.event_key) if getattr(self.cal, "event_key", None) else None
            self._tall = (cam, [(np.array(e["center"], float), e, float(e["height"])) for e in self.fm.elements.values()
                                if e.get("opaque") and e.get("height", 0.0) >= HIDE_HEIGHT]) if cam is not None and self.fm is not None else (None, [])
        cam, tall = self._tall
        if cam is None or not tall:
            return False
        k = cam.size[0] / self.cal.frame_size[0]
        c, v = cam.rays([(d.foot[0] * k, d.foot[1] * k)])
        v = v[0]
        if v[2] > -1e-6:
            return False
        for centre, e, height in tall:
            for z in np.linspace(0.3, height - 0.05, 6):
                q = (c + v * ((z - c[2]) / v[2]))[:2] - centre
                if (np.linalg.norm(q) < e["radius"] - ON_INSET) if "radius" in e else \
                        bool(np.all(np.abs(q) < np.array(e["size"], float) / 2 - ON_INSET)):
                    return True
        return False

    def _robot_sized(self, d: Det) -> bool:
        """Could this box be one robot standing where its bottom edge meets the floor? (Without a 3D
        camera every box can.)"""
        cam = self._camera3d()
        if cam is None:
            return True
        k = cam.size[0] / self.cal.frame_size[0]
        p = cam.floor([(d.foot[0] * k, d.foot[1] * k)])[0]
        if not np.isfinite(p).all():
            return True
        h = ROBOT_EXTENT / 2
        q = cam.project([[p[0] + dx, p[1] + dy, z] for dx in (-h, h) for dy in (-h, h) for z in (0.0, ROBOT_TALL)]) / k
        return d.w <= OVERSIZE * np.ptp(q[:, 0]) and d.h <= OVERSIZE * np.ptp(q[:, 1])

    def _foot_depth(self) -> float:
        if not hasattr(self, "_depth"):
            self._depth = foot_depth(getattr(self.cal, "event_key", None)) if self._camera3d() is not None else 0.0
        return self._depth

    def _camera3d(self):
        if not hasattr(self, "_cam3d"):
            from . import camera3d
            ev = getattr(self.cal, "event_key", None)
            self._cam3d = camera3d.load_event_camera(ev) if ev else None
        return self._cam3d

    def _helper_ok(self, frame: np.ndarray, d: Det, foot) -> bool:
        """A box only the helper model of an ensemble (Spy Glass) found must look like a robot on the
        field: inside the field line, not on a solid element's base (a REEF's skirt), not cut by the
        bottom of the wide shot (people at the rail), and with bumper colour of its alliance in it."""
        from .detect import alliance_from_pixels

        if not self.fm.in_field(foot, 0.0) or self.fm.inside_solid(foot, inset=-0.35):
            return False
        x, y, w, h = self.cal.view
        if d.y1 >= y + h - 4:
            return False
        al, frac = alliance_from_pixels(frame, d)
        return bool(al) and al == (d.alliance or al) and frac >= 0.7

    def update(self, t: float, frame: np.ndarray, dets: list[Det], closeups=None, faint=()) -> None:
        """dets: the wide shot's boxes. closeups(dets, field points) -> boxes only a close-up camera has
        (vision/multicam.py: Dets carrying .field and .view), asked once the wide boxes are filtered.
        faint: wide-shot boxes too faint to track, or of no readable alliance (None): kept for `recover`."""
        from .identity import read_team_numbers_many

        self.times.append(t)
        faint = drop_part_boxes(list(faint))
        for d, p in zip(faint, self.cal.to_field(whole_feet([(d.x0, d.y0, d.x1, d.y1) for d in faint], self.cal)) if faint else ()):
            if self.fm.in_field(p, getattr(self.fm, "robot_margin", 0.6)) and not self.fm.inside_solid(p) \
                    and not self._is_solid_skirt(d) and not self._on_element(d) and self._robot_sized(d):
                if self._foot_depth():
                    p = deepen([p], self._camera3d(), self._foot_depth())[0]
                self.spare.append((t, float(p[0]), float(p[1]), (round(d.x0, 1), round(d.y0, 1), round(d.x1, 1), round(d.y1, 1)),
                                   d.alliance or None, None, round(float(d.conf), 3)))
        dets = drop_part_boxes(dets)
        foot = self.cal.to_field(whole_feet([(d.x0, d.y0, d.x1, d.y1) for d in dets], self.cal)) if dets else np.zeros((0, 2))
        keep = [i for i in range(len(dets)) if self.fm.in_field(foot[i], getattr(self.fm, "robot_margin", 0.6))
                and not self.fm.inside_solid(foot[i]) and not self._is_solid_skirt(dets[i]) and not self._on_element(dets[i])
                and self._robot_sized(dets[i])
                and (getattr(dets[i], "src", 0) == 0 or self._helper_ok(frame, dets[i], foot[i]))]
        dets, foot = [dets[i] for i in keep], foot[keep] if keep else np.zeros((0, 2))
        depth = self._foot_depth()
        if depth and len(foot):
            foot = deepen(foot, self._camera3d(), depth)
        self.stats["foot_depth"] = depth
        n_wide = len(dets)
        if closeups is not None:
            more = [d for d in closeups(dets, foot)
                    if self.fm.in_field(d.field, CLOSEUP_MARGIN) and not self.fm.inside_solid(d.field)]
            if more:
                dets = dets + more
                foot = np.vstack([foot.reshape(-1, 2), [d.field for d in more]])
        # A tracklet only continues across a short miss: after longer gaps (a robot lost in a pile
        # of pieces or behind a HUB) the nearest detection is too often another robot, and one
        # such hop labels both robots' time with whichever bumper was read. The offline labelling
        # joins the pieces with motion and bumper evidence instead.
        live = [tr for tr in self.active if t - tr.t1 <= LINK_GAP]
        for tr in self.active:
            if tr not in live:
                self.done.append(tr)
        used = set()
        if live and dets:
            cost = np.full((len(live), len(dets)), 1e6)
            for i, tr in enumerate(live):
                p = tr.predicted(t)
                gate = 0.4 + LINK_SPEED * (t - tr.t1)
                bw = tr.obs[-1][3][2] - tr.obs[-1][3][0]
                for j, d in enumerate(dets):
                    dist = float(np.linalg.norm(foot[j] - p))
                    view = getattr(d, "view", None)
                    if view == obs_view(tr.obs[-1]):
                        if not 0.6 < d.w / max(bw, 1.0) < 1.7:
                            continue  # a robot's box doesn't change size abruptly between frames
                    elif dist > 0.5 * gate + range_slack(d, tr):
                        continue  # passing between cameras: only right where this robot is expected
                    weak = d.conf < STRONG_CONF
                    if weak and (dist > 0.5 * gate + 0.2 or (d.alliance and tr.alliance_frac(d.alliance) < 0.5)):
                        continue  # a weak detection only counts right where this robot is expected
                    if dist <= gate:
                        cost[i, j] = (dist + (0.4 if d.alliance and tr.alliance_frac(d.alliance) < 0.3 else 0.0)
                                      + (0.3 if weak else 0.0))
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 1e5:
                    self._add(live[i], t, dets[j], foot[j])
                    used.add(j)
        for j in range(len(dets)):
            if j not in used and dets[j].conf >= STRONG_CONF:  # weak detections never start a robot
                tr = Tracklet(self._next)
                self._next += 1
                self._add(tr, t, dets[j], foot[j])
                live.append(tr)
        # cut tracklets of robots close enough to be confused: each side starts fresh
        cut, together = self._close_pairs([tr for tr in live if tr.t1 == t], {tr.id for tr in live})
        self._confirm_weak(t, frame, dets[:n_wide], foot[:n_wide], used, live)
        taken = {(o[3], obs_view(o)) for tr in live if tr.t1 == t for o in tr.obs[-1:]}
        for j, d in enumerate(dets):
            box = (round(d.x0, 1), round(d.y0, 1), round(d.x1, 1), round(d.y1, 1))
            if (box, getattr(d, "view", None)) not in taken:
                self.spare.append((t, float(foot[j][0]), float(foot[j][1]), box, d.alliance, getattr(d, "view", None),
                                   round(float(d.conf), 3)))
        self.active = []
        for tr in live:
            if tr.id in cut and len(tr.obs) > 1:
                last = tr.obs.pop()
                self.done.append(tr)
                nt = Tracklet(self._next)
                self._next += 1
                nt.obs.append(last)
                self.active.append(nt)
                together = {frozenset(nt.id if i == tr.id else i for i in pair) for pair in together}
            else:
                self.active.append(tr)
        self._together = together
        # bumper reads (batched: every robot due for a read in this frame at once)
        due = [tr for tr in self.active if tr.obs[-1][0] == t and t - tr.last_read >= READ_EVERY
               and tr.obs[-1][3][2] - tr.obs[-1][3][0] >= 24]

        def read(boxes=[tr.obs[-1][3] for tr in due]):
            for tr, got in zip(due, read_team_numbers_many(frame, boxes, self.all_teams)):
                for team, v in got.items():
                    tr.reads[team] = tr.reads.get(team, 0.0) + v
                    tr.read_log.append((t, team, v))

        if due:
            read() if self.reads_later is None else self.reads_later(read)
        for tr in due:
            o = tr.obs[-1]
            tr.last_read = t
            x0, y0, x1, y1 = [int(v) for v in o[3]]
            crop = frame[max(0, y0): y1, max(0, x0): x1]
            if crop.size:
                tr.crops.append((t, cv2.resize(crop, (APP_SIZE, APP_SIZE))))
                if (x1 - x0) * (y1 - y0) > tr.thumb_area:
                    m = int(0.25 * (x1 - x0))
                    th = frame[max(0, y0 - m): y1 + m, max(0, x0 - m): x1 + m]
                    tr.thumb = cv2.resize(th, (max(1, int(th.shape[1] * 160 / th.shape[0])), 160))
                    tr.thumb_area = (x1 - x0) * (y1 - y0)

    def _close_pairs(self, seen: list[Tracklet], live: set) -> tuple[set, set]:
        """(ids of tracklets to cut now, pairs of ids that are side by side) for the tracklets seen this
        frame; `live`: the ids of every tracklet still being followed."""
        ids = {tr.id for tr in seen}
        # a pair with a robot unseen this frame stays as it was until that one is seen again or lost
        together = {p for p in self._together if p <= live and not p <= ids}
        # its partner lost while they stood together: the one box left may be either robot
        cut = {i for p in self._together if not p <= live for i in p & live}
        for a, b in itertools.combinations(seen, 2):
            pair = frozenset((a.id, b.id))
            was = pair in self._together
            if float(np.linalg.norm(a.p1 - b.p1)) >= (NEAR_PART if was else NEAR):
                if was:
                    cut |= pair
                continue
            sure = max(a.alliance_frac("red") * b.alliance_frac("blue"), a.alliance_frac("blue") * b.alliance_frac("red"))
            when = CUT_OPPONENTS if sure > 0.8 else CUT_PARTNERS
            if when == "every":
                cut |= pair
            elif when == "meet":
                together.add(pair)
                if not was:
                    cut |= pair
        return cut, together

    def wait_reads(self) -> None:
        """Until every bumper read handed to `reads_later` is in its tracklet."""
        if self.reads_later is not None:
            self.reads_later.wait()

    def _confirm_weak(self, t, frame, dets, foot, used, live) -> None:
        """Start a robot from weak boxes that keep agreeing with each other."""
        self.candidates = [c for c in getattr(self, "candidates", []) if t - c[-1][0] <= CONFIRM_WINDOW]
        for j, d in enumerate(dets):
            if j in used or d.conf >= STRONG_CONF:
                continue
            if any(np.linalg.norm(foot[j] - tr.p1) < NEAR for tr in live):
                continue  # a piece of a robot already tracked, or a robot about to be cut from it
            if not self._helper_ok(frame, d, foot[j]):
                continue
            near = [c for c in self.candidates if c[-1][1].alliance == d.alliance
                    and np.linalg.norm(c[-1][2] - foot[j]) <= CONFIRM_DIST]
            if not near:
                self.candidates.append([(t, d, foot[j])])
                continue
            seen = min(near, key=lambda c: np.linalg.norm(c[-1][2] - foot[j]))
            seen.append((t, d, foot[j]))
            if len(seen) >= CONFIRM_FRAMES:
                tr = Tracklet(self._next)
                self._next += 1
                for when, box, spot in seen:
                    self._add(tr, when, box, spot)
                live.append(tr)
                self.candidates.remove(seen)

    def _add(self, tr: Tracklet, t, d: Det, p):
        if tr.obs:
            dt = max(t - tr.t1, 1e-3)
            v = (np.asarray(p) - tr.p1) / dt
            sp = np.linalg.norm(v)
            if sp > MAX_SPEED:
                v = v / sp * MAX_SPEED
            tr.vel = 0.6 * tr.vel + 0.4 * v
        tr.obs.append((t, float(p[0]), float(p[1]),
                       (round(d.x0, 1), round(d.y0, 1), round(d.x1, 1), round(d.y1, 1)), d.alliance,
                       getattr(d, "view", None)))

    def live_boxes(self, t: float):
        """(tracklet id, alliance, box) seen at t, for the debug video."""
        out = []
        for tr in self.active:
            o = tr.obs[-1]
            if t - o[0] < 0.5 and obs_view(o) is None:
                out.append((tr.id, o[4] or "", o[3]))
        return out

    # ---- stage 2: labelling -------------------------------------------------------------------
    def add_calibrated_reads(self, aux_boxes, cams: dict, max_dist: float = 1.6, margin: float = 0.8,
                             weight: float = 1.2) -> int:
        """Bumper reads in calibrated close-up cameras (vision/fusion.py) are reads of the tracklet standing
        at that field point, like a wide-shot bumper read: they label the tracklet, and a tracklet that
        jumped between two robots carries reads of both, so split_conflicts cuts it. Returns reads used.

        The robot that was read is often the one the wide shot has lost (people stand in front of it), and
        then the nearest tracklet is its partner's. Two things keep the read off the partner: the partner's
        own box in the same close-up, which fits that tracklet better, and the partner's own bumper, read in
        the wide shot before and after while its box never left it (`_steady_as`). What is
        left over is no less a robot: its number and its place are known, so it gets a tracklet from the
        close-up (`_found`)."""
        if getattr(self, "calibrated_reads", False):
            return 0  # already in these tracklets' reads (saved tracklets re-labelled)
        free: list = []
        found = self._calibrated_reads(aux_boxes, cams, max_dist, margin, joint=READS_JOINT, free=free)
        direct = {tr.id: sorted((t, team) for t, team, v in tr.read_log if v >= 1.0) for tr, *_ in found}
        n = vetoed = 0
        for tr, t, team, conf, sight in found:
            if READS_STEADY and self._steady_as(tr, direct[tr.id], t) not in (None, team):
                vetoed += 1
                free.append(sight)
                continue
            v = weight * conf
            tr.reads[team] = tr.reads.get(team, 0.0) + v
            tr.read_log.append((t, team, v))
            n += 1
        self.calibrated_reads = self.partners_apart = True
        self.stats["calibrated_closeup_reads"] = n
        self.stats["calibrated_reads_vetoed"] = vetoed
        self.stats["found_by_closeup"] = self._found(free, weight) if READS_FOUND else 0
        return n

    def _found(self, free: list, weight: float) -> int:
        """Tracklets for robots only a close-up saw, from the reads no tracklet took: [(t, view, team, conf,
        field point, box)]. Not where the team's own bumper is read in the wide shot at that time: then the
        close-up has it in the wrong place. Returns the sightings used."""
        named = {}
        for tr in self.done + self.active:
            teams = {team for _t, team, v in tr.read_log if v >= 1.0}
            if len(teams) == 1:
                named.setdefault(teams.pop(), []).append(tr)
        runs: dict = {}
        for t, view, team, conf, p, box in sorted(free, key=lambda r: r[0]):
            if any(tr.t0 - 0.1 <= t <= tr.t1 + 0.1 for tr in named.get(team, [])) or not self.fm.in_field(p, CLOSEUP_MARGIN) \
                    or self.fm.inside_solid(p):
                continue
            run = runs.setdefault((team, view), [[]])
            if run[-1] and (t - run[-1][-1][0] > FOUND_GAP_S or np.hypot(p[0] - run[-1][-1][1][0], p[1] - run[-1][-1][1][1])
                            > 0.6 + MAX_SPEED * (t - run[-1][-1][0])):
                run.append([])
            run[-1].append((t, p, box, conf))
        n = 0
        for (team, view), rs in runs.items():
            for run in rs:
                if len(run) < 2:
                    continue
                ts, xs, ys = [r[0] for r in run], [r[1][0] for r in run], [r[1][1] for r in run]
                # at the wide shot's own times (close-ups are read less often): only then does it count as seen
                at = self.times[bisect.bisect_left(self.times, ts[0] - 1e-6): bisect.bisect_right(self.times, ts[-1] + 1e-6)]
                if not at:
                    continue
                tr = Tracklet(self._next)
                self._next += 1
                a = self.alliance_of[team]
                tr.obs = [(t, float(x), float(y), tuple(round(float(v), 1) for v in min(run, key=lambda r: abs(r[0] - t))[2]), a, view)
                          for t, x, y in zip(at, np.interp(at, ts, xs), np.interp(at, ts, ys))]
                tr.read_log = [(t, team, weight * conf) for t, _p, _b, conf in run]
                tr.reads = {team: sum(v for _t, _team, v in tr.read_log)}
                self.done.append(tr)
                n += len(run)
        return n

    def _calibrated_reads(self, aux_boxes, cams: dict, max_dist: float, margin: float, joint: bool = True,
                          free: list | None = None) -> list:
        """[(tracklet, t, team, conf, sighting)] of the close-up bumper reads that point at one tracklet. joint:
        a read does not go to a tracklet that another robot of the same close-up picture stands nearer to.
        free: gets the sightings (t, view, team, conf, field point, box) with no tracklet of their own near."""
        from .fusion import place

        trs = self.done + self.active
        pictures: dict = {}
        for row in aux_boxes:
            if row[1] in cams and (row[7] is not None or joint):
                pictures.setdefault((row[0], row[1]), []).append(row)
        out = []
        for (t, view), rows in pictures.items():
            if not any(self.alliance_of.get(r[7]) for r in rows):
                continue
            near = []
            for tr in trs:
                if tr.t0 - 0.3 <= t <= tr.t1 + 0.3:
                    o = min(tr.obs, key=lambda o: abs(o[0] - t))
                    if abs(o[0] - t) <= 0.4:
                        near.append((o[1], o[2], tr))
            spots = [place(cams[view], r[2:6]) for r in rows]
            for r, p in zip(rows, spots):
                team, a = r[7], self.alliance_of.get(r[7])
                if a is None or p is None:
                    continue
                cand = sorted(((float(np.hypot(x - p[0], y - p[1])), tr) for x, y, tr in near
                               if tr.alliance_frac(a) >= 0.5), key=lambda c: c[0])
                sight = (t, view, team, r[8], p, r[2:6])
                if not cand or cand[0][0] > max_dist:
                    if free is not None:
                        free.append(sight)
                    continue
                if len(cand) > 1 and cand[1][0] - cand[0][0] < margin:
                    continue
                d, tr = cand[0]
                if joint:
                    x, y = next((x, y) for x, y, o in near if o is tr)
                    if any(q is not None and other is not r and other[7] != team
                           and self.alliance_of.get(other[7], other[6]) == a and np.hypot(x - q[0], y - q[1]) < d
                           for other, q in zip(rows, spots)):
                        if free is not None:
                            free.append(sight)
                        continue
                out.append((tr, t, team, r[8], sight))
        return out

    @staticmethod
    def _steady_as(tr: Tracklet, direct: list, t: float) -> int | None:
        """The team tracklet `tr` surely is at time t: its own bumper read the same before and after t (direct:
        sorted [(t, team)] of its wide-shot reads), and between those reads its box never jumped nor went
        missing, so it cannot have been on another robot meanwhile. None when that is not so."""
        k = bisect.bisect_right(direct, (t, float("inf")))
        if not 0 < k < len(direct) or direct[k - 1][1] != direct[k][1]:
            return None
        ta, tb = direct[k - 1][0], direct[k][0]
        run = [o for o in tr.obs if ta - 0.05 <= o[0] <= tb + 0.05]
        for p, q in zip(run, run[1:]):
            w = max(p[3][2] - p[3][0], 1.0)
            if q[0] - p[0] > STEADY_GAP_S or np.hypot(q[3][0] + q[3][2] - p[3][0] - p[3][2],
                                                       2 * (q[3][3] - p[3][3])) / 2 > STEADY_STEP * w:
                return None
        return direct[k][1]

    def rejoin(self, aux_boxes, cams: dict) -> int:
        """Saved tracklets whose close-up reads were given out before partners were told apart: put the pieces
        that split_conflicts cut back together and take the close-up reads out again, so add_calibrated_reads
        can hand them out afresh. Saved tracklets keep each piece's reads as sums, so what is left of a piece
        after the close-up reads are the wide shot's, spread over the piece. Returns the joins made."""
        self._drop_recovered()
        trs = sorted(self.done + self.active, key=lambda x: x.t0)
        joins, owner = 0, {}
        pieces = [(x.id, [o[0] for o in x.obs], dict(x.reads), x.emb) for x in trs]
        whole: list[Tracklet] = []
        for x in trs:
            into = [y for y in whole if 0 < x.t0 - y.t1 <= STEADY_GAP_S and _iou(y.obs[-1][3], x.obs[0][3]) >= 0.7
                    and y.obs[-1][4] == x.obs[0][4]]
            if len(into) == 1:
                y = into[0]
                y.obs = y.obs + x.obs
                if len(x.obs) > owner[y.id][1]:
                    y.emb = x.emb if x.emb is not None else y.emb
                    owner[y.id][1] = len(x.obs)
                owner[y.id][0].append(x.id)
                joins += 1
            else:
                whole.append(x)
                owner[x.id] = [[x.id], len(x.obs)]
        self.done, self.active = whole, []
        given = {}
        for tr, t, team, conf, _s in self._calibrated_reads(aux_boxes, cams, 1.6, 0.8, joint=False):
            given.setdefault(tr.id, []).append((t, team, 1.2 * conf))
        info = {i: (ts, reads) for i, ts, reads, _e in pieces}
        for tr in whole:
            tr.read_log = []
            for i in owner[tr.id][0]:
                ts, reads = info[i]
                for team, v in reads.items():
                    left = v - sum(w for t, tm, w in given.get(tr.id, []) if tm == team and ts[0] - 0.3 <= t <= ts[-1] + 0.3)
                    k = int(round(left / 1.5))
                    tr.read_log += [(ts[int((j + 0.5) * len(ts) / k)], team, left / k) for j in range(k)]
            tr.read_log.sort()
            tr.reads = {}
            for _t, team, v in tr.read_log:
                tr.reads[team] = tr.reads.get(team, 0.0) + v
        self.calibrated_reads = False
        return joins

    def add_closeup_reads(self, aux_reads, dist_to_element, max_dist: float = 3.0) -> None:
        """A team read in a close-up of a field element is the robot of its alliance nearest that
        element at that moment (a defender is read in the opponent's close-up the same way)."""
        trs = self.done + self.active
        n = 0
        for t, view, team, conf in aux_reads:
            a = self.alliance_of.get(team)
            if a is None:
                continue
            cand = []
            for tr in trs:
                if tr.t0 - 0.3 <= t <= tr.t1 + 0.3 and tr.alliance_frac(a) >= 0.5:
                    o = min(tr.obs, key=lambda o: abs(o[0] - t))
                    d = dist_to_element((o[1], o[2]), view)
                    if d is not None:
                        cand.append((d, tr))
            cand.sort(key=lambda x: x[0])
            if not cand or cand[0][0] > max_dist:
                continue
            margin = cand[1][0] - cand[0][0] if len(cand) > 1 else max_dist
            if margin < 0.5:
                continue
            cand[0][1].reads[team] = cand[0][1].reads.get(team, 0.0) + 0.8 * conf * min(1.0, margin / 2)
            n += 1
        self.stats["closeup_reads_used"] = n

    def _unary(self, tr: Tracklet, team: int | None) -> float:
        key = (tr.id, team)
        c = self._uc.get(key)
        if c is None:
            c = self._uc[key] = self._unary_raw(tr, team)
        return c

    def _link(self, a: Tracklet, b: Tracklet) -> float:
        key = (a.id, b.id)
        c = self._lc.get(key)
        if c is None:
            c = self._lc[key] = self._link_raw(a, b)
        return c

    def _unary_raw(self, tr: Tracklet, team: int | None) -> float:
        n = len(tr.obs)
        if tr.manual is not None:  # a person said who this is
            return 0.0 if team == (None if tr.manual == NOT_ROBOT else tr.manual) else 1000.0
        if team is None:
            return 0.6 * n + 2.0 * sum(tr.reads.values())  # nearly every in-field detection is a robot
        a = self.alliance_of[team]
        c = 1.5 * n * max(0.0, 0.5 - tr.alliance_frac(a)) * 2  # wrong bumper colour
        c -= 3.0 * tr.reads.get(team, 0.0)
        c += 1.5 * sum(v for k, v in tr.reads.items() if k != team)  # it read as someone else
        anchor = self._unanimous_team(tr) if self._honor_anchors else None
        if anchor is not None and anchor != team:  # a clear bumper read outweighs a smooth trajectory
            c += ANCHOR_COST * tr.reads[anchor]
        c -= APP_WEIGHT * min(n, 30) / 30 * tr.app.get(team, 0.0)  # looks like that team's robot
        weight = MATCH_APP_WEIGHT * (2 if NEAREST_GALLERY and not tr.reads else 1)
        if self.ridge_identity:
            weight = ridge.WEIGHT
        elif READ_PRIORITY and self._unanimous_team(tr) is not None:
            weight = 0.0
        c -= weight * min(n, MATCH_APP_CAP) / 30 * tr.mapp.get(team, 0.0)
        if ANCHOR_BRIDGE and getattr(self, '_bridge_votes', {}).get(tr.id) == team:
            c -= 6.0
        return c

    @staticmethod
    def _link_raw(a: Tracklet, b: Tracklet) -> float:
        """Cost of b being the same robot as a, later: both are extrapolated with their own velocity
        toward the middle of the gap (so two robots crossing are not swapped), and the mismatch is
        compared with how much a robot can change course in that time."""
        gap = max(b.t0 - a.t1, 0.0)
        dist = float(np.linalg.norm(b.p0 - a.p1))
        reach = 0.6 + MAX_SPEED * min(gap, 8.0)
        if dist > reach:
            return 6.0 + 0.5 * dist  # impossible jump: tracklet ends can be impure, so evidence can still win
        h = min(gap / 2, 1.0)
        va, vb = a.end_vel(), b.start_vel()
        d = float(np.linalg.norm((a.p1 + va * h) - (b.p0 - vb * h)))
        dv = float(np.linalg.norm(va - vb))  # an abrupt reversal is less likely than carrying on
        return (min(3.0 * (d / (0.4 + 1.5 * gap)) ** 2, 25.0) + min((dv / (1.0 + 2.0 * gap)) ** 2, 5.0)
                + 0.05 * min(gap, 20.0))

    def _birth(self, tr: Tracklet) -> float:
        """Robots are on the field from the start: a team first seen late is unlikely."""
        t_start = self.times[0] if self.times else 0.0
        return 0.3 * min(max(tr.t0 - t_start, 0.0), 20.0)

    def _chain_cost(self, chain: list[Tracklet]) -> float:
        if not chain:
            return 0.0
        return self._birth(chain[0]) + sum(self._link(a, b) for a, b in zip(chain, chain[1:]))

    def _fits(self, chain: list[Tracklet], tr: Tracklet) -> bool:
        return all(o is tr or not _overlap(o, tr) for o in chain)

    def label(self, iters: int = 6) -> None:
        """Label every tracklet with a team (or none). Local search from one start often settles in a
        labelling a few swaps from the best, so it starts from several (time order, evidence first,
        longest first) and keeps the cheapest."""
        self._uc, self._lc = {}, {}  # unary / link cost caches (tracklets don't change while labelling)
        trs = sorted([t for t in self.done + self.active if len(t.obs) >= 2], key=lambda t: t.t0)
        if ANCHOR_BRIDGE:
            from .anchor_bridge import bridge_votes

            self._bridge_votes = bridge_votes(trs, self.teams, self._anchor_team, self._link, MAX_SPEED)
            self.stats['anchor_bridge_votes'] = len(self._bridge_votes)

        def evidence(t):
            a = self._anchor_team(t)
            return (a is None, -(t.reads.get(a, 0.0) if a is not None else 0.0), -len(t.obs))

        best, best_c, best_swaps = None, float("inf"), 0
        for order in (trs, sorted(trs, key=evidence), sorted(trs, key=lambda t: -len(t.obs))):
            chains = self._greedy(order)
            self._local_search(trs, chains, iters)
            self._swap_suffixes(chains)
            c = self._total(trs, chains)
            if c < best_c - 1e-9:
                best, best_c, best_swaps = {k: list(v) for k, v in chains.items()}, c, self.stats["identity_swaps"]
        chains = best
        self._repair_anchors(chains)
        for tr in trs:
            tr.team = None
        for team, chain in chains.items():
            for x in chain:
                x.team = team
        self.chains = chains
        n_read = {team: sum(1 for x in chains[team] if x.reads.get(team, 0) > 0) for team in chains}
        self.stats.update(tracklets=len(trs), dropped=sum(t.team is None for t in trs), anchored=n_read,
                          identity_swaps=best_swaps, label_cost=round(best_c, 2))

    def _unanimous_team(self, tr: Tracklet) -> int | None:
        """A clear read with no dissent. Any other read means the box held two robots, or a close-up
        named a neighbour by proximity, so it is not strong enough to override the labelling."""
        return self._anchor_team(tr) if len(tr.reads) == 1 else None

    def _broken_anchors(self, team: int, chain: list[Tracklet]) -> float:
        """Unanimous bumper read, summed, on tracklets of this chain that read as another team."""
        anchors = ((x, self._unanimous_team(x)) for x in chain)
        return sum(x.reads[a] for x, a in anchors if a is not None and a != team)

    def _repair_anchors(self, chains: dict) -> None:
        """Exchange stretches of two chains where that honours a clear bumper read the labelling broke.
        Motion links can outweigh a read, but re-solving everything with heavier reads disturbs correct
        labels elsewhere, so only exchanges that fix a broken read are allowed."""
        swaps = self.stats.get("identity_swaps", 0)
        self._honor_anchors, self._uc = True, {}
        self._swap_suffixes(chains, repair=True)
        self.stats["anchor_repairs"] = self.stats["identity_swaps"]
        self.stats["identity_swaps"] = swaps
        self._honor_anchors, self._uc = False, {}

    def repair_saved(self) -> None:
        """Apply the anchor repair to already labelled tracklets, then rewrite the slot tracks."""
        self._uc, self._lc = {}, {}
        self._drop_recovered()
        self.add_match_appearance()
        chains = {team: [] for team in self.all_teams}
        for x in sorted(self.done + self.active, key=lambda t: t.t0):
            if x.team in chains:
                chains[x.team].append(x)
        self._repair_anchors(chains)
        self.chains = chains
        self.recover()
        self._write_slots()

    def _total(self, trs: list[Tracklet], chains: dict) -> float:
        on = {x.id for chain in chains.values() for x in chain}
        return (sum(self._chain_cost(chain) + sum(self._unary(x, team) for x in chain) for team, chain in chains.items())
                + sum(self._unary(t, None) for t in trs if t.id not in on))

    def _greedy(self, order: list[Tracklet]) -> dict[int, list[Tracklet]]:
        """Insert tracklets one by one (in `order`) into the team whose chain they extend most cheaply."""
        chains: dict[int, list[Tracklet]] = {team: [] for team in self.all_teams}
        for tr in order:
            best, best_c, best_i = None, self._unary(tr, None), 0
            for team in self.all_teams:
                ch = chains[team]
                if not self._fits(ch, tr):
                    continue
                i = bisect.bisect_left([x.t0 for x in ch], tr.t0)
                prev, nxt = (ch[i - 1] if i else None), (ch[i] if i < len(ch) else None)
                c = self._unary(tr, team) + (self._link(prev, tr) if prev else self._birth(tr))
                if nxt is not None:  # tr goes between prev and nxt (or becomes the chain's first)
                    c += self._link(tr, nxt) - (self._link(prev, nxt) if prev else self._birth(nxt))
                if c < best_c:
                    best, best_c, best_i = team, c, i
            tr.team = best
            if best is not None:
                chains[best].insert(best_i, tr)
        return chains

    def _local_search(self, trs: list[Tracklet], chains: dict, iters: int) -> None:
        """Move a tracklet to another team (or none), or swap it with the tracklets that team has at the
        same time, whenever that lowers the total cost."""
        for tr in trs:
            tr.team = None
        for team, chain in chains.items():
            for x in chain:
                x.team = team
        for _ in range(iters):
            changed = 0
            for tr in trs:
                cur = tr.team
                base = self._unary(tr, cur) + (self._chain_cost(chains[cur]) if cur is not None else 0.0)
                best_move, best_gain = _KEEP, 1e-6
                for team in [None] + self.all_teams:
                    if team == cur:
                        continue
                    if team is None:
                        new = self._unary(tr, None) + (self._chain_cost([x for x in chains[cur] if x is not tr])
                                                         if cur is not None else 0.0)
                        old = base
                    else:
                        clash = [o for o in chains[team] if _overlap(o, tr)]
                        # tr -> team; the clashing tracklets -> cur (or none)
                        if cur is not None and any(not self._fits([x for x in chains[cur] if x is not tr], o)
                                                   for o in clash):
                            continue
                        new_team = sorted([x for x in chains[team] if x not in clash] + [tr], key=lambda x: x.t0)
                        new_cur = (sorted([x for x in chains[cur] if x is not tr] + clash, key=lambda x: x.t0)
                                   if cur is not None else None)
                        old = base + self._chain_cost(chains[team]) + sum(self._unary(o, team) for o in clash)
                        new = (self._unary(tr, team) + self._chain_cost(new_team)
                               + sum(self._unary(o, cur) for o in clash)
                               + (self._chain_cost(new_cur) if new_cur is not None else 0.0))
                    if old - new > best_gain:
                        best_move, best_gain = team, old - new
                if best_move is _KEEP:
                    continue
                team = best_move
                if cur is not None:
                    chains[cur] = [x for x in chains[cur] if x is not tr]
                if team is not None:
                    clash = [o for o in chains[team] if _overlap(o, tr)]
                    chains[team] = sorted([x for x in chains[team] if x not in clash] + [tr], key=lambda x: x.t0)
                    for o in clash:
                        o.team = cur
                        if cur is not None:
                            chains[cur].append(o)
                    if cur is not None:
                        chains[cur].sort(key=lambda x: x.t0)
                tr.team = team
                changed += 1
            if not changed:
                break

    def embed(self, model=None) -> None:
        """Appearance feature of every tracklet (mean over its crops); frees the crops."""
        from .appearance import features, mean_unit

        trs = [t for t in self.done + self.active if t.crops]
        crops = [crop for fragment in trs for time, crop in fragment.crops]
        if not crops:
            return
        F = features(crops, model, backbone="dinov2" if self.ridge_identity else None)
        k = 0
        for t in trs:
            t.emb = mean_unit(F[k: k + len(t.crops)])
            k += len(t.crops)
            t.crops = []

    def emb_size(self) -> int | None:
        """Length of this match's appearance features: the event bank of that length is the one to use."""
        return next((len(t.emb) for t in self.done + self.active if t.emb is not None), None)

    def add_appearance(self, bank: dict) -> None:
        """Evidence from what each team looked like in this event's other labelled matches: how much
        closer a tracklet is to one team's examples than to the best other team of its alliance."""
        from .appearance import similarity

        n = 0
        for tr in self.done + self.active:
            tr.app = {}
            if tr.emb is None:
                continue
            sims = similarity(tr.emb, bank, self.all_teams)
            for a in ("red", "blue"):
                cand = {t: v for t, v in sims.items() if t in self.teams[a]}
                if len(cand) < 2:
                    continue
                for t, v in cand.items():
                    other = max(u for k, u in cand.items() if k != t)
                    tr.app[t] = float(np.clip((v - other) / APP_MARGIN, -1.0, 1.0))
                n += 1
        self.stats["appearance_scored"] = n

    def _anchor_team(self, tr: Tracklet) -> int | None:
        """The team a tracklet surely is: a person's label, or a clear bumper read."""
        if tr.manual is not None:
            return None if tr.manual == NOT_ROBOT else tr.manual
        if not tr.reads:
            return None
        top = max(tr.reads, key=tr.reads.get)
        rest = sum(v for k, v in tr.reads.items() if k != top)
        return top if tr.reads[top] >= 1.0 and rest <= 0.3 * tr.reads[top] and top in self.alliance_of else None

    def add_match_appearance(self) -> None:
        """Evidence from what each team's surely-identified tracklets look like in this match: how much
        closer a tracklet is to one team's anchors than to the best teammate's (never to itself)."""
        if NEAREST_GALLERY:
            from .gallery import score_gallery

            self.stats["match_appearance_scored"] = score_gallery(
                self.done + self.active, self.teams, self._anchor_team, MATCH_APP_MARGIN, MATCH_APP_TOP)
            self.stats["nearest_gallery"] = True
            return
        trs = [t for t in self.done + self.active if t.emb is not None]
        anchors: dict[int, list] = {}
        for t in trs:
            team = self._anchor_team(t)
            if team is not None:
                anchors.setdefault(team, []).append(t)
        mats = {team: (np.array([x.emb for x in xs]), [x.id for x in xs]) for team, xs in anchors.items()}
        n = 0
        for tr in self.done + self.active:
            tr.mapp = {}
            if tr.emb is None:
                continue
            for a in ("red", "blue"):
                sims = {}
                for team in self.teams[a]:
                    if team not in mats:
                        continue
                    E, ids = mats[team]
                    s = E @ tr.emb
                    s = s[[i != tr.id for i in ids]]
                    if len(s):
                        sims[team] = float(np.sort(s)[-MATCH_APP_TOP:].mean())
                if len(sims) < 2:
                    continue
                for team, v in sims.items():
                    other = max(u for k, u in sims.items() if k != team)
                    tr.mapp[team] = float(np.clip((v - other) / MATCH_APP_MARGIN, -1.0, 1.0))
                n += 1
        self.stats["match_appearance_scored"] = n

    def _swap_suffixes(self, chains: dict, max_rounds: int = 30, max_span: float = 45.0,
                       repair: bool = False) -> None:
        """Repair identity switches: the tracker sometimes hands robot A's track to robot B from
        some moment on. Moving one tracklet back would break motion continuity in both teams'
        chains, so try exchanging the two teams' tracklets over a stretch of time (or their whole
        futures) instead, and keep the exchange that lowers the total cost most (repeat until none
        does)."""
        def cost(team, chain):
            return self._chain_cost(chain) + sum(self._unary(x, team) for x in chain)

        broken = self._broken_anchors
        for _ in range(max_rounds):
            best, best_gain = None, 1e-6
            for ta, tb in itertools.combinations(self.all_teams, 2):
                A, B = chains[ta], chains[tb]
                base = cost(ta, A) + cost(tb, B)
                ts = sorted({x.t0 for x in A + B}) + [float("inf")]
                # Every candidate consists of three already sorted slices. Index the
                # boundaries once, rather than scanning and sorting both chains for
                # every interval. Prefix counts retain the exact overlap predicate,
                # including short tracklets at shared boundaries.
                def index(chain):
                    starts = [x.t0 for x in chain]
                    bounds = [bisect.bisect_left(starts, t) for t in ts]
                    bad = [0]
                    for a, b in zip(chain, chain[1:]):
                        bad.append(bad[-1] + int(_overlap(a, b)))
                    return bounds, bad

                ai, abad = index(A)
                bi, bbad = index(B)

                def disjoint_parts(parts):
                    last = None
                    for chain, bad, lo, hi in parts:
                        if lo == hi:
                            continue
                        if bad[hi - 1] != bad[lo]:
                            return False
                        if last is not None and _overlap(last, chain[lo]):
                            return False
                        last = chain[hi - 1]
                    return True

                # swap the stretch [T1, T2): T2 = inf is a swap of the whole future
                for i, T1 in enumerate(ts[:-1]):
                    j = bisect.bisect_right(ts, T1 + max_span, i + 1)
                    for k in itertools.chain(range(i + 1, j), [len(ts) - 1] if j < len(ts) else []):
                        a1, a2, b1, b2 = ai[i], ai[k], bi[i], bi[k]
                        if not (disjoint_parts(((A, abad, 0, a1), (B, bbad, b1, b2), (A, abad, a2, len(A))))
                                and disjoint_parts(((B, bbad, 0, b1), (A, abad, a1, a2), (B, bbad, b2, len(B))))):
                            continue
                        na = A[:a1] + B[b1:b2] + A[a2:]
                        nb = B[:b1] + A[a1:a2] + B[b2:]
                        gain = base - cost(ta, na) - cost(tb, nb)
                        if gain > best_gain and (not repair or broken(ta, na) + broken(tb, nb)
                                                 < broken(ta, A) + broken(tb, B) - 1e-9):
                            best, best_gain = (ta, tb, na, nb), gain
            if best is None:
                break
            ta, tb, na, nb = best
            chains[ta], chains[tb] = na, nb
            for x in na:
                x.team = ta
            for x in nb:
                x.team = tb
        self.stats["identity_swaps"] = _ if best is None else max_rounds

    @staticmethod
    def _disjoint(chain: list) -> bool:
        return all(not _overlap(a, b) for a, b in zip(chain, chain[1:]))

    def finalize(self, aux_reads=(), dist_to_element=None, bank=None, manual=None, aux_boxes=(), cams=None) -> None:
        """Label tracklets with teams and write per-station slot tracks.

        bank: per-event appearance examples {team: features}; manual: {tracklet id: team or NOT_ROBOT}.
        aux_boxes + cams: robots seen in calibrated close-ups, read as bumper reads at their field point.
        """
        calibrated = set(cams or {}) & {b[1] for b in aux_boxes}
        if calibrated:
            self.add_calibrated_reads(aux_boxes, cams)
        self.split_conflicts()
        if self.ridge_identity:
            self.embed()
        if dist_to_element is not None:
            self.add_closeup_reads([r for r in aux_reads if r[1] not in calibrated], dist_to_element)
        self.relabel(bank, manual)

    def split_conflicts(self, min_read: float = 1.0) -> None:
        """Cut tracklets whose bumper reads name two teams at different times: the tracklet jumped
        from one robot to another (an occlusion, a crossing). It is cut midway between the last
        confident read of the first team and the first of the next (`_cut_time`), repeatedly."""
        n = 0
        out = []
        todo = list(self.done + self.active)
        while todo:
            tr = todo.pop()
            conf = [(t, team) for t, team, v in sorted(tr.read_log) if v >= min_read]
            cut = None
            for (ta, a), (tb, b) in zip(conf, conf[1:]):
                if a != b:
                    cut = self._cut_time(ta, a, tb, b, [o for o in todo + out if o is not tr and o.obs], min_read)
                    break
            if cut is None or not (tr.t0 < cut < tr.t1):
                out.append(tr)
                continue
            todo += [tr, self._split(tr, cut)]
            n += 1
        self.done, self.active = out, []
        self.stats["read_splits"] = n
        self.split_colours()

    def split_colours(self) -> None:
        """Cut tracklets whose bumpers change colour for good: a robot does not, so the tracklet went on with
        another one. Two robots that touch often share one box for a moment, and the tracklet of the one can
        come out of it on the other, too fast for a bumper read to show it."""
        n = 0
        out, todo = [], list(self.done + self.active)
        while todo:
            tr = todo.pop()
            cut = colour_change([o[4] for o in tr.obs])
            if cut is None:
                out.append(tr)
                continue
            todo += [tr, self._split(tr, 0.5 * (tr.obs[cut - 1][0] + tr.obs[cut][0]))]
            n += 1
        self.done, self.active = out, []
        self.stats["colour_splits"] = n

    def _split(self, tr: Tracklet, cut: float) -> Tracklet:
        """Take what follows time `cut` off a tracklet, as a tracklet of its own."""
        nt = Tracklet(self._next)
        self._next += 1
        nt.obs = [o for o in tr.obs if o[0] >= cut]
        tr.obs = [o for o in tr.obs if o[0] < cut]
        log, tr.read_log = tr.read_log, [r for r in tr.read_log if r[0] < cut]
        nt.read_log = [r for r in log if r[0] >= cut]
        nt.crops = [row for row in tr.crops if row[0] >= cut]
        tr.crops = [row for row in tr.crops if row[0] < cut]
        for x in (tr, nt):
            x.reads = {}
            for _t, team, v in x.read_log:
                x.reads[team] = x.reads.get(team, 0.0) + v
            x.emb = None  # the appearance was a mix of two robots
        return nt

    @staticmethod
    def _cut_time(ta: float, a: int, tb: float, b: int, others: list, min_read: float) -> float:
        """When a box read as team a at ta and as team b at tb changed robots: midway, unless other tracklets
        narrow it. A team is in one place at a time: b was not in this box while a tracklet of its own still
        followed it elsewhere, and a had left it once a tracklet of its own picked it up. (Cut too early, the
        stretch that reads as b overlaps b's own tracklet, cannot be given to b, and is named a.)"""
        def named(o):  # the one team a tracklet's confident reads name
            teams = {team for _t, team, v in o.read_log if v >= min_read}
            return teams.pop() if len(teams) == 1 else None

        who = [(o, named(o)) for o in others]
        lo = max([o.t1 for o, team in who if team == b and ta < o.t1 < tb], default=ta)
        hi = min([o.t0 for o, team in who if team == a and lo < o.t0 < tb], default=tb)
        return 0.5 * (lo + hi)

    def relabel(self, bank=None, manual=None) -> None:
        self._drop_recovered()
        for tr in self.done + self.active:
            tr.manual = (manual or {}).get(tr.id)
        if self.ridge_identity:
            self.stats["ridge_references"] = len(bank or [])
            self.stats["ridge_scored"] = ridge.score(self.done + self.active, self.all_teams, bank or [])
        else:
            if bank:
                self.add_appearance(bank)
            self.add_match_appearance()
        self.label()
        self.recover()
        self._write_slots()

    def _drop_recovered(self) -> None:
        """Recovered stretches hang on the labelling they were built from: take them out before it changes."""
        self.done = [t for t in self.done if not t.recovered]
        self.active = [t for t in self.active if not t.recovered]

    def recover(self) -> int:
        """Fill the gaps in each team's chain with the boxes no tracklet took.

        A robot whose hopper is full of FUEL, or that is half hidden, is boxed weakly and on and off: too
        little to start a track (most weak boxes are not robots), so it is lost for seconds while in plain
        view. Once the labelling says where a team was lost and where it was found again, the weak boxes in
        between are judged with both ends known: those that make a drivable path from one to the other, clear
        of every other tracked robot, are that robot. Each stretch becomes a tracklet of its team. Tracklets
        the labelling left without a team offer their boxes too. Returns the boxes adopted."""
        chains = getattr(self, "chains", None)
        if not chains or not RECOVER:
            return 0
        placed = {(o[0], o[1], o[2]) for tr in self.done + self.active if tr.team is not None for o in tr.obs}
        pool = [c for c in self.spare if (c[0], c[1], c[2]) not in placed]
        pool += [(o[0], o[1], o[2], o[3], o[4], obs_view(o), STRONG_CONF) for tr in self.done + self.active
                 if tr.team is None and tr.manual is None and len(tr.obs) >= 2 for o in tr.obs]
        pool.sort(key=lambda c: c[0])
        pt = [c[0] for c in pool]
        others: dict = {}  # time -> [(x, y, team)] of every tracked robot
        for team, chain in chains.items():
            for tr in chain:
                for o in tr.obs:
                    others.setdefault(o[0], []).append((o[1], o[2], team))
        # every hole in a team's sightings, the frame or two a tracklet coasted over as well as the time
        # between two tracklets
        gaps = []
        for team, chain in chains.items():
            seen = sorted((o for tr in chain for o in tr.obs), key=lambda o: o[0])
            for a, b in zip(seen, seen[1:]):
                if b[0] - a[0] > 0.15:
                    gaps.append((b[0] - a[0], team, a, b))
        gaps.sort(key=lambda g: g[0])  # short gaps first: they are the surest
        used: set = set()
        n = 0
        for gap, team, a, b in gaps:
            al = self.alliance_of[team]
            i0, i1 = bisect.bisect_right(pt, a[0]), bisect.bisect_left(pt, b[0])
            # the robot's own wide-shot boxes at the two ends say how big it is here: a faint box of another
            # size is a part of something (a lit HUB top, a light on a robot, a heap of FUEL)
            ends = [self._metres(o[3]) for o in (a, b) if o[3] is not None and obs_view(o) is None]
            size = np.mean(ends, axis=0) if ends else None
            cand = []
            for i in range(i0, i1):
                c = pool[i]
                if i in used:
                    continue
                # a box in the other alliance's colour, while all three of their robots are tracked somewhere
                # else, is not one of theirs: across a short gap it is this robot with its colour misread
                miscoloured = c[4] is not None and c[4] != al
                if miscoloured and (gap > RECOVER_SHORT or sum(
                        self.alliance_of[tm] != al for _x, _y, tm in others.get(c[0], ())) < len(self.teams[c[4]])):
                    continue
                # Any box short of a confident one must look like this robot: about its size (in metres, so a
                # robot that drove nearer the camera still fits) and not a sliver. A strip of red tape under
                # the BARGE truss, boxed at 0.09 for ten seconds, was once two lost robots at once.
                if c[5] is None and c[6] < STRONG_CONF:
                    w, h = self._metres(c[3])
                    if max(w, h) > SLIVER * min(w, h):
                        continue
                    if size is not None and not all(FAINT_SIZE[0] <= q / max(z, 1e-3) <= FAINT_SIZE[1] for q, z in zip((w, h), size)):
                        continue
                if (c[6] < WEAK_CONF or c[4] is None or miscoloured) and (size is None or c[5] is not None):
                    continue  # None: a box whose bumper colour could not be read
                if any(tm != team and np.hypot(c[1] - x, c[2] - y) < RECOVER_CLEAR for x, y, tm in others.get(c[0], ())):
                    continue
                cand.append(i)
            path = self._bridge(a, b, [pool[i] for i in cand], self._way_round if RECOVER_AROUND and self.fm is not None else None)
            if len(path) < (1 if gap <= RECOVER_SHORT else RECOVER_MIN):
                continue
            tr = Tracklet(self._next, recovered=True, team=team)
            self._next += 1
            for k in path:
                c = pool[cand[k]]
                tr.obs.append((c[0], c[1], c[2], c[3], al, c[5]))
                used.add(cand[k])
                others.setdefault(c[0], []).append((c[1], c[2], team))
            self.done.append(tr)
            chains[team] = sorted(chains[team] + [tr], key=lambda x: x.t0)
            n += len(path)
        self.stats["recovered"] = n
        return n

    def _metres(self, box) -> tuple[float, float]:
        """A wide-shot box's width and height in metres at the distance of its foot."""
        ppm = max(float(self.cal.px_per_meter(((box[0] + box[2]) / 2, box[3]))), 1e-3) if self.cal is not None else 1.0
        return (box[2] - box[0]) / ppm, (box[3] - box[1]) / ppm

    def _way_round(self, p, q) -> float:
        """Metres from p to q on the floor: straight, or round the solid element (a REEF) in between."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = float(np.linalg.norm(q - p))
        for e in self.fm.elements.values():
            if not (e.get("solid") and "radius" in e) or d < 1e-6:
                continue
            c = np.asarray(e["center"], float)
            u = (q - p) / d
            along = float(np.clip((c - p) @ u, 0.0, d))
            if np.linalg.norm(p + along * u - c) >= e["radius"]:
                continue
            side = np.array([-u[1], u[0]]) * (e["radius"] + ROBOT_HALF)
            return min(float(np.linalg.norm(w - p) + np.linalg.norm(q - w)) for w in (c + side, c - side))
        return d

    @staticmethod
    def _bridge(start, end, cand: list, way=None) -> list[int]:
        """Indices of the boxes in `cand` (time order) on the best drivable path from observation `start`
        to observation `end`: most boxes, least jumping about. Empty when no path uses any."""
        if not cand:
            return []

        def step(p, q):  # cost of going p -> q directly, None if a robot can't
            dt = q[0] - p[0]
            if dt <= 1e-6:
                return None
            slack = sum(range_slack_m(c) for c in (p, q))
            reach = RECOVER_STEP + slack + (RECOVER_SPEED or LINK_SPEED) * dt
            dist = float(np.hypot(q[1] - p[1], q[2] - p[2])) if way is None else way(p[1:3], q[1:3])
            return None if dist > reach else 0.5 * (dist / reach) ** 2 + 0.02 * (dt / 0.1 - 1.0)

        n = len(cand)
        best = [float("inf")] * n
        prev = [-1] * n
        for i, c in enumerate(cand):
            gain = 0.5 + min(c[6], STRONG_CONF) / STRONG_CONF * 0.5  # a firmer box counts for more
            first = step(start, c)
            if first is not None and c[0] - start[0] <= RECOVER_LOOK:
                best[i] = first - gain
            for j in range(i - 1, -1, -1):
                if c[0] - cand[j][0] > RECOVER_LOOK:
                    break
                if best[j] == float("inf"):
                    continue
                st = step(cand[j], c)
                if st is not None and best[j] + st - gain < best[i]:
                    best[i], prev[i] = best[j] + st - gain, j
        tail, tail_cost = -1, 0.0  # no box at all costs nothing
        for i, c in enumerate(cand):
            last = step(c, end)
            if best[i] < float("inf") and last is not None and end[0] - c[0] <= RECOVER_LOOK and best[i] + last < tail_cost:
                tail, tail_cost = i, best[i] + last
        path = []
        while tail >= 0:
            path.append(tail)
            tail = prev[tail]
        return path[::-1]

    def _write_slots(self) -> None:
        for a in ("red", "blue"):
            for i, team in enumerate(self.teams[a]):
                s = self.slots[f"{a}{i}"]
                obs = sorted(o for tr in self.chains.get(team, []) for o in tr.obs)
                s.track = _fill(obs, self.times, self._hidden_at if self.fm is not None else None)
                if obs:
                    s.last_t = obs[-1][0]
        # when each slot's robot had its number read: the stretches a path can be sure are that team
        self.read_spans = {
            f"{a}{i}": [[round(tr.t0, 2), round(tr.t1, 2)] for tr in self.chains.get(team, [])
                        if tr.reads.get(team, 0.0) >= READ_SURE and max(tr.reads, key=tr.reads.get) == team]
            for a in ("red", "blue") for i, team in enumerate(self.teams[a])}

    def _hidden_at(self, p) -> bool:
        """Can a robot at field point p be hidden behind a tall field element?"""
        if self.fm is None:
            return False
        return any(e.get("height", 0.0) >= HIDE_HEIGHT and self.fm.dist_to_element(p, name) <= HIDE_NEAR
                   for name, e in self.fm.elements.items())

    # ---- persistence: relabelling after a person labels robots needs no video --------------------
    def to_dict(self) -> dict:
        return {"teams": self.teams, "times": [round(t, 3) for t in self.times],
                **({"ridge_identity": True} if self.ridge_identity else {}),
                "tracklets": [{"id": t.id, "obs": [(round(o[0], 3), round(o[1], 3), round(o[2], 3), o[3], o[4], *filter(None, o[5:6]))
                                                   for o in t.obs],
                               "reads": {str(k): round(v, 3) for k, v in t.reads.items()}, "team": t.team,
                               "read_log": [(round(a, 3), b, round(c, 3)) for a, b, c in t.read_log],
                               "emb": None if t.emb is None else [round(float(x), 4) for x in t.emb],
                               **({"recovered": True} if t.recovered else {})}
                              for t in self.done + self.active],
                "spare": [(round(c[0], 3), round(c[1], 3), round(c[2], 3), *c[3:]) for c in self.spare],
                "calibrated_reads": getattr(self, "calibrated_reads", False),
                "partners_apart": getattr(self, "partners_apart", False)}

    @classmethod
    def from_dict(cls, d: dict, cal=None, field_model=None) -> "RobotTracker":
        tr = cls(cal, field_model, {a: [int(t) for t in d["teams"][a]] for a in ("red", "blue")})
        tr.times = list(d["times"])
        tr.ridge_identity = bool(d.get("ridge_identity"))
        tr.calibrated_reads = d.get("calibrated_reads", False)
        tr.partners_apart = d.get("partners_apart", False)  # close-up reads told from the partner's (else: rejoin)
        tr.spare = [(c[0], c[1], c[2], tuple(c[3]), *c[4:]) for c in d.get("spare", [])]
        for x in d["tracklets"]:
            t = Tracklet(x["id"], obs=[tuple(o[:3]) + (tuple(o[3]), o[4], o[5] if len(o) > 5 else None)
                                       for o in x["obs"]],
                         reads={int(k): v for k, v in x["reads"].items()}, team=x.get("team"))
            t.emb = None if x["emb"] is None else np.array(x["emb"], np.float32)
            t.read_log = [tuple(r) for r in x.get("read_log", [])]
            t.recovered = bool(x.get("recovered"))
            tr.done.append(t)
        return tr

    def save_thumbs(self, out_dir) -> None:
        from pathlib import Path

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for t in self.done + self.active:
            if t.thumb is not None and len(t.obs) >= 4:
                cv2.imwrite(str(out_dir / f"{t.id}.jpg"), t.thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def to_ask(self, n: int = 16) -> list[int]:
        """Tracklets most worth a person's label: long ones with no bumper read, preferring robots
        and times the labels so far cover least."""
        cand = [t for t in self.done + self.active if len(t.obs) >= 8 and t.manual is None]
        cand.sort(key=lambda t: -len(t.obs) / (1.0 + 2.0 * sum(t.reads.values())))
        # take turns between the robots as currently guessed, so every team gets checked
        queues: dict = {}
        for t in cand:
            queues.setdefault(t.team, []).append(t)
        picked: list[Tracklet] = []
        while len(picked) < n and any(queues.values()):
            for q in queues.values():
                while q and len(picked) < n:
                    t = q.pop(0)
                    # skip a tracklet that is the same robot as one already picked moments earlier
                    if not any(abs(t.t0 - p.t1) < 2.0 and np.linalg.norm(t.p0 - p.p1) < 1.0 for p in picked):
                        picked.append(t)
                        break
        return [t.id for t in sorted(picked, key=lambda t: t.t0)]

    def confidence(self, team: int) -> float:
        """Share of the robot's observed time that sits in tracklets confirmed by a bumper read."""
        chain = self.chains.get(team, [])
        tot = sum(len(x.obs) for x in chain)
        ok = sum(len(x.obs) for x in chain if x.reads.get(team, 0) > 0)
        return round(ok / tot, 2) if tot else 0.0

    def all_slots(self) -> list[Slot]:
        return list(self.slots.values())


def drop_part_boxes(dets: list[Det]) -> list[Det]:
    """Remove boxes around just part of a robot that has its own full box (the detector often boxes the
    bumpers as well, and a newer one sometimes a tall side mechanism). The two share a foot point, so as "two robots" closer than NEAR they would cut
    each other's tracklets every frame, and a robot in plain view would vanish from its track."""
    def part_of(s: Det, f: Det) -> bool:
        if s.alliance != f.alliance or abs(s.y1 - f.y1) >= PART_BOTTOM * f.h:
            return False
        if s.h < PART_HEIGHT * f.h and f.x0 <= (s.x0 + s.x1) / 2 <= f.x1:
            return True  # its bumpers
        # its side (a mechanism, a panel): a robot hidden behind another stands higher in the shot, not on the same line
        inside = max(0.0, min(s.x1, f.x1) - max(s.x0, f.x0))
        return s.w < PART_WIDTH * f.w and inside >= PART_INSIDE * s.w

    return [d for d in dets if not any(part_of(d, f) for f in dets if f is not d)]


OVERLAP_TOL = 0.35  # s two tracklets of one robot may share: a boundary frame, or a detector handing the robot from one box to the next


def _iou(p, q) -> float:
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    both = max(w, 0.0) * max(h, 0.0)
    return both / max((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - both, 1e-9)


def _overlap(a: Tracklet, b: Tracklet, tol: float | None = None) -> bool:
    """Seen at the same time (beyond a shared boundary frame, which is a detection artifact)."""
    tol = OVERLAP_TOL if tol is None else tol
    return a.t1 > b.t0 + tol and b.t1 > a.t0 + tol


def _fill(obs: list, times: list[float], hidden_at=None) -> list:
    """Track rows (t, x, y, observed, box) at every update time: observations where the robot was
    seen, interpolation across gaps, and held positions before/after.

    hidden_at(p) says whether a robot at field point p can be hidden from the wide shot by a tall
    element (a reef, a hub). A robot that vanishes there is almost always parked behind it scoring,
    so it is held where it vanished and only travels (at a typical speed) in time to reappear, and
    one that reappears there is moved there first and held; other gaps are interpolated linearly.
    """
    if not obs:
        return []
    ot = np.array([o[0] for o in obs])
    out = []
    k = 0
    for t in times:
        while k + 1 < len(obs) and ot[k + 1] <= t:
            k += 1
        o = obs[k]
        if o[0] == t:
            # a close-up camera's box is not in the wide shot: the row is a sighting without a box
            out.append((t, o[1], o[2], True, o[3] if obs_view(o) is None else None))
        elif t < ot[0]:
            out.append((t, obs[0][1], obs[0][2], False, None))
        elif k + 1 < len(obs):
            n = obs[k + 1]
            gap = max(n[0] - o[0], 1e-6)
            f = (t - o[0]) / gap
            if hidden_at is not None and gap > HIDE_MIN_GAP:
                travel = min(np.hypot(n[1] - o[1], n[2] - o[2]) / TRAVEL_SPEED, gap)
                if hidden_at(o[1:3]):  # stay, then leave just in time
                    f = max(0.0, (t - (n[0] - travel)) / max(travel, 1e-6))
                elif hidden_at(n[1:3]):  # arrive early, then stay
                    f = min(1.0, (t - o[0]) / max(travel, 1e-6))
            out.append((t, o[1] + f * (n[1] - o[1]), o[2] + f * (n[2] - o[2]), False, None))
        else:
            out.append((t, o[1], o[2], False, None))
    return out


def slot_position_at(track, t, ts: np.ndarray | None = None):
    """(x, y, observed, box) of a slot track nearest in time to t (None if no data).
    `ts`: the track's times as an array, when the caller has them (much faster in loops)."""
    if not track:
        return None
    if ts is None:
        ts = np.array([r[0] for r in track])
    i = int(np.argmin(np.abs(ts - t)))
    if abs(ts[i] - t) > 1.0:
        return None
    r = track[i]
    # A previous detection's box is at the previous position. Returning it here used to
    # make a moving robot's launch region lag behind it for a whole second, and callers
    # treated that old box as a current detection. Project missing boxes in robot_box.
    return r[1], r[2], r[3], r[4] if r[3] else None


def saved_read_spans(saved: dict) -> dict:
    """RobotTracker.read_spans rebuilt from saved tracklets (tracker.to_dict()), for results written
    before read_spans were stored: each slot's stretches where its own tracklet clearly read its team."""
    out = {}
    for a in ("red", "blue"):
        for i, team in enumerate(int(t) for t in saved["teams"][a]):
            spans = []
            for x in saved["tracklets"]:
                reads = {int(k): v for k, v in (x.get("reads") or {}).items()}
                if x.get("team") == team and x["obs"] and reads.get(team, 0.0) >= READ_SURE and max(reads, key=reads.get) == team:
                    spans.append([round(x["obs"][0][0], 2), round(x["obs"][-1][0], 2)])
            out[f"{a}{i}"] = sorted(spans)
    return out
