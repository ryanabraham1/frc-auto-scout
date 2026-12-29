"""Fuse the broadcast's close-up cameras (e.g. 2025 reef cams) with the wide shot.

Each close-up camera is calibrated from the match itself: a robot whose bumper is read in the close-up
while the wide shot tracks the same team gives one (close-up pixel -> field metres) pair, and a few
hundred such pairs over an event fit the camera's floor homography (RANSAC drops misreads and
tracking errors). With it, every robot seen in a close-up has a field position, so a robot the wide
shot loses behind a REEF or in a crowd keeps being tracked while the close-up sees it.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import cv2
import numpy as np

MIN_PAIRS = 25  # pairs needed before a close-up camera is trusted
RANSAC_M = 0.75  # m: a pair further than this from the fitted homography is an outlier
PAIR_DT = 0.3  # s: wide-shot observation this close in time to a close-up sighting pairs with it
FILL_DT = 0.25  # s: wide-shot rows this close to a close-up sighting take its position if not observed
JOIN_STALE_S = 3.0  # s: an unread close-up robot only joins a track the wide shot saw this recently
MATCH_M = 1.5  # m: an unread close-up robot joins the alliance slot expected within this distance
MAX_RANGE = 10.0  # m from a close-up camera: past this a box bottom says too little about distance


def foot(box) -> tuple[float, float]:
    return (box[2] + box[0]) / 2, box[3]


def _team_track(result: dict, team: int):
    """Observed wide-shot rows of the slot holding `team` at each time: [(t, x, y)]."""
    rows = []
    for slot, tr in result.get("raw_tracks", {}).items():
        segs = result.get("identity_timeline", {}).get(slot) or [[-1e9, 1e9, result["identity"].get(slot)]]
        for r in tr:
            if r[3] and any(a <= r[0] < b and tm == team for a, b, tm in segs):
                rows.append((r[0], r[1], r[2]))
    rows.sort()
    return rows


def calibration_pairs(results: list[dict], min_conf: float = 0.4) -> dict[str, list]:
    """{view: [(px, py, fx, fy)]} from robots read in a close-up and tracked in the wide shot."""
    pairs: dict[str, list] = {}
    for r in results:
        cache = {}
        for t, view, x0, y0, x1, y1, _al, team, conf in r.get("aux_boxes", []):
            if team is None or conf < min_conf:
                continue
            if team not in cache:
                cache[team] = _team_track(r, team)
            rows = cache[team]
            ts = [q[0] for q in rows]
            i = bisect.bisect_left(ts, t)
            near = [rows[j] for j in (i - 1, i) if 0 <= j < len(rows) and abs(rows[j][0] - t) <= PAIR_DT]
            if not near:
                continue
            q = min(near, key=lambda q: abs(q[0] - t))
            px, py = foot((x0, y0, x1, y1))
            pairs.setdefault(view, []).append((px, py, q[1], q[2]))
    return pairs


def calibrate_views(results: list[dict]) -> dict[str, dict]:
    """{view: {"H": 3x3 pixel->field, "pairs": n, "inliers": n, "err_m": median inlier error}}."""
    out = {}
    for view, P in calibration_pairs(results).items():
        if len(P) < MIN_PAIRS:
            continue
        P = np.array(P, np.float64)
        H, mask = cv2.findHomography(P[:, :2], P[:, 2:], cv2.RANSAC, RANSAC_M)
        if H is None:
            continue
        inl = mask.ravel().astype(bool)
        proj = cv2.perspectiveTransform(P[inl, None, :2], H)[:, 0]
        err = np.linalg.norm(proj - P[inl, 2:], axis=1)
        out[view] = {"H": H.round(8).tolist(), "pairs": int(len(P)), "inliers": int(inl.sum()),
                     "err_m": round(float(np.median(err)), 2)}
    return out


def _last_seen(track, t):
    """The last row of a track the wide shot actually observed at or before t (None if none)."""
    ts = [r[0] for r in track]
    i = bisect.bisect_right(ts, t)
    for j in range(i - 1, -1, -1):
        if track[j][3] and track[j][4] is not None:
            return track[j]
    return None


def to_field(H, px: float, py: float) -> tuple[float, float]:
    p = cv2.perspectiveTransform(np.array([[[px, py]]], np.float64), np.asarray(H, np.float64))[0, 0]
    return float(p[0]), float(p[1])


@dataclass
class SolvedView:
    """A close-up camera solved in 3D, giving positions in the wide shot's own floor map.

    Tracks live in the wide shot's map (field.Calibration), which can be fitted to a few landmarks clicked
    near the middle of the field: at 2025casj it agrees with the AprilTags at the REEFs and is 2 m off in
    the corners. A close-up's true field position would then sit beside its own robot's track. So a robot
    is found on the real floor, then put where the wide camera would show it and read off the wide shot's
    map: both cameras are then wrong together. Over 181 robots seen in both views at 2025casj that is 0.35 m
    from the wide shot's position (median) and 13% are over 1.6 m, against 0.57 m and 17% for the homography
    fitted to bumper reads."""
    cam: object  # camera3d.Camera of the close-up (full-frame px)
    wide: object  # camera3d.Camera of the wide shot, as this match frames it
    cal: object  # field.Calibration the match's tracks are mapped with
    depth: float = 0.0  # the tracker's foot depth: positions are moved this far from the wide camera
    rect: tuple | None = None  # the camera's picture (x, y, w, h, full-frame px); None: boxes are never cut off
    covers: tuple = ()  # broadcast graphics over it

    def on_wide_map(self, p) -> tuple[float, float] | None:
        """The wide shot's position of a robot whose near edge, as the wide camera sees it, is at `p` (true
        field xy)."""
        from .tracker import deepen

        q = np.array([[float(p[0]), float(p[1]), 0.0]])
        if not np.isfinite(q).all() or self.wide.depth(q)[0] <= 0.1:
            return None
        out = deepen(self.cal.to_field(self.wide.project(q)), self.wide, self.depth)[0]
        return (float(out[0]), float(out[1])) if np.isfinite(out).all() else None

    def place(self, box) -> tuple[float, float] | None:
        """Where the wide shot's map has the robot in this close-up box (full-frame px); None when the box
        bottom does not meet the floor within MAX_RANGE of the camera. A robot cut off by the picture's
        bottom, or standing behind a caption, is placed by how wide it looks (multicam.View.robot)."""
        from .detect import Det
        from .multicam import View, near_edge

        if self.rect is None:
            p = near_edge(self.cam, foot(box), self.wide.centre, MAX_RANGE)
        else:
            p = View("", self.cam, self.rect, [], None, self.covers).robot(Det(*map(float, box), 1.0, ""), self.wide.centre)
        return None if p is None else self.on_wide_map(p[0])


def place(view, box) -> tuple[float, float] | None:
    """Field position of a robot from its box in a calibrated close-up: a SolvedView, or {"H": homography}."""
    return view.place(box) if isinstance(view, SolvedView) else to_field(view["H"], *foot(box))


def solved_views(event_key: str, cal) -> dict[str, SolvedView]:
    """The event's close-ups that are solved in 3D and stand still all event ("fixed" in <event>_cam3d.json),
    for a match whose wide shot is mapped by `cal`. {} when the picture is not the one they were solved on."""
    from . import camera3d
    from ..field import Calibration
    from .tracker import foot_depth

    wide, base = camera3d.load_event_camera(event_key), Calibration.load(event_key)
    if wide is None or base is None or tuple(cal.view) != tuple(base.view) or tuple(wide.size) != tuple(base.frame_size):
        return {}
    same = [k for k in cal.points if k in base.points]
    if not same:
        return {}
    # how this match's wide shot is framed against the event's, from its aligned landmarks
    dx, dy = np.mean([np.subtract(cal.points[k], base.points[k]) for k in same], axis=0)
    wide = wide.shifted(float(dx), float(dy))
    out = {}
    for name in base.aux_views or {}:
        spec, cam = camera3d.view_spec(event_key, name), camera3d.load_event_camera(event_key, name)
        if spec.get("fixed") and cam is not None:
            x0, y0, x1, y1 = spec["region"]
            out[name] = SolvedView(cam, wide, cal, foot_depth(event_key), (x0, y0, x1 - x0, y1 - y0),
                                   tuple(map(tuple, spec.get("covers") or ())))
    return out


def fuse_tracks(ctx, views: dict[str, dict]) -> int:
    """Fill the wide-shot slot tracks with robots seen in calibrated close-ups. A read bumper decides
    the slot; an unread robot joins the only slot of its alliance expected nearby. Rows the wide shot
    observed are kept; coasting rows near the sighting take its position, and gaps get a new row.
    Returns the number of sightings used."""
    if not views or not ctx.aux_boxes:
        return 0
    fm = ctx.field
    used = 0
    # work on copies: the saved wide-shot tracks must stay the wide shot's own (re-derivable)
    ctx.tracks = {k: list(v) for k, v in ctx.tracks.items()}
    ctx.aux_slot = {}  # aux_boxes index -> slot it was matched to
    ctx.fused_rows = []  # [t, slot, x, y]: positions the close-ups added where the wide shot had none
    for k, (t, view, x0, y0, x1, y1, al, team, conf) in enumerate(ctx.aux_boxes):
        v = views.get(view)
        if not v:
            continue
        p = place(v, (x0, y0, x1, y1))
        if p is None:
            continue
        # a robot behind a REEF from the camera has its bumper hidden, so its box bottom (and position)
        # lands on or in the REEF: no robot can stand there, so that sighting gives no position
        if not fm.in_field(p, 0.3) or fm.inside_solid(p, inset=-0.3):
            continue
        slot = ctx.slot_of(team, t) if team is not None else None
        if slot is None:
            cands = []
            for s in ctx.tracks:
                if al and not s.startswith(al):
                    continue
                # only a robot the wide shot really saw lately: a position the tracker kept guessing
                # (a robot it lost or never saw) would let any unread robot nearby take its name
                q = _last_seen(ctx.tracks[s], t)
                if q is not None and t - q[0] <= JOIN_STALE_S and np.hypot(q[1] - p[0], q[2] - p[1]) < MATCH_M:
                    cands.append(s)
            if len(cands) != 1:
                continue
            slot = cands[0]
        tr = ctx.tracks.get(slot)
        if tr is None:
            continue
        ctx.aux_slot[k] = slot
        ts = [r[0] for r in tr]
        i0, i1 = bisect.bisect_left(ts, t - FILL_DT), bisect.bisect_right(ts, t + FILL_DT)
        if any(tr[j][3] for j in range(i0, i1)):
            continue  # the wide shot saw it: keep that
        if i1 > i0:
            for j in range(i0, i1):
                tr[j] = (tr[j][0], p[0], p[1], True, None)
        else:
            tr.insert(i0, (t, p[0], p[1], True, None))
        ctx.fused_rows.append([round(t, 2), slot, round(p[0], 2), round(p[1], 2)])
        used += 1
    ctx._ts.clear()
    return used
