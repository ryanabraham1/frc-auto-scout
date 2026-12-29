"""Bumper reads that add evidence across a tracklet's best views.

The live reader judges one frame at a time, and each frame must pass its thresholds alone, so a legible
bumper in a blurry stream often yields nothing. Here the alliance's teams are scored on a tracklet's
largest views and the evidence is added up, so several weak frames can agree. Only tracklets with no
clear read are looked at, after labelling, and the reads feed the targeted repair rather than a re-solve.

Added-up evidence alone is not a read: where no view shows a number, the scores still rank the teams (a
shorter number scores higher on anything), and the lead grows with every view. So the winning number must
also be legible, weakly, in a few views of its own.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_OBS = 15  # shorter tracklets have too few distinct views
VIEWS = 10  # largest views scored per tracklet
VIEW_GAP = 0.2  # s between views, so they are not near-copies of one frame
MIN_BOX_W = 24  # px, as for live reads
PAD = 12  # px kept round a view's box
SCALE = 3  # views are enlarged before the recognizer's windows are cut
FRAME_CLIP = 4.0  # one frame can move a team's evidence this far at most
MARGIN = 15.0  # lead over the next team needed to accept a read
READ_WEIGHT = 2.5  # bumper evidence of an accepted read
LEGIBLE_P = 0.15  # per-character probability at which a view shows a number at all (a live read needs 0.25)
LEGIBLE_VIEWS = 2  # views that must show the winning number


def best_views(tr, n: int = VIEWS) -> list:
    """Up to n observations: the largest boxes, at least VIEW_GAP apart."""
    obs = [o for o in tr.obs if o[3] and o[3][2] - o[3][0] >= MIN_BOX_W]
    obs.sort(key=lambda o: -(o[3][3] - o[3][1]) * (o[3][2] - o[3][0]))
    out: list = []
    for o in obs:
        if all(abs(o[0] - p[0]) >= VIEW_GAP for p in out):
            out.append(o)
            if len(out) == n:
                break
    return out


def _surroundings(frame: np.ndarray, box):
    """(picture, box): a copy of the part of a frame `_enlarged` uses, and the box inside it."""
    x0, y0, x1, y1 = [int(v) for v in box]
    ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
    return frame[ya:y1 + PAD + 8, xa:x1 + PAD].copy(), (x0 - xa, y0 - ya, x1 - xa, y1 - ya)


class ViewReader:
    """The surroundings of tracklets' best views, read from the video in one pass from its start to its end. A frame
    at a time, each took a seek back to the last key frame: a thousand of them took a minute on a 2026 match.

    Which tracklets need more reads is only settled once all are labelled, but nearly all of them are known when the
    last frame is tracked: `read` those then, on another thread, and what is still missing afterwards."""

    def __init__(self, video):
        self.video = video
        self.views: dict = {}  # (t, box) -> _surroundings, None where the video has no such frame

    def read(self, wanted) -> None:
        """wanted: the (t, box) of each view."""
        at: dict = {}
        for t, box in wanted:
            if (t, box) not in self.views:
                at.setdefault(t, []).append(box)
                self.views[t, box] = None
        for t, frame in self.video.iter_at(at):
            for box in at[t]:
                self.views[t, box] = _surroundings(frame, box)


def _enlarged(frame: np.ndarray, box):
    """(picture, box): the box's surroundings enlarged before the reader cuts its strip or windows from them."""
    x0, y0, x1, y1 = [int(v) for v in box]
    ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
    crop = frame[ya:y1 + PAD + 8, xa:x1 + PAD]
    if not crop.size:
        return None
    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LANCZOS4)
    return big, ((x0 - xa) * SCALE, (y0 - ya) * SCALE, (x1 - xa) * SCALE, (y1 - ya) * SCALE)


def fused_scores(frames: list, teams: list[int], reader, legible: dict | None = None) -> dict[int, float]:
    """{team: evidence} over [(frame, box)]: each frame adds each team's best window relative to the
    teams' mean, clipped. `legible` is filled with {team: views that show its number}."""
    items = [e for f, b in frames if (e := _enlarged(f, b)) is not None]
    total = np.zeros(len(teams))
    for best in reader.view_scores(items, teams) if items else ():
        if np.isnan(best).any():
            continue
        total += np.clip(best - best.mean(), -FRAME_CLIP, FRAME_CLIP)
        if legible is not None:
            for t, b in zip(teams, best):
                legible[t] = legible.get(t, 0) + int(np.exp(b / len(str(t))) >= LEGIBLE_P)
    return {t: float(v) for t, v in zip(teams, total)}


def _candidates(tracker, tr) -> list[int]:
    """The tracklet's alliance when its bumper colour is clear, otherwise all six teams."""
    votes = [o[4] for o in tr.obs if o[4]]
    red, blue = votes.count("red"), votes.count("blue")
    if red > 2 * blue:
        return tracker.teams["red"]
    if blue > 2 * red:
        return tracker.teams["blue"]
    return tracker.teams["red"] + tracker.teams["blue"]


def wanted_views(tracker) -> list[tuple]:
    """(t, box) of every view add_fused_reads looks at, as the tracklets stand."""
    return [(o[0], o[3]) for tr in tracker.done + tracker.active if _unread(tr) for o in best_views(tr)]


def _unread(tr) -> bool:
    return len(tr.obs) >= MIN_OBS and not (tr.reads and max(tr.reads.values()) >= 1.0)


def add_fused_reads(tracker, frame_at, reader=None, views: ViewReader | None = None) -> int:
    """Add a read to every long tracklet with no clear read whose best team leads by MARGIN and is legible
    in LEGIBLE_VIEWS of the views. frame_at(t) returns the video frame at time t; with `views` the frames come from
    there instead. Returns the reads added."""
    if reader is None:
        from .bumper_ocr import reader as shared_reader

        reader = shared_reader()
    if views is not None:
        views.read(wanted_views(tracker))
    added = 0
    for tr in tracker.done + tracker.active:
        if not _unread(tr):
            continue
        if views is not None:
            frames = [got for o in best_views(tr) if (got := views.views[o[0], o[3]]) is not None]
        else:
            frames = [(frame, o[3]) for o in best_views(tr) if (frame := frame_at(o[0])) is not None]
        if not frames:
            continue
        legible: dict = {}
        ranked = sorted(fused_scores(frames, _candidates(tracker, tr), reader, legible).items(), key=lambda x: -x[1])
        if ranked[0][1] - ranked[1][1] >= MARGIN and legible.get(ranked[0][0], 0) >= LEGIBLE_VIEWS:
            team = ranked[0][0]
            tr.reads[team] = tr.reads.get(team, 0.0) + READ_WEIGHT
            added += 1
    return added
