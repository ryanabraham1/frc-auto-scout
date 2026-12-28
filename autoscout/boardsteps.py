"""When exactly the broadcast's scoreboard changed: the frame of every tick of its clock and of every new score.

overlay.read_timeline looks at the board twice a second, which is enough to credit scores. A replay shown beside
the video has to change its clock and score when the picture does. No rule gives those moments from the match
clock alone: the board's clock runs unevenly against the footage (on 2026cmptx_f1m3 it loses two seconds in
TELEOP), and it counts down to 0, showing 1 for the last second.

    steps = BoardSteps(layout)
    steps.see(t, frame)      for every frame of the match, in order: compares three small crops, reads nothing
    steps.finish(timeline)   -> {"clock": [[video t, seconds shown], ...], "score": [[video t, red, blue], ...]}
"""
from __future__ import annotations

import numpy as np

CHANGED = 0.004  # share of a crop's pixels that must change for it to be read again
CHANGED_BY = 45  # by this much (0-255), past what video compression does to a still picture
OFF_S = 3.0  # a clock reading further than this from the fitted match clock is a misread


class BoardSteps:
    def __init__(self, layout):
        self.boxes = {"timer": layout.timer, "red": layout.red_score, "blue": layout.blue_score}
        self.last: dict = {}
        self.crops: dict[str, list] = {k: [] for k in self.boxes}  # (t, picture), one for each change

    def see(self, t: float, frame) -> None:
        import cv2

        for name, (x, y, w, h) in self.boxes.items():
            crop = frame[max(0, y): y + h, max(0, x): x + w]
            old = self.last.get(name)
            if old is not None and (cv2.absdiff(crop, old).max(axis=2) > CHANGED_BY).mean() < CHANGED:
                continue
            self.last[name] = crop = crop.copy()
            self.crops[name].append((t, crop))

    def finish(self, timeline) -> dict:
        from .digits import DigitReader

        reader = DigitReader()
        read = {k: [(t, reader.read(c, "timer" if k == "timer" else "score")) for t, c in v] for k, v in self.crops.items()}
        self.crops, self.last = {k: [] for k in self.boxes}, {}
        out = {"clock": clock_ticks([(t, _seconds(s)) for t, s in read["timer"]], timeline.clock)}
        out["score"] = score_steps({k: [(t, int(s) if s and len(s) <= 3 else None) for t, s in read[k]] for k in ("red", "blue")},
                                   list(timeline.times), {"red": timeline.red, "blue": timeline.blue}, timeline.clock)
        return out


def _seconds(text: str | None) -> int | None:
    if not text or len(text) not in (2, 3):
        return None
    m, s = (int(text[0]), int(text[1:])) if len(text) == 3 else (0, int(text))
    return m * 60 + s if s < 60 else None


def clock_ticks(reads: list, clock) -> list[list]:
    """[[t, seconds shown], ...]: every tick, from readings (t, seconds or None) taken when the picture changed.
    A tick that could not be read is put between its neighbours, evenly. What does not count down is a misread."""
    if clock is None:
        return []
    out: list[list] = []
    split = (clock.auto_end_vt + clock.teleop_start_vt) / 2
    for period, end, length in (("auto", clock.auto_end_vt, clock.auto_len), ("teleop", clock.teleop_end_vt, clock.teleop_len)):
        seen = {}
        for t, v in reads:
            if v is None or v > length or v in seen:
                continue
            # the full time is put up when the period before it ends, and stands until this one starts
            early = period == "teleop" and v == length and clock.auto_end_vt - OFF_S < t < split + OFF_S
            if early or abs(end - v - t) <= OFF_S and (v <= clock.auto_len and t < split if period == "auto" else t > split - OFF_S and v < length):
                seen[v] = t
        seen.pop(length if period == "auto" else None, None)
        ticks = _falling(sorted(((t, v) for v, t in seen.items())))
        full = [q for q in ticks if q[1] == length]
        ticks = [q for q in ticks if q[1] != length]
        if len(ticks) < 0.5 * length:
            return []
        filled = [list(ticks[0])]
        for (ta, a), (tb, b) in zip(ticks, ticks[1:]):
            filled += [[ta + (tb - ta) * k / (a - b), a - k] for k in range(1, a - b)] + [[tb, b]]
        while filled[0][1] < length - 1:
            filled.insert(0, [filled[0][0] - 1.0, filled[0][1] + 1])
        while filled[-1][1] > 1:  # 0 only when it was up: in 2025 the board goes from 1 to TELEOP's time
            filled.append([filled[-1][0] + 1.0, filled[-1][1] - 1])
        out += [list(q) for q in full] + filled
    return [[round(float(t), 3), int(v)] for t, v in out]


def _falling(rows: list) -> list:
    """The longest run of (t, value) whose values only fall."""
    best = [(1, -1)] * len(rows)
    for i, (_, v) in enumerate(rows):
        best[i] = max([(1, -1)] + [(best[j][0] + 1, j) for j in range(i) if rows[j][1] > v])
    if not rows:
        return []
    i, out = max(range(len(rows)), key=lambda k: best[k][0]), []
    while i >= 0:
        out.append(rows[i])
        i = best[i][1]
    return out[::-1]


def score_steps(reads: dict, times: list, coarse: dict, clock) -> list[list]:
    """[[t, red, blue], ...]. The half-second readings (cleaned of misreads) say which scores are true; these say
    from which frame each was up, and which others were up for a moment between two of them."""
    moves = []
    for name in ("red", "blue"):
        line = [int(v) for v in coarse[name]]
        for i in range(1, len(line)):
            a, b, t0, t1 = line[i - 1], line[i], times[i - 1], times[i]
            if a == b:
                continue
            at = a
            for t, v in reads[name]:
                if t0 < t <= t1 + 1e-6 and v is not None and (at < v <= b if b > a else v == b):
                    moves.append((t, name, v))
                    at = v
            if at != b:  # never read by itself: it was up by the half-second reading
                moves.append((t1, name, b))
    now, out = {"red": 0, "blue": 0}, []
    for t, name, v in sorted(moves, key=lambda q: q[0]):
        now[name] = v
        if out and out[-1][0] == round(float(t), 3):
            out.pop()
        out.append([round(float(t), 3), now["red"], now["blue"]])
    return out


def coarse_ticks(timeline) -> list[list]:
    """The clock's ticks of a result analyzed before they were kept, from its readings twice a second. A tick lies
    between two readings; a line through the ten ticks on either side says where (the clock runs almost evenly)."""
    clock, reads, between = timeline.clock, [], {}
    for a, b in zip(timeline.samples, timeline.samples[1:]):
        if b.timer is not None and a.timer != b.timer and b.t - a.t < 1.01:
            reads.append(((a.t + b.t) / 2, int(b.timer)))
            between[round(reads[-1][0], 3)] = (a.t, b.t)
    ticks, out = clock_ticks(reads, clock), []
    split = next((i for i, (_, v) in enumerate(ticks) if v > clock.auto_len), 0)
    for i, (t, v) in enumerate(ticks):
        near = [(u, w) for u, w in (ticks[:split] if i < split else ticks[split:]) if abs(w - v) <= 10 and w != clock.teleop_len]
        if v != clock.teleop_len and len(near) > 4:
            lo, hi = between.get(t, (t - 0.5, t + 0.5))
            t = min(max(np.polyfit([w - v for _, w in near], [u for u, _ in near], 1)[1], lo), hi)
        out.append([round(float(t), 3), v])
    return out


def read_video(video, layout, timeline) -> dict:
    """The steps of a match analyzed before they were kept: one pass over its video, no model."""
    steps, clock = BoardSteps(layout), timeline.clock
    for t, frame in video.iter_frames(max(0.0, clock.start_vt - 4), clock.teleop_end_vt + 6, step=max(1, round(video.fps / 60))):
        steps.see(t, frame)
    return steps.finish(timeline)


def saved_timeline(result: dict):
    """A saved result's timeline as overlay.ScoreTimeline (None without one)."""
    from .overlay import MatchClock, ScoreSample, ScoreTimeline

    line, clock = result.get("timeline") or {}, result.get("clock") or {}
    if not line.get("t") or not {"auto_len", "teleop_len", "auto_end_vt", "teleop_end_vt"} <= clock.keys():
        return None
    timer = line.get("timer") or [None] * len(line["t"])
    clean = lambda v: np.array([-1 if s is None else s for s in v], float)  # noqa: E731
    return ScoreTimeline([ScoreSample(t=t, timer=s, blue=None, red=None) for t, s in zip(line["t"], timer)],
                         MatchClock(clock["auto_len"], clock["teleop_len"], clock["auto_end_vt"], clock["teleop_end_vt"]),
                         blue=clean(line["blue"]), red=clean(line["red"]))
