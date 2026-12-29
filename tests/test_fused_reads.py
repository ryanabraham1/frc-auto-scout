import numpy as np

from autoscout.vision import fused_reads
from autoscout.vision.tracker import RobotTracker, Tracklet


class FakeReader:
    """Every view scores the given teams' log-probabilities."""

    def __init__(self, per_view):
        self.per_view = per_view

    def view_scores(self, items, teams):
        return np.tile(np.array([self.per_view[t] for t in teams], float), (len(items), 1))


def tracker_with(n=20, reads=None, colour="red", width=200):
    tr = RobotTracker(None, None, {"red": [111, 222, 333], "blue": [444, 555, 666]})
    box = (20, 20, 20 + width, 160)
    t = Tracklet(1, obs=[(i * 0.25, 1.0, 1.0, box, colour) for i in range(n)], reads=dict(reads or {}))
    tr.done = [t]
    return tr, t


def frame_at(_t):
    return np.zeros((300, 400, 3), np.uint8)


def test_weak_frames_that_agree_add_up_to_a_read():
    tr, t = tracker_with()
    # Each view leads by only 3: the live reader's confidence would stay low, but ten views agree.
    added = fused_reads.add_fused_reads(tr, frame_at, FakeReader({111: -1.0, 222: -4.0, 333: -4.0}))
    assert added == 1 and t.reads == {111: fused_reads.READ_WEIGHT}


def test_one_overwhelming_view_cannot_make_a_read_alone():
    class OneView:
        def view_scores(self, items, teams):
            return np.array([[0.0, -40.0, -40.0], [-1.0, -1.0, -1.0]])

    frames = [(frame_at(0), (20, 20, 220, 160))] * 2
    scores = fused_reads.fused_scores(frames, [111, 222, 333], OneView())
    assert scores[111] - scores[222] == 2 * fused_reads.FRAME_CLIP < fused_reads.MARGIN


def test_a_clear_read_or_a_short_tracklet_is_left_alone():
    strong = FakeReader({111: 0.0, 222: -9.0, 333: -9.0})
    tr, t = tracker_with(reads={222: 1.5})
    assert fused_reads.add_fused_reads(tr, frame_at, strong) == 0 and t.reads == {222: 1.5}
    tr, t = tracker_with(n=fused_reads.MIN_OBS - 1)
    assert fused_reads.add_fused_reads(tr, frame_at, strong) == 0 and t.reads == {}


def test_a_weak_read_can_be_joined_by_a_fused_read():
    tr, t = tracker_with(reads={222: 0.4})
    fused_reads.add_fused_reads(tr, frame_at, FakeReader({111: 0.0, 222: -9.0, 333: -9.0}))
    assert t.reads == {222: 0.4, 111: fused_reads.READ_WEIGHT}


def test_candidates_follow_the_bumper_colour():
    tr, t = tracker_with(colour="blue")
    fused_reads.add_fused_reads(tr, frame_at, FakeReader({444: 0.0, 555: -9.0, 666: -9.0}))
    assert list(t.reads) == [444]


def test_narrow_boxes_are_not_views():
    _, t = tracker_with(width=fused_reads.MIN_BOX_W - 1)
    assert fused_reads.best_views(t) == []


def test_views_are_the_largest_and_spread_out():
    t = Tracklet(1, obs=[(0.0, 0, 0, (0, 0, 50, 50), "red"), (0.1, 0, 0, (0, 0, 40, 40), "red"),
                         (0.5, 0, 0, (0, 0, 30, 30), "red")])
    assert [o[0] for o in fused_reads.best_views(t)] == [0.0, 0.5]


def test_a_lead_over_views_that_show_no_number_is_not_a_read():
    """With nothing legible the scores still rank the teams, and ten views of that add up to a wide lead."""
    tr, t = tracker_with()
    assert fused_reads.add_fused_reads(tr, frame_at, FakeReader({111: -12.0, 222: -15.0, 333: -15.0})) == 0
    assert t.reads == {}


def test_a_read_between_two_look_alike_numbers_is_declined():
    """The recognizer's own text decides nothing when it is as close to another roster number."""
    from autoscout.vision.bumper_ocr import lookalike

    roster = ["2102", "401", "4191"]
    assert lookalike("491", roster, 1)  # one edit from 401 and from 4191
    assert not lookalike("401", roster, 1) and not lookalike("4191", roster, 2)
    assert not lookalike("", roster, 1) and not lookalike("ARMY", roster, 1)


def test_views_read_in_one_pass_give_the_same_evidence():
    """Cut from one run through the video, a view is enlarged to the very picture a whole frame gives, at an edge too."""
    rng = np.random.default_rng(1)
    film = {i * 0.25: rng.integers(0, 256, (300, 400, 3), dtype=np.uint8) for i in range(20)}

    class Film:
        def iter_at(self, times):
            for t in sorted(times):
                if t != 1.0:  # a frame the video does not have
                    yield t, film[t]

    seen: list = []

    class Watching(FakeReader):
        def view_scores(self, items, teams):
            seen.append(items)
            return super().view_scores(items, teams)

    score = Watching({111: -1.0, 222: -9.0, 333: -9.0, 444: -20.0, 555: -20.0, 666: -20.0})
    got = []
    for views in (None, fused_reads.ViewReader(Film())):
        tr, t = tracker_with()
        t.obs = [(o[0], *o[1:3], (3.0 + 12 * k, 2.0 + 9 * k, 160.0 + 12 * k, 120.0 + 9 * k), "red") for k, o in enumerate(t.obs)]
        got.append((fused_reads.add_fused_reads(tr, lambda s: film[s] if s != 1.0 else None, score, views), t.reads))
    assert got[0] == got[1] and got[0][0] == 1
    assert len(seen[0]) == len(seen[1]) > 3
    for (a, box), (b, other) in zip(*seen):
        assert box == other and np.array_equal(a, b)
