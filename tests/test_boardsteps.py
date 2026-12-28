"""When the broadcast's clock ticked and its score changed (autoscout/boardsteps.py)."""
import numpy as np

from autoscout import boardsteps as b
from autoscout.overlay import MatchClock, ScoreSample, ScoreTimeline

CLOCK = MatchClock(20, 140, 27.55, 172.33)  # 2026cmptx_f1m3's
# its board runs early and unevenly: 0.8 s early at the end of AUTO, 1.6 s early to 0.5 s late over TELEOP
TICKS = ([[7.42 + 1.0155 * i, 19 - i] for i in range(20)] + [[26.8, 140]] + [[31.76 + 1.0147 * i, 139 - i] for i in range(140)])


def timeline(step=0.5, scores=((0.0, 0, 0),)):
    ts = np.arange(4.0, 178.0, step)
    at = lambda rows, t: [q for q in rows if q[0] <= t][-1]  # noqa: E731
    samples = [ScoreSample(t=float(t), timer=at([[0, 20], *TICKS], t)[1], blue=None, red=None) for t in ts]
    red, blue = (np.array([at(scores, t)[k] for t in ts], float) for k in (1, 2))
    return ScoreTimeline(samples, CLOCK, blue=blue, red=red)


def test_every_tick_is_kept_and_a_misread_one_is_put_between_its_neighbours():
    reads = [(t, v) for t, v in TICKS]
    reads[5] = (reads[5][0], 74)  # misread
    reads[60] = (reads[60][0], None)  # not read
    ticks = b.clock_ticks(reads, CLOCK)
    assert [v for _, v in ticks] == [v for _, v in TICKS]
    assert max(abs(t - u) for (t, _), (u, _) in zip(ticks, TICKS)) < 0.02


def test_a_zero_that_was_never_up_is_not_made_up():
    """In 2025 the board goes from 0:01 straight to TELEOP's 2:15."""
    ticks = b.clock_ticks([q for q in map(tuple, TICKS) if not (q[1] == 0 and q[0] < 30)], CLOCK)
    assert [v for _, v in ticks][17:21] == [2, 1, 140, 139]


def test_readings_twice_a_second_give_the_ticks_to_a_quarter_second():
    ticks = b.coarse_ticks(timeline())
    near = {(v, t < 27): t for t, v in ticks}
    off = [abs(near[v, t < 27] - t) for t, v in TICKS if (v, t < 27) in near]
    assert len(off) >= 159 and max(off) <= 0.3 and np.mean(off) < 0.15


def test_scores_up_between_two_half_second_readings_are_kept_and_misreads_are_not():
    line = timeline(scores=[(0, 0, 0), (12.3, 7, 0), (13.4, 7, 21)])
    reads = {"red": [(5.0, 0), (12.13, 3), (12.31, 7), (90.0, 1)], "blue": [(5.0, 0), (13.4, 21), (40.0, 27)]}
    assert b.score_steps(reads, list(line.times), {"red": line.red, "blue": line.blue}, CLOCK) == [[12.13, 3, 0], [12.31, 7, 0], [13.4, 7, 21]]


def test_only_crops_that_changed_are_kept():
    class Layout:
        timer, red_score, blue_score = (10, 10, 40, 20), (60, 10, 40, 20), (110, 10, 40, 20)

    steps, frame = b.BoardSteps(Layout), np.zeros((50, 200, 3), np.uint8)
    for k in range(6):
        noisy = frame + np.random.default_rng(k).integers(0, 12, frame.shape, np.uint8)  # what compression does
        if k >= 3:
            noisy[14:26, 65:75] = 255
        steps.see(k / 60, noisy)
    assert {k: len(v) for k, v in steps.crops.items()} == {"timer": 1, "red": 2, "blue": 1}
