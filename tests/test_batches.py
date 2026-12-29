"""Frames looked at together: same groups every run, answers in order, and nobody left waiting."""
import threading
from concurrent.futures import CancelledError

import numpy as np
import pytest

from autoscout.pipeline import _FrameLine
from autoscout.vision.detect import Det, in_full_batches
from autoscout.workers import InBatches, InOrder


def test_batches_are_full_and_in_order():
    sizes = []
    b = InBatches("t", lambda items: sizes.append(list(items)) or [2 * i for i in items], 4)
    got = [b(i) for i in range(10)]
    b.flush()
    assert [f.result(5) for f in got] == [2 * i for i in range(10)]
    assert sizes == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    b.close()


def test_an_error_reaches_every_item_of_its_batch():
    def fail(items):
        raise ValueError("no")
    b = InBatches("t", fail, 2)
    got = [b(1), b(2)]
    for f in got:
        with pytest.raises(ValueError):
            f.result(5)
    b.close()


def test_closing_releases_a_step_that_waits_for_an_unfilled_batch():
    b, after = InBatches("t", list, 8), InOrder("after")
    waiting, seen = b("only one"), []

    def job():
        try:
            waiting.result()
        except CancelledError:
            seen.append("told")
    after(job)
    closer = threading.Thread(target=lambda: (b.close(), after.close()), daemon=True)
    closer.start(); closer.join(5)
    assert not closer.is_alive() and seen == ["told"]


def test_short_batches_are_filled_up():
    sizes = []
    assert in_full_batches(4, lambda ims: sizes.append(len(ims)) or ims, ["a", "b"]) == ["a", "b"]
    assert sizes == [4] and in_full_batches(4, None, []) == []


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("batch", [1, 8])
def test_frame_line_gives_each_frame_its_own_answers(own, batch):
    class Veto:
        def people_many(self, views):
            return [[Det(int(v[0, 0, 0]), 1, 2, 3, 0.0, "")] for v in views]

    det = lambda v, conf: [Det(int(v[0, 0, 0]), 0, 1, 1, 0.9, "red")]  # noqa: E731
    look = lambda items: [(f"panel{t}", f"seen{t}") for _, _, t in items]  # noqa: E731
    line, out = _FrameLine(det, Veto(), look, own, batch), []
    try:
        for t in range(45):  # more than waits at once, and not a whole number of batches
            im = np.full((2, 2, 3), t, np.uint8)
            line.robot_frame(t, im, None, im, "cal", lambda frame, dets, people: (dets[0].x0, people[0].x0),
                             lambda *a: out.append((a[0], *a[2:6], a[6][0].x0)))
        line.flush()
        line.tracked.wait()
    finally:
        line.close()
    assert out == [(t, f"panel{t}", (t, t), f"seen{t}", "cal", t) for t in range(45)]
