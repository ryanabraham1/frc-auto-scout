import numpy as np
import pytest

from autoscout.vision import small_reader as sr


def certain(number: str) -> np.ndarray:
    """Digit places that say `number` and little else."""
    lp = np.full((1, sr.DIGITS, 11), np.log(0.01))
    for k in range(sr.DIGITS):
        lp[0, k, int(number[k]) if k < len(number) else sr.END] = np.log(0.9)
    return lp


@pytest.mark.parametrize("number", ["8", "254", "4191", "10644"])
def test_a_number_beats_its_neighbours_whatever_its_length(number):
    teams = [8, 254, 401, 4191, 1064, 10644]
    scores = sr.number_scores(certain(number), teams)[0]
    assert teams[int(scores.argmax())] == int(number)
    assert list(sr.SmallReader.decide(scores, teams)) == [int(number)]


def test_no_read_when_nothing_is_likely_or_two_teams_are():
    assert sr.SmallReader.decide(np.array([-9.0, -20.0]), [254, 1678]) == {}  # below FLOOR
    assert sr.SmallReader.decide(np.array([-0.7, -0.9]), [401, 4191]) == {}  # no clear lead
    assert sr.SmallReader.decide(np.array([np.nan, np.nan]), [401, 4191]) == {}  # too small to look at


def test_a_box_too_small_or_outside_the_picture_is_not_read():
    frame = np.zeros((100, 100, 3), np.uint8)
    assert sr.strip(frame, (10, 10, 14, 14)) is None
    assert sr.strip(frame, (-50, -50, -20, -20)) is None
    assert sr.strip(frame, (10, 10, 60, 60)).shape == (sr.H, sr.W, 3)


@pytest.mark.skipif(not sr.available(), reason="weights not here")
def test_the_shipped_weights_load():
    assert sr.digit_logprobs([np.zeros((sr.H, sr.W, 3), np.uint8)]).shape == (1, sr.DIGITS, 11)
