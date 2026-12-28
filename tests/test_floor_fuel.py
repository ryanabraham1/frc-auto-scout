"""Balls on the carpet (vision/floor_fuel.py): placed, followed and written down. No model runs."""
import numpy as np
import pytest

from autoscout.vision import camera3d, floor_fuel as ff


@pytest.fixture(scope="module")
def cam():
    return camera3d.load_event_camera("2026cmptx")


def marks(cam, spots, z=ff.R):
    px = cam.project(np.c_[spots, np.full(len(spots), z)])
    return np.c_[px, np.ones(len(px))]


def table(cam, looks, boxes=None):
    m = [marks(cam, np.array(s, float).reshape(-1, 2)) if len(s) else np.zeros((0, 3)) for s in looks]
    b = boxes or [np.zeros((0, 4))] * len(m)
    return {"t": 100 + np.arange(len(m)) / ff.HZ, "marks": np.concatenate(m), "n": np.array([len(a) for a in m]),
            "boxes": np.concatenate(b), "nb": np.array([len(a) for a in b])}


def test_a_ball_is_placed_where_it_lies(cam):
    spots = np.array([[8.0, 4.0], [6.5, 2.0], [9.7, 6.1]])
    assert np.abs(ff.on_carpet(cam, marks(cam, spots), [])[:, :2] - spots).max() < 0.01


def test_what_a_robot_carries_and_what_shows_through_a_hub_is_not_on_the_carpet(cam):
    at = np.array([[8.0, 4.0]])
    (x, y, _), = marks(cam, at)
    wide = ff.ball_width(cam, at)[0]
    assert len(ff.on_carpet(cam, marks(cam, at), [(x - 60, y - 40, x + 60, y + 50)])) == 0       # high in its box
    assert len(ff.on_carpet(cam, marks(cam, at), [(x - 60, y - 90, x + 60, y + 0.3 * wide)])) == 1  # in front of its bumper
    away = np.array(ff.HUBS[0]) - cam.centre[:2]
    behind = np.array(ff.HUBS[0]) + away / np.hypot(*away)
    assert ff.behind_hub(cam, np.array([behind, [8.27, 4.0]])).tolist() == [True, False]


def test_balls_are_followed_and_those_in_the_air_are_not(cam):
    still, looks = (7.0, 3.0), []
    for k in range(40):
        s = [still]
        if 10 <= k < 25:
            s.append((8.0 + 0.2 * (k - 10), 5.0))    # rolls at 1 m/s, then is gone
        if 30 <= k < 34:
            s.append((6.0 + 1.1 * (k - 30), 2.0))    # 5.5 m/s: flying
        looks.append(s)
    out = ff.track(table(cam, looks), cam, 100.0)
    assert out["hz"] == ff.HZ and len(out["balls"]) == 2
    a, b = out["balls"]
    assert (a[0], a[-3]) == (0, 39) and len(a) == 6 and abs(a[1] - 700) <= 2      # still: two entries say it all
    assert (b[0], b[-3]) == (10, 24) and abs(b[-2] - 1080) <= 8


def test_a_ball_behind_a_robot_is_the_same_ball_when_it_shows_again(cam):
    (x, y, _), = marks(cam, np.array([[7.0, 3.0]]))
    robot = np.array([[x - 80, y - 60, x + 80, y + 60]])
    looks = [[(7.0, 3.0)]] * 10 + [[]] * 12 + [[(7.0, 3.0)]] * 10
    hid = ff.track(table(cam, looks, [np.zeros((0, 4))] * 10 + [robot] * 12 + [np.zeros((0, 4))] * 10), cam, 100.0)
    bare = ff.track(table(cam, looks), cam, 100.0)
    assert len(hid["balls"]) == 1 and len(bare["balls"]) == 2
