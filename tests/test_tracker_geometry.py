"""Wide-shot box geometry checks in the tracker that use the event's 3D camera (2025casj)."""
import numpy as np

from autoscout.field import Calibration, FieldModel
from autoscout.vision import camera3d
from autoscout.vision import tracker as trk
from autoscout.vision.detect import Det


def _box(cam, x, y, half=0.45, tall=0.6, widen=1.0):
    q = cam.project([[x + dx, y + dy, z] for dx in (-half, half) for dy in (-half, half) for z in (0.0, tall)])
    cx, w = (q[:, 0].min() + q[:, 0].max()) / 2, np.ptp(q[:, 0]) * widen
    return Det(cx - w / 2, q[:, 1].min(), cx + w / 2, q[:, 1].max(), 0.4, "blue")


def test_a_box_too_big_to_be_one_robot_is_rejected():
    cal = Calibration.load("2025casj")
    tr = trk.RobotTracker(cal, FieldModel.load(2025), {"red": [1, 2, 3], "blue": [4, 5, 6]})
    cam = camera3d.load_event_camera("2025casj")
    for x, y in ((8.8, 2.0), (3.0, 6.5), (14.0, 1.0)):
        assert tr._robot_sized(_box(cam, x, y))  # a bumpered robot, wherever it stands
        assert tr._robot_sized(_box(cam, x, y, tall=1.9))  # one with its elevator up
        assert not tr._robot_sized(_box(cam, x, y, widen=4.0))  # people and a table at the rail in one box


def test_deepen_moves_floor_points_away_from_the_camera():
    cam = camera3d.load_event_camera("2025casj")
    p = np.array([[8.8, 2.0], [3.0, 6.5]])
    q = trk.deepen(p, cam, 0.4)
    c = np.asarray(cam.centre)[:2]
    assert np.allclose(np.linalg.norm(q - p, axis=1), 0.4)
    assert (np.linalg.norm(q - c, axis=1) > np.linalg.norm(p - c, axis=1)).all()
    assert np.allclose(trk.deepen(p, cam, 0.0), p) and np.allclose(trk.deepen(p, None, 0.4), p)


def test_saved_tracks_move_to_the_events_current_depth(monkeypatch):
    rows = {"blue0": [(1.0, 8.8, 2.0, True, None), (1.1, 3.0, 6.5, False, None)]}
    monkeypatch.setattr(trk, "FOOT_DEPTH", 0.4)
    moved = trk.at_event_depth(rows, "2025casj", had=0.1)  # saved at 0.1 m, the event now uses 0.4 m
    d = [np.hypot(a[1] - b[1], a[2] - b[2]) for a, b in zip(rows["blue0"], moved["blue0"])]
    assert np.allclose(d, 0.3) and moved["blue0"][0][3:] == (True, None)
    assert trk.at_event_depth(rows, "2025casj", had=0.4) is rows  # already there: untouched


def test_a_thin_box_on_a_robots_side_is_part_of_it():
    # 2025casj qm58: a robot's full box and a thin box around its tall side panel, standing on the same line.
    # As two robots 0.3 m apart they cut each other's tracklets every frame and the robot vanished.
    from autoscout.vision.detect import Det
    from autoscout.vision.tracker import drop_part_boxes

    full = Det(591, 339, 690, 437, 0.68, "blue")
    side = Det(654, 328, 690, 439, 0.26, "blue")
    assert drop_part_boxes([full, side]) == [full]
    # a robot beside it, or one further back (standing higher in the shot), is its own robot
    beside = Det(700, 340, 795, 438, 0.6, "blue")
    behind = Det(640, 300, 680, 380, 0.5, "blue")
    assert drop_part_boxes([full, beside, behind]) == [full, beside, behind]


def test_gap_fill_goes_round_a_reef_not_through_it():
    # 2025casj qm2: faint boxes beside 1323 filled 751's gap as if 751 drove 3 m through the REEF and back
    from types import SimpleNamespace

    from autoscout.vision.tracker import RobotTracker

    trk = SimpleNamespace(fm=SimpleNamespace(elements={"reef": {"solid": True, "radius": 0.9, "center": (4.5, 4.0)}}))
    way = RobotTracker._way_round.__get__(trk)
    assert way((2.0, 1.0), (2.0, 2.0)) == 1.0  # clear of the REEF: straight
    straight = float(np.hypot(5.7 - 3.9, 5.4 - 2.8))
    assert way((5.7, 5.4), (3.9, 2.8)) > straight + 0.5  # across it: the way round
