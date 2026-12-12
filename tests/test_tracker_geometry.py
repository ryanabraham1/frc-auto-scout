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
