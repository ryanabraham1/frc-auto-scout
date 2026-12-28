"""Robot headings: looks taken from pictures, joined over time (autoscout/vision/headings.py)."""
import numpy as np
import pytest

from autoscout.replay import _headings
from autoscout.vision import camera3d, headings as H
from autoscout.vision.detect import Det

CAM = camera3d.load_event_camera("2026cur")


def looks_of(rows):
    """rows: (t, cam, blue, x, y, az, heading in field degrees, sharpness of the angle, share on the true front)"""
    p = np.zeros((len(rows), H.NB))
    for i, (*_, az, deg, front) in enumerate(rows):
        k = int(round(((deg - az) % 360) / 3)) % H.NB
        for z in range(4):
            p[i, (k + 30 * z) % H.NB] = front if z == 0 else (1 - front) / 3
    c = list(zip(*rows))
    return {"t": np.array(c[0], float), "cam": np.array(c[1], np.uint8), "blue": np.array(c[2], bool),
            "x": np.array(c[3], np.float32), "y": np.array(c[4], np.float32), "az": np.array(c[5], np.float32),
            "p": np.rint(np.sqrt(p) * 255).astype(np.uint8)}


def drive(turn_dps, n=100, front=0.9):
    rows, track = [], []
    for i in range(n):
        t, x = i / 5, 2 + 0.1 * i
        rows.append((t, 0, True, x, 4.0, 90.0, (30 + turn_dps * t) % 360, front))
        track.append((t, x, 4.0, True, None))
    return rows, {"blue0": track, "red0": [(r[0], r[1], 4.3, True, None) for r in track]}


def test_a_turning_robot_is_followed():
    rows, tracks = drive(40)
    out = H.track(looks_of(rows), tracks, {"blue0": 188}, "2026xx", 0.0, 19.8)
    assert list(out["robots"]) == ["blue0"]  # the red robot beside it gets none of the blue one's looks
    deg = np.array(out["robots"]["blue0"]["deg"], float)
    want = (30 + 40 * np.arange(len(deg)) / 5) % 360
    assert np.abs(H.wrap180(deg - want))[2:-2].max() < 9
    assert out["robots"]["blue0"]["sure"][50] == "f"  # 188's front is known


def test_the_front_of_an_unknown_robot_is_never_called_sure():
    rows, tracks = drive(40)
    sure = H.track(looks_of(rows), tracks, {"blue0": 99999}, "2026xx", 0.0, 19.8)["robots"]["blue0"]["sure"]
    assert "f" not in sure and "a" in sure


def test_no_look_no_heading():
    rows, tracks = drive(0)
    rows = [r for r in rows if not 8 <= r[0] < 12]
    out = H.track(looks_of(rows), tracks, {}, "2026xx", 0.0, 19.8)["robots"]["blue0"]
    assert out["deg"][50] is None and out["sure"][50] == "-" and out["deg"][20] is not None


def test_two_robots_of_a_colour_side_by_side_get_no_look():
    rows, tracks = drive(0)
    tracks["blue1"] = [(t, x, y + 0.4, o, b) for t, x, y, o, b in tracks["blue0"]]
    assert not H.track(looks_of(rows), tracks, {}, "2026xx", 0.0, 19.8)["robots"]


def test_the_pictures_are_cut_at_one_scale():
    """A robot's box, whatever its distance: the bumper point is at one place of a picture of one scale."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    looks = H.Looks(CAM, "cpu")
    for x, y in ((3.0, 2.0), (8.0, 4.0), (13.0, 7.0)):
        away = np.array([x, y]) - CAM.centre[:2]
        away /= np.hypot(*away)
        spot = np.array([[*(np.array([x, y]) + H.BEHIND_FOOT * away), H.Z_POINT]])
        frame[:] = 0
        u, v = CAM.project(spot)[0]
        frame[int(v) - 2: int(v) + 3, int(u) - 2: int(u) + 3] = 255
        a, b = CAM.project([[x, y, 0.0]])[0]
        looks.add(1.0, frame, [Det(a - 40, b - 60, a + 40, b, 0.9, "red")], (0, 0, 1920, 704))
        tile = looks.wait[-1][8]
        where = np.array(np.nonzero(tile[..., 0] > 60)).mean(1)
        assert where == pytest.approx([H.TILE_CY, H.TILE_CX], abs=2)
        assert np.hypot(looks.wait[-1][3] - spot[0, 0], looks.wait[-1][4] - spot[0, 1]) < 0.01


def test_the_network_runs_and_a_mirrored_picture_gives_the_mirrored_heading():
    rng = np.random.default_rng(1)
    tiles = rng.integers(0, 255, (6, H.TILE_H, H.TILE_W, 3), np.uint8)
    wide = np.array([True, True, True, False, False, False])
    p = H.look(tiles, np.full(6, 20.0), np.full(6, 90.0), wide, "cpu")
    q = H.look(tiles[:, :, ::-1].copy(), np.full(6, 20.0), np.full(6, 90.0), wide, "cpu")
    assert p.sum(1) == pytest.approx(np.ones(6), abs=1e-4)
    assert q == pytest.approx(p[:, (-np.arange(H.NB)) % H.NB], abs=1e-4)


def test_headings_are_exported_by_robot_also_when_a_slot_changes_hands():
    result = {"clock": {"auto_end_vt": 30.0, "auto_len": 20.0}, "identity": {"red0": 111},
              "identity_timeline": {"red0": [[0, 9.0, 222], [9.0, 99, 111]]},
              "headings": {"hz": 5, "t0": 8.0, "robots": {"red0": {"deg": [10, 11, None, 13, 14, 15, 16], "sure": "af-uaaa"}}}}
    out = _headings(result)
    assert out["robots"]["frc222"] == {"k0": -10, "deg": [10, 11, None, 13, 14, None, None], "sure": "af-ua--"}
    assert out["robots"]["frc111"]["deg"][5:] == [15, 16]
    assert _headings({"clock": result["clock"]}) is None
