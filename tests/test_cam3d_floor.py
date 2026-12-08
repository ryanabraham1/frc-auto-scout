"""Robots mapped to the floor through the event's 3D AprilTag camera (pipeline.CAM3D_FLOOR)."""
import numpy as np

from autoscout import config, pipeline
from autoscout.field import Calibration
from autoscout.vision import camera3d

EVENT = "2025casj"


def _cal_cam():
    cal = Calibration.load(EVENT)
    cam = camera3d.load_event_camera(EVENT)
    return cal, cam


def _floor_pixels(cam, n=30):
    """Pixels of floor points well inside the wide shot."""
    xs, ys = np.meshgrid(np.linspace(2, 15, 6), np.linspace(1.5, 6.5, 5))
    G = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)][:n]
    return G[:, :2], cam.project(G)


def test_the_camera_maps_the_floor_and_back():
    cal, cam = _cal_cam()
    G, px = _floor_pixels(cam)
    c = pipeline._with_floor(cal, cam)
    assert np.allclose(c.to_field(px), G, atol=1e-6)
    assert np.allclose(c.to_image(G), px, atol=1e-4)
    assert c.to_field([]).shape == (0, 2) and c.to_image([]).shape == (0, 2)
    # without the camera the clicked homography is used, and it does not agree exactly
    assert not np.allclose(cal.to_field(px), G, atol=0.05)


def test_pixels_the_camera_cannot_map_keep_the_homography():
    cal, cam = _cal_cam()
    c = pipeline._with_floor(cal, cam)
    sky = np.array([[960.0, -3000.0]])  # far above the horizon
    assert np.allclose(c.to_field(sky), cal.to_field(sky))


def test_a_scaled_calibration_keeps_its_camera():
    cal, cam = _cal_cam()
    G, px = _floor_pixels(cam)
    small = pipeline._with_floor(cal, cam).scaled((1280, 720))
    assert small.cam is not None
    assert np.allclose(small.to_field(px * (1280 / 1920)), G, atol=1e-6)


def test_no_camera_without_a_tag_confirming_the_picture(monkeypatch):
    monkeypatch.setattr(pipeline, "CAM3D_FLOOR", {2025})
    assert pipeline._floor_camera(EVENT, 2025, [0.0, 0.0, 0], (1920, 1080)) is None
    assert pipeline._floor_camera(EVENT, 2025, None, (1920, 1080)) is None
    assert pipeline._floor_camera(EVENT, 2026, [1.0, 2.0, 3], (1920, 1080)) is None  # season not switched on
    cam = pipeline._floor_camera(EVENT, 2025, [1.0, 2.0, 3], (1920, 1080))
    assert cam is not None and np.isclose(cam.cx, camera3d.load_event_camera(EVENT).cx + 1.0)


def test_saved_positions_are_remapped_when_the_floor_mapping_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)  # no cached shifts from a real data folder
    cal, cam = _cal_cam()
    G, px = _floor_pixels(cam, n=3)
    feet = [(float(x), float(y)) for x, y in px]
    boxes = [[x - 30, y - 60, x + 30, y] for x, y in feet]
    hom = cal.to_field(feet)
    tracks = {"blue0": [(float(i), float(p[0]), float(p[1]), True, b) for i, (p, b) in enumerate(zip(hom, boxes))]}
    old = {"calibration": {"view": list(cal.view), "points": {k: list(v) for k, v in cal.points.items()},
                           "frame_size": [1920, 1080]},
           "cam3d_shift": [0.0, 0.0, 4]}

    monkeypatch.setattr(pipeline, "CAM3D_FLOOR", {2025})
    c, out = pipeline._refloor("2025casj_qm1", EVENT, 2025, old, cal, tracks, cal)
    assert c.cam is not None and old["calibration"]["floor"] == "cam3d"
    assert np.allclose([r[1:3] for r in out["blue0"]], G, atol=1e-6)
    assert np.allclose([r[1:3] for r in old["raw_tracks"]["blue0"]], G, atol=1e-3)
    # already mapped that way: nothing changes
    c2, again = pipeline._refloor("2025casj_qm1", EVENT, 2025, old, cal, out, cal)
    assert again is out

    # switched off: back to the clicked mapping
    monkeypatch.setattr(pipeline, "CAM3D_FLOOR", set())
    c3, back = pipeline._refloor("2025casj_qm1", EVENT, 2025, old, cal, out, cal)
    assert c3.cam is None and old["calibration"]["floor"] == "homography" and "cam3d_shift" not in old["calibration"]
    assert np.allclose([r[1:3] for r in back["blue0"]], hom, atol=1e-6)


def _reef_cams():
    from autoscout.vision import coral_track
    return coral_track.load_cameras(config.EVENTS_DIR / f"{EVENT}_reef_cams.json")


def _tags_seen_by(cam, origin, ids, offset=(0.0, 0.0)):
    from autoscout.vision import field3d as F
    return {t: F.project(cam, camera3d.tag_corners(2025, t)) + np.array(origin, float) + np.array(offset)
            for t in ids}


def test_closeup_tags_are_offsets_from_the_solved_camera(monkeypatch):
    from autoscout.vision import camera3d as c3, coral_track
    cams = _reef_cams()
    cam, origin = cams["red"]
    monkeypatch.setattr(c3, "observe_tags", lambda frames, region, min_seen=2: _tags_seen_by(cam, origin, [1, 2], (14.0, -6.0)))
    out = coral_track.closeup_tags([None] * 8, {"red": cams["red"]})
    assert out == {"red": {"1": [14.0, -6.0], "2": [14.0, -6.0]}}


def _event(offset, n=8):
    return [{"red": {"1": [offset[0] + 0.5 * (i % 3), offset[1]], "2": [offset[0], offset[1] - 0.4 * (i % 2)]}}
            for i in range(n)]


def test_a_refitted_closeup_that_stayed_put_is_kept():
    from autoscout.vision import coral_track
    # a camera refitted to coral sits ~15 px off its tags in every match: that is not a move
    moved, px = coral_track.closeup_moved({"red": {"1": [15.0, -6.0], "2": [15.5, -6.2]}}, _event((15.0, -6.0)))["red"]
    assert not moved and px < 2


def test_a_bumped_closeup_is_flagged():
    from autoscout.vision import coral_track
    moved, px = coral_track.closeup_moved({"red": {"1": [45.0, 6.0], "2": [44.0, 7.0]}}, _event((15.0, -6.0)))["red"]
    assert moved and px > 30


def test_early_in_an_event_only_a_gross_miss_counts():
    from autoscout.vision import coral_track
    few = _event((15.0, -6.0), n=2)
    assert coral_track.closeup_moved({"red": {"1": [20.0, -6.0]}}, few)["red"][0] is False
    assert coral_track.closeup_moved({"red": {"1": [60.0, 20.0]}}, few)["red"][0] is True


def test_no_tags_means_the_closeup_is_kept():
    from autoscout.vision import coral_track
    assert coral_track.closeup_moved({"red": {}, "blue": {}}, _event((0, 0))) == {"red": (False, None), "blue": (False, None)}


def test_analysis_drops_only_the_moved_closeup(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    for i, d in enumerate(_event((15.0, -6.0))):
        (tmp_path / f"2025casj_qm{i + 10}_closeup.json").write_text(json.dumps(d))
    (tmp_path / "2025casj_qm1_closeup.json").write_text(json.dumps({"red": {"1": [45.0, 6.0]}, "blue": {}}))
    assert pipeline._moved_closeups("2025casj_qm1") == {"red"}
    assert pipeline._moved_closeups("2025casj_qm10") == set()
    assert pipeline._moved_closeups("2025casj_qm99") == set()  # never checked
