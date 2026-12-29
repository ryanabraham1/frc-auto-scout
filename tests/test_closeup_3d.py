"""Close-up robots placed through solved cameras, on whatever map the wide shot uses."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autoscout import pipeline
from autoscout.field import Calibration
from autoscout.vision import camera3d as c3, fusion, multicam as mc
from autoscout.vision.aux_views import AuxViewNormalizer
from autoscout.vision.detect import Det


def _camera(centre, look, f, cx, cy, k1=0.0, size=(1920, 1080), div=0.0):
    z = np.subtract(look, centre) / np.linalg.norm(np.subtract(look, centre))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return c3.Camera(f, cx, cy, k1, cv2.Rodrigues(R)[0].ravel(), -R @ np.asarray(centre, float), size, div=div)


WIDE = _camera((8.7, -9.0, 4.7), (8.7, 4.0, 0.0), 1290, 960, 320)
CLOSE = _camera((8.4, 4.0, 2.1), (4.5, 4.0, 0.7), 700, 480, 950, div=-0.6)


def _bent_map():
    """A wide-shot floor map that is right in the middle of the field and off in the corners."""
    true = np.array([(4.5, 4.0), (13.0, 4.0), (8.8, 1.0), (8.8, 7.0)])
    off = true + [(0.0, 0.1), (-0.1, 0.0), (0.2, -0.5), (0.1, 0.4)]
    px = WIDE.project(np.c_[true, np.zeros(4)])
    cal = Calibration(event_key="none", year=2025, view=(0, 200, 1920, 430), points={})
    cal.H = cv2.findHomography(px, off)[0]
    return cal


def _closeup_box(mid):
    """The box CLOSE shows of a robot whose middle is at `mid`: its bottom is the robot's nearest edge."""
    c = CLOSE.centre[:2]
    a = np.asarray(mid, float) - mc.ROBOT_HALF * (np.asarray(mid) - c) / np.linalg.norm(np.asarray(mid) - c)
    px = CLOSE.project([[*a, 0.0]])[0]
    return (px[0] - 40, px[1] - 60, px[0] + 40, px[1])


def _wide_spot(cal, mid):
    """Where the wide shot's map puts that robot: the floor under its edge nearest the wide camera."""
    u = np.asarray(mid, float) - WIDE.centre[:2]
    edge = np.asarray(mid) - mc.ROBOT_HALF * u / np.linalg.norm(u)
    return cal.to_field(WIDE.project([[*edge, 0.0]]))[0]


@pytest.mark.parametrize("mid", [(3.0, 2.0), (2.6, 5.8), (5.5, 6.0), (6.0, 2.6)])
def test_a_closeup_robot_lands_where_the_wide_shots_own_map_has_it(mid):
    cal = _bent_map()
    want = _wide_spot(cal, mid)
    got = fusion.place(fusion.SolvedView(CLOSE, WIDE, cal), _closeup_box(mid))
    assert np.allclose(got, want, atol=0.02)
    # a map that is off by more than the placement rule allows would lose the robot otherwise
    deep = fusion.place(fusion.SolvedView(CLOSE, WIDE, cal, depth=0.3), _closeup_box(mid))
    assert np.linalg.norm(np.subtract(deep, got)) == pytest.approx(0.3, abs=1e-6)


def test_a_box_that_ends_above_the_floor_has_no_place():
    view = fusion.SolvedView(CLOSE, WIDE, _bent_map())
    assert view.place((400, 600, 500, 660)) is None  # ends above the horizon
    fused = SimpleNamespace(aux_boxes=[[1.0, "v", 400, 600, 500, 660, "blue", 1, 0.9]], field=None, tracks={"blue0": []}, _ts={})
    assert fusion.fuse_tracks(fused, {"v": view}) == 0


def test_an_events_solved_closeups_follow_the_matchs_framing():
    base = Calibration.load("2025casj")
    views = fusion.solved_views("2025casj", base)
    assert set(views) == {"blue_reef", "red_reef"}
    moved = Calibration(event_key="2025casj", year=2025, view=base.view, points={k: (x + 3, y + 5) for k, (x, y) in base.points.items()})
    box = (300, 850, 400, 980)
    after = fusion.solved_views("2025casj", moved)["blue_reef"]
    assert after.wide.cx - views["blue_reef"].wide.cx == pytest.approx(3.0)
    assert np.allclose(after.place(box), views["blue_reef"].place(box), atol=0.03)  # same field spot, however it is framed
    # another picture size: the cameras say nothing about it, the fitted homographies stay
    other = Calibration(event_key="2025casj", year=2025, view=(0, 133, 1280, 286), points=base.points, frame_size=(1280, 720))
    assert fusion.solved_views("2025casj", other) == {}


def test_the_switch_goes_back_to_the_fitted_homography(monkeypatch):
    base = Calibration.load("2025casj")
    assert all(isinstance(v, fusion.SolvedView) for v in pipeline.closeup_maps("2025casj", base).values())
    monkeypatch.setattr(pipeline, "CLOSEUP_3D", False)
    assert all("H" in v for v in pipeline.closeup_maps("2025casj", base).values())


def test_saved_close_up_cameras_show_the_tags_where_they_were_seen():
    for name in ("blue_reef", "red_reef"):
        cam = c3.load_event_camera("2025casj", name)
        for tag, px in c3.reference_tags("2025casj", name).items():
            assert np.linalg.norm(cam.project(c3.tag_corners(2025, tag)) - px, axis=1).max() < 2.0


def test_saved_close_up_lenses_hold_to_the_panels_corners():
    """A k1 lens fitted to the same tags folded 442 px out: robots near a panel's sides landed metres away."""
    for name in ("blue_reef", "red_reef"):
        cam = c3.load_event_camera("2025casj", name)
        x0, y0, x1, y1 = c3.view_spec("2025casj", name)["region"]
        assert cam.covers((x0, y0, x1, y1))
        px = np.array([(x, y) for x in np.linspace(x0, x1 - 1, 25) for y in np.linspace(870, y1 - 1, 9)])
        floor = cam.floor(px)
        assert np.allclose(cam.project(np.c_[floor, np.zeros(len(px))]), px, atol=1e-3)


# feet of the guardrail panels in configs/events/2025casj_ref.jpg, full-frame px: 343 to 469 px from the lens's middle
GUARDRAIL = [(141, 914), (75, 957), (14, 1015), (887, 938), (940, 984)]


def test_the_guardrail_runs_to_the_panels_edge_in_the_event_still():
    """The foot of the guardrail, read off configs/events/2025casj_ref.jpg far outside the tags."""
    cam = c3.load_event_camera("2025casj", "blue_reef")
    for px in GUARDRAIL:
        y = cam.floor([px])[0, 1]
        assert min(abs(y), abs(y - 8.052)) < 0.3  # the rail stands a little outside the field's edge


def test_a_folding_lens_says_so_and_gives_no_position_past_the_fold():
    cam = _camera((8.4, 4.0, 2.1), (4.5, 4.0, 0.7), 660, 480, 950, -0.33)
    assert not cam.covers((0, 645, 960, 1080)) and cam.covers((200, 800, 760, 1080))
    inside, past = (480 + cam.reach - 6, 950), (480 + cam.reach + 6, 950)
    spot = cam.floor([inside, past])
    assert np.isnan(spot[1]).all()
    assert np.allclose(cam.project([[*spot[0], 0.0]])[0], inside, atol=0.01)  # five rounds of cv2 miss by 10 px and more
    assert np.isfinite(cam.rays([past])[1]).all()


def test_two_cameras_of_one_make_are_solved_from_few_tags():
    centres = {"blue": (480, 830), "red": (1440, 830)}
    true = {"blue": _camera((8.4, 4.0, 2.1), (4.5, 4.0, 0.7), 700, 480, 950, div=-0.6),
            "red": _camera((9.2, 4.0, 2.1), (13.1, 4.0, 0.7), 700, 1440, 950, div=-0.6)}
    tags = {"blue": (12, 13, 21, 22), "red": (1, 2, 9, 10, 11)}
    obs = {n: {i: true[n].project(c3.tag_corners(2025, i)) for i in tags[n]} for n in true}
    rough = {n: _camera(c.centre + [0.2, 0.1, -0.1], (4.5 if n == "blue" else 13.1, 4.1, 0.8), 610, *centres[n]) for n, c in true.items()}
    got = c3.solve_same_lens(obs, centres, (1920, 1080), 2025, rough)
    for n, c in true.items():
        assert np.allclose(got[n].centre, c.centre, atol=0.02)
        assert got[n].div == pytest.approx(-0.6, abs=0.02) and got[n].cy == pytest.approx(950, abs=3)
    assert c3.solve_same_lens({"blue": obs["blue"]}, centres, (1920, 1080), 2025, rough) is None


def test_robot_panels_run_down_to_where_the_picture_ends(monkeypatch):
    base = Calibration.load("2025casj")
    video = SimpleNamespace(width=1920, height=1080)
    assert pipeline.closeup_rects(base, video) == {"blue_reef": [0, 645, 960, 435], "red_reef": [960, 645, 960, 435]}
    small = SimpleNamespace(width=1280, height=720)
    assert pipeline.closeup_rects(base, small) == pipeline._scaled_views(base, small)
    monkeypatch.setattr(pipeline, "TALL_CLOSEUPS", False)
    assert pipeline.closeup_rects(base, video) == pipeline._scaled_views(base, video)
    # every other event's panels already end where its solved pictures do
    monkeypatch.setattr(pipeline, "TALL_CLOSEUPS", True)
    for event in ("2025cmptx", "2026cc", "2026cosp", "2026hop", "2026mttd", "2026cur"):
        cal = Calibration.load(event)
        assert pipeline.closeup_rects(cal, video) == pipeline._scaled_views(cal, video)


def test_taller_panels_move_with_a_relaid_out_frame_and_leave_the_panels_alone():
    rng = np.random.default_rng(12)
    reference = rng.integers(0, 256, (340, 1200, 3), dtype=np.uint8)
    views = {"blue_reef": (0, 60, 600, 240), "red_reef": (600, 60, 600, 240)}
    frame = rng.integers(0, 256, reference.shape, dtype=np.uint8)
    frame[60:, :350], frame[60:, 850:] = reference[60:, 100:450], reference[60:, 700:1050]
    frame[60:, 350:354] = frame[60:, 846:850] = (255, 0, 255)
    plain = AuxViewNormalizer(reference, views)(frame)
    tall = AuxViewNormalizer(reference, views, {"blue_reef": 280, "red_reef": 280})(frame)
    assert np.array_equal(plain[:300], tall[:300])
    for x in (160, 760):
        # noise pixels: rows that did not move with the panel would differ by about 85
        assert np.abs(tall[300:338, x:x + 150].astype(float) - reference[300:338, x:x + 150]).mean() < 20
    assert not tall[300:, :90].any() and np.array_equal(tall[300:340, 610:690] * 0, tall[300:340, 610:690])


def test_a_foot_behind_a_caption_is_placed_by_the_robots_width():
    view = mc.View("blue_reef", CLOSE, (0, 645, 960, 435), covers=((623, 1015, 674, 50),))
    d = Det(700, 900, 800, 1016, 0.9, "blue")
    bottom, hidden = mc.near_edge(CLOSE, d.foot), view.robot(d)
    assert hidden is not None and np.allclose(hidden[0], mc.by_width(CLOSE, d)[0])
    # the caption's edge is not where it stands: it is no farther than that, and trusted less
    away = lambda p: np.hypot(*(p - CLOSE.centre[:2]))  # noqa: E731
    assert away(hidden[0]) <= away(bottom[0]) + 1e-6 and hidden[1] > away(hidden[0])
    assert view.robot(Det(600, 900, 960, 1016, 0.9, "blue")) is None  # cut off at the side as well
    assert view.robot(Det(300, 900, 400, 1016, 0.9, "blue")) is not None


def test_a_hidden_foot_is_followed_to_the_bumpers_lowest_edge_except_in_2025():
    d = Det(700, 900, 800, 1016, 0.9, "blue")
    away = lambda low: np.hypot(*(mc.by_width(CLOSE, d, low=low)[0] - CLOSE.centre[:2]))  # noqa: E731
    end = lambda low: np.hypot(*(CLOSE.floor([d.foot], low)[0] - CLOSE.centre[:2]))  # noqa: E731
    # the answer is the mean of two distances, and only the one the box's bottom gives comes nearer
    assert away(mc.BUMPER_LOW) < away(0.0)
    assert away(0.0) - away(mc.BUMPER_LOW) <= end(0.0) - end(mc.BUMPER_LOW) + 1e-9
    for event, view, low in (("2025casj", "blue_reef", 0.0), ("2026hop", "blue_hub", mc.BUMPER_LOW)):
        cam = mc.camera3d.load_event_camera(event, view)
        aims = {view: [{"t": 0.0, "f": cam.f, "rvec": list(cam.rvec), "tvec": list(cam.tvec)}]}
        assert mc.load_views(event, {view: (0, 645, 960, 435)}, (1920, 1080), aims)[0].low == low


def test_a_robot_only_the_closeup_sees_joins_the_wide_shots_map():
    cal, mid = _bent_map(), (2.6, 5.8)
    view = mc.View("blue_reef", CLOSE, (0, 645, 960, 435))
    maps = {"blue_reef": fusion.SolvedView(CLOSE, WIDE, cal)}
    d = Det(*_closeup_box(mid), 0.8, "blue")
    seen = mc.closeup_sightings([view], {"blue_reef": [d]}, [], [], WIDE.centre, maps)
    assert np.allclose(seen[0].field, _wide_spot(cal, mid), atol=0.02)
    wide = Det(500, 300, 580, 360, 0.5, "blue")  # the same robot in the wide shot: one sighting, not two
    again = Det(*_closeup_box(mid), 0.8, "blue")
    assert mc.closeup_sightings([view], {"blue_reef": [again]}, [wide], [_wide_spot(cal, mid)], WIDE.centre, maps) == []
    assert wide.conf == 0.8


def test_a_fixed_camera_is_not_measured_again(monkeypatch):
    monkeypatch.setattr(c3, "detect_tags", lambda *a, **k: pytest.fail("looked for tags"))
    rects = {"blue_reef": [0, 645, 960, 435], "red_reef": [960, 645, 960, 435]}
    aims = mc.measure_aims("2025casj", rects, [], 2025)
    views = mc.load_views("2025casj", rects, (1920, 1080), aims)
    assert [v.name for v in views] == ["blue_reef", "red_reef"] and all(v.covers for v in views)
    assert np.allclose(views[0].cam.centre, c3.load_event_camera("2025casj", "blue_reef").centre)


def test_a_match_saved_before_close_up_tracking_keeps_the_homography():
    from autoscout.field import Calibration

    base = Calibration.load("2025casj")
    assert all(isinstance(v, fusion.SolvedView) for v in pipeline.closeup_maps("2025casj", base, True).values())
    assert all("H" in v for v in pipeline.closeup_maps("2025casj", base, False).values())
