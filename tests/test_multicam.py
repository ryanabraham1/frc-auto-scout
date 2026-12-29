"""Close-up cameras as robot sightings, the floor map from a 3D camera, and recovering a robot between
two of its sightings: geometry and bookkeeping checks on made-up scenes."""
import cv2
import numpy as np
import pytest

from autoscout.field import Calibration, FieldModel
from autoscout.vision import camera3d as c3
from autoscout.vision import multicam as mc
from autoscout.vision import tracker as T
from autoscout.vision.detect import Det


def _camera(centre, look, f, cx, cy, size):
    z = np.asarray(look, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return c3.Camera(f=f, cx=cx, cy=cy, k1=0.0, rvec=cv2.Rodrigues(R)[0].ravel(), tvec=-R @ np.asarray(centre, float),
                     size=size)


WIDE = _camera(np.array([8.0, 20.0, 6.0]), (8.3, 4.0, 0.5), 1330.0, 960.0, 330.0, (1920, 1080))
RECT = (0, 645, 955, 435)
# a corner camera 0.65 m up, looking down the field: its picture is the bottom-left panel of the frame
CORNER = mc.View("blue_hub", _camera(np.array([0.8, 8.0, 0.65]), (9.0, 3.0, 0.4), 760.0, 477.0, 862.0, (955, 435)), RECT)


def _box(view: mc.View, mid, width=0.8, height=0.5, conf=0.8, alliance="blue") -> Det:
    """The box a robot centred at `mid` shows in a view: its near edge on the carpet, `height` m tall."""
    c = view.cam.centre[:2]
    u = (np.asarray(mid, float) - c) / np.linalg.norm(np.asarray(mid, float) - c)
    near = np.asarray(mid, float) - mc.ROBOT_HALF * u
    side = np.array([-u[1], u[0]]) * width / 2
    px = view.cam.project([(*(near - side), 0), (*(near + side), 0), (*near, height)])
    return Det(float(px[:2, 0].min()), float(px[2, 1]), float(px[:2, 0].max()), float(px[:2, 1].max()), conf, alliance)


def test_a_closeup_box_places_the_robot():
    for mid in ((4.0, 6.0), (6.5, 4.5), (5.0, 5.0)):
        p, rng = CORNER.robot(_box(CORNER, mid))
        assert np.linalg.norm(p - mid) < 0.15
        assert rng == pytest.approx(np.linalg.norm(np.array(mid) - CORNER.cam.centre[:2]) - mc.ROBOT_HALF, abs=0.1)


def test_position_follows_the_wide_shots_convention():
    # the wide shot reports the floor under the edge of the robot nearest its own camera
    mid = np.array([5.0, 5.0])
    p, _ = CORNER.robot(_box(CORNER, mid), WIDE.centre)
    u = (mid - WIDE.centre[:2]) / np.linalg.norm(mid - WIDE.centre[:2])
    assert np.linalg.norm(p - (mid - mc.ROBOT_HALF * u)) < 0.1


def test_boxes_that_do_not_show_where_the_robot_stands_are_skipped():
    cut = _box(CORNER, (2.2, 7.2))
    cut.y1 = RECT[1] + RECT[3] - 1  # runs off the bottom of the picture
    cut.x1 = RECT[0] + RECT[2] - 1  # and off its side: neither its feet nor its width show
    assert CORNER.robot(cut) is None
    assert CORNER.robot(_box(CORNER, (15.5, 1.0))) is None  # the far end: too small and too far to place


def test_a_robot_whose_bumpers_are_hidden_is_placed_by_its_width():
    mid = np.array([5.0, 5.0])
    whole = _box(CORNER, mid, width=mc.LOOKS_WIDE, height=0.6)
    top = whole.y1 - 0.35 * whole.h  # the graphic hides its bumpers, and the box ends at the graphic
    behind = mc.replace(CORNER, covers=((RECT[0], int(top), RECT[2], 400),))
    seen = Det(whole.x0, whole.y0, whole.x1, top - 2, 0.8, "blue")
    by_foot = np.linalg.norm(CORNER.robot(seen)[0] - mid)  # as if the graphic were its feet: too far away
    p, rng = behind.robot(seen)
    assert np.linalg.norm(p - mid) < 0.7 * by_foot
    assert rng > CORNER.robot(whole)[1] + 1  # and it is trusted less
    lower = mc.replace(CORNER, covers=((RECT[0], int(top) + 30, RECT[2], 400),))
    assert np.allclose(lower.robot(seen)[0], CORNER.robot(seen)[0])  # a box that ends well above the graphic shows its own bottom


def test_a_robot_half_out_of_the_picture_is_placed_as_a_whole_one():
    from autoscout.vision.tracker import whole_feet

    cal = Calibration.load("2026cur")
    x, y, w, h = cal.view
    wide = mc.LOOKS_WIDE * cal.px_per_meter((x + w - 20, 500))
    whole = (x + w - 60, 400, x + w - 60 + wide, 500)
    cut = (*whole[:2], x + w, 500)
    assert whole_feet([cut], cal)[0][0] == pytest.approx((whole[0] + whole[2]) / 2, abs=0.05 * wide)
    assert whole_feet([(300, 400, 360, 500)], cal) == [(330.0, 500)]


def test_a_robot_both_cameras_see_is_the_wide_shots():
    mid = np.array([5.0, 5.0])
    wide_xy = mid - mc.ROBOT_HALF * (mid - WIDE.centre[:2]) / np.linalg.norm(mid - WIDE.centre[:2])
    weak = Det(900, 400, 980, 460, 0.1, "blue")
    seen = _box(CORNER, mid, conf=0.7)
    out = mc.closeup_sightings([CORNER], {"blue_hub": [seen]}, [weak], np.array([wide_xy]), WIDE.centre)
    assert out == [] and weak.conf == 0.7  # two cameras agreeing make the weak box a robot


def test_a_robot_only_the_closeup_sees_is_passed_on():
    far_wide = Det(300, 400, 380, 460, 0.8, "blue")
    seen = _box(CORNER, (5.0, 5.0))
    out = mc.closeup_sightings([CORNER], {"blue_hub": [seen]}, [far_wide], np.array([[12.0, 2.0]]), WIDE.centre)
    assert len(out) == 1 and out[0].view == "blue_hub" and np.linalg.norm(out[0].field - (5.0, 5.0)) < 0.5
    # the other alliance's robot standing there is a different robot
    red = Det(900, 400, 980, 460, 0.8, "red")
    out = mc.closeup_sightings([CORNER], {"blue_hub": [_box(CORNER, (5.0, 5.0))]}, [red], np.array([[5.0, 5.0]]), WIDE.centre)
    assert len(out) == 1


def test_a_wide_box_is_one_robot_of_a_closeup():
    """Two partners beside each other in the close-up, one of them hidden from the wide shot."""
    mid, beside = np.array([5.0, 5.0]), np.array([5.75, 5.0])
    wide_xy = mid - mc.ROBOT_HALF * (mid - WIDE.centre[:2]) / np.linalg.norm(mid - WIDE.centre[:2])
    pair = {"blue_hub": [_box(CORNER, beside, conf=0.6), _box(CORNER, mid, conf=0.7)]}
    out = mc.closeup_sightings([CORNER], pair, [Det(900, 400, 980, 460, 0.8, "blue")], np.array([wide_xy]), WIDE.centre)
    assert len(out) == 1 and np.linalg.norm(out[0].field - beside) < np.linalg.norm(out[0].field - mid)
    # the same robot boxed twice is not a second one
    twice = {"blue_hub": [_box(CORNER, mid, conf=0.7), _box(CORNER, mid + 0.1, conf=0.5)]}
    assert not mc.closeup_sightings([CORNER], twice, [Det(900, 400, 980, 460, 0.8, "blue")], np.array([wide_xy]), WIDE.centre)


def test_a_robot_with_hidden_feet_is_matched_closely():
    c = np.array([0.0, 0.0, 1.0])
    assert mc.same_robot((5.0, 0.0), (5.5, 0.5), c, 6.5, hidden=True)
    assert mc.same_robot((5.0, 0.0), (6.4, 0.0), c, 6.5) and not mc.same_robot((5.0, 0.0), (6.4, 0.0), c, 6.5, hidden=True)


def test_empty_field_boxes_are_not_robots():
    ghost = Det(100, 100, 200, 160, 0.0, "")
    assert mc.is_ghost(Det(105, 104, 198, 158, 0.4, "red"), [ghost])
    assert not mc.is_ghost(Det(300, 100, 400, 160, 0.4, "red"), [ghost])


def test_floor_map_from_the_3d_camera_matches_it():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from floor_from_cam3d import floor_error, floor_points

    fm = FieldModel.load(2026)
    points = floor_points(WIDE, fm, (0, 0, 1920, 645))
    assert len(points) >= 6
    cal = Calibration(event_key="test", year=2026, view=(0, 0, 1920, 645), points=points)
    assert floor_error(cal, WIDE, fm).max() < 0.02


# ---- recovering a robot between two of its sightings -----------------------------------------------------
def _tracker():
    tr = T.RobotTracker(None, None, {"red": [1, 2, 3], "blue": [4, 5, 6]})
    tr.times = [round(0.1 * i, 1) for i in range(100)]
    return tr


def _tracklet(tr, team, pts, alliance="blue"):
    t = T.Tracklet(tr._next, team=team)
    tr._next += 1
    t.obs = [(round(a, 1), x, y, (0.0, 0.0, 80.0, 60.0), alliance, None) for a, x, y in pts]
    tr.done.append(t)
    return t


def _chains(tr):
    tr.chains = {team: sorted([t for t in tr.done if t.team == team], key=lambda t: t.t0) for team in tr.all_teams}


def _spare(t, x, y, conf=0.12, alliance="blue"):
    return (round(t, 1), x, y, (10.0 * t, 0.0, 10.0 * t + 80, 60.0), alliance, None, conf)


class _Spot:
    """A close-up whose boxes say the field point outright: (x, y) in their first two numbers."""


def _reads(tr, rows, monkeypatch):
    from autoscout.vision import fusion

    monkeypatch.setattr(fusion, "place", lambda _view, box: (box[0], box[1]))
    tr.fm = type("Fm", (), {"in_field": lambda *_a: True, "inside_solid": lambda *_a: False})()
    return tr.add_calibrated_reads([[t, "reef", x, y, x + 1, y + 1, "blue", team, 0.9] for t, x, y, team in rows], {"reef": _Spot()})


def test_a_number_read_where_no_track_stands_is_that_robot_there(monkeypatch):
    tr = _tracker()
    partner = _tracklet(tr, None, [(0.1 * i, 8.0, 4.0) for i in range(60)])
    # 5 stands 0.9 m from its partner 4 and only the close-up sees it; 4 is read in the same pictures
    _reads(tr, [r for t in (1.0, 1.5, 2.0) for r in ((t, 8.9, 4.0, 5), (t, 8.05, 4.0, 4))], monkeypatch)
    assert set(partner.reads) == {4}
    found = [t for t in tr.done if t is not partner]
    assert len(found) == 1 and set(found[0].reads) == {5}
    assert [o[0] for o in found[0].obs] == [round(1.0 + 0.1 * i, 1) for i in range(11)]  # seen at each of the video's looks
    assert all(o[1:3] == (8.9, 4.0) and o[5] == "reef" for o in found[0].obs)


def test_one_read_alone_is_no_robot(monkeypatch):
    tr = _tracker()
    _tracklet(tr, None, [(0.1 * i, 2.0, 4.0) for i in range(60)])
    _reads(tr, [(1.0, 8.9, 4.0, 5), (4.0, 8.9, 4.0, 5)], monkeypatch)
    assert len(tr.done) == 1


def test_a_robot_the_wide_shot_reads_throughout_keeps_its_name(monkeypatch):
    tr = _tracker()
    own = _tracklet(tr, None, [(0.1 * i, 8.0, 4.0) for i in range(60)])
    own.read_log = [(t, 4, 1.0) for t in (0.8, 1.4, 2.4)]
    own.reads = {4: 3.0}
    _reads(tr, [(1.2, 8.3, 4.0, 5), (1.6, 8.3, 4.0, 5)], monkeypatch)  # its partner behind it, placed a little off
    assert set(own.reads) == {4} and tr.stats["calibrated_reads_vetoed"] == 2


def test_weak_boxes_between_two_sightings_are_the_robot():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0 + 0.1 * i, 3.0) for i in range(10)])  # drives +x at 1 m/s, lost at t=0.9
    _tracklet(tr, 4, [(3.0 + 0.1 * i, 5.0 + 0.1 * i, 3.0) for i in range(10)])  # found again at t=3.0
    tr.spare = [_spare(1.0 + 0.2 * i, 3.0 + 0.2 * i, 3.0) for i in range(10)]  # every other frame, on the way
    tr.spare += [_spare(2.0, 12.0, 6.0)]  # a weak box across the field
    tr.spare += [_spare(1.5, 3.5, 3.1, alliance="red")]  # the other alliance's bumper
    _chains(tr)
    assert tr.recover() == 10
    rec = [t for t in tr.done if t.recovered]
    assert len(rec) == 1 and rec[0].team == 4 and all(abs(o[2] - 3.0) < 1e-6 for o in rec[0].obs)
    tr._write_slots()
    seen = [r for r in tr.slots["blue0"].track if r[3]]
    assert len(seen) == 30


def test_a_box_on_another_tracked_robot_is_left_alone():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0, 3.0) for i in range(10)])
    _tracklet(tr, 4, [(3.0 + 0.1 * i, 2.5, 3.0) for i in range(10)])
    _tracklet(tr, 5, [(0.1 * i, 2.4, 3.2) for i in range(40)])  # a teammate parked beside it throughout
    tr.spare = [_spare(1.0 + 0.1 * i, 2.3, 3.1) for i in range(20)]  # a second box on that teammate
    _chains(tr)
    assert tr.recover() == 0


def test_too_few_boxes_recover_nothing_and_relabelling_starts_clean():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0, 3.0) for i in range(10)])
    _tracklet(tr, 4, [(3.0 + 0.1 * i, 2.5, 3.0) for i in range(10)])
    tr.spare = [_spare(1.5, 2.2, 3.0), _spare(1.6, 2.2, 3.0)]
    _chains(tr)
    assert tr.recover() == 0
    tr.spare += [_spare(1.7, 2.2, 3.0), _spare(1.8, 2.3, 3.0)]
    assert tr.recover() == 4
    tr._drop_recovered()
    assert not any(t.recovered for t in tr.done) and len(tr.done) == 2


def test_a_box_whose_bottom_is_on_a_hub_is_not_a_robot_on_the_floor_behind_it():
    from types import SimpleNamespace
    from autoscout import games
    cam = c3.load_event_camera("2026cc")
    tr = T.RobotTracker(SimpleNamespace(event_key="2026cc", frame_size=(1920, 1080)), games.get(2026).field,
                        {"red": [1, 2, 3], "blue": [4, 5, 6]})

    def box(point):  # a robot-sized box with its bottom centre at this field point's pixel
        x, y = cam.project(np.array([point], float))[0]
        return SimpleNamespace(foot=(x, y))

    side = 1.0 if cam.centre[1] > 4.035 else -1.0  # which side of the field the camera films from
    assert tr._on_element(box((11.916, 4.035 + side * 0.5, 1.75)))  # the lit top of the red HUB, on its camera side
    assert not tr._on_element(box((11.916, 4.035 + side * 1.6, 0.0)))  # a robot on the floor in front of the HUB
    assert not tr._on_element(box((9.0, 4.0, 0.0)))  # and one in open field
    behind = cam.floor([cam.project(np.array([(11.916, 4.035 + side * 0.5, 1.75)]))[0]])[0]
    assert abs(behind[1] - 4.035) > 1.0  # the floor map alone puts that box on open carpet across the HUB


def test_a_robot_seen_through_a_reef_is_still_a_robot():
    from types import SimpleNamespace
    from autoscout import games
    cam = c3.load_event_camera("2025casj")
    tr = T.RobotTracker(SimpleNamespace(event_key="2025casj", frame_size=(1920, 1080)), games.get(2025).field,
                        {"red": [1, 2, 3], "blue": [4, 5, 6]})
    x, y = cam.project(np.array([(13.059, 4.026, 1.0)], float))[0]  # a pixel on the red REEF, 1 m up its pipes
    assert not tr._on_element(SimpleNamespace(foot=(x, y)))


def test_one_box_fills_a_short_gap_but_not_a_long_one():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0 + 0.1 * i, 3.0) for i in range(10)])  # lost at t=0.9
    _tracklet(tr, 4, [(1.5 + 0.1 * i, 3.5 + 0.1 * i, 3.0) for i in range(10)])  # found 0.6 s later
    _tracklet(tr, 4, [(5.5 + 0.1 * i, 7.5, 3.0) for i in range(10)])  # and again after 3 s out of sight
    tr.spare = [_spare(1.2, 3.2, 3.0), _spare(4.0, 6.0, 3.0)]
    _chains(tr)
    assert tr.recover() == 1
    assert [o[0] for t in tr.done if t.recovered for o in t.obs] == [1.2]


def test_a_missed_frame_inside_one_tracklet_is_filled_too():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0 + 0.1 * i, 3.0) for i in range(20) if i not in (8, 9)])
    tr.spare = [_spare(0.8, 2.8, 3.0, conf=0.04, alliance=None)]  # faint, colour unread, the robot's size
    _chains(tr)
    assert tr.recover() == 1


def test_a_sliver_or_a_box_of_another_size_is_not_the_robot():
    tr = _tracker()
    _tracklet(tr, 4, [(0.1 * i, 2.0, 3.0) for i in range(10)])
    _tracklet(tr, 4, [(3.0 + 0.1 * i, 2.5, 3.0) for i in range(10)])
    sliver = [(round(1.2 + 0.1 * i, 1), 2.2, 3.0, (0.0, 0.0, 150.0, 17.0), "blue", None, 0.09) for i in range(12)]
    tiny = [(round(1.2 + 0.1 * i, 1), 2.2, 3.0, (0.0, 0.0, 30.0, 22.0), "blue", None, 0.12) for i in range(12)]
    tr.spare = sliver
    _chains(tr)
    assert tr.recover() == 0
    tr.spare = tiny
    assert tr.recover() == 0
    tr.spare = [(c[0], c[1], c[2], (0.0, 0.0, 80.0, 60.0), *c[4:]) for c in tiny]  # the same boxes at the robot's size
    assert tr.recover() == 12


def test_a_box_in_the_other_colour_counts_only_when_their_robots_are_all_elsewhere():
    def scene(opponents):
        tr = _tracker()
        _tracklet(tr, 4, [(0.1 * i, 2.0 + 0.1 * i, 3.0) for i in range(10)])
        _tracklet(tr, 4, [(1.5 + 0.1 * i, 3.5 + 0.1 * i, 3.0) for i in range(10)])
        for k, team in enumerate(opponents):
            _tracklet(tr, team, [(0.1 * i, 12.0, 2.0 + 2 * k) for i in range(30)], alliance="red")
        tr.spare = [_spare(1.2, 3.2, 3.0, alliance="red")]
        _chains(tr)
        return tr.recover()

    assert scene([1, 2, 3]) == 1  # every red robot is tracked across the field: the box is our robot, misread
    assert scene([1, 2]) == 0  # a red robot is unaccounted for: it may be that one


def test_closeup_sightings_and_spares_round_trip():
    tr = _tracker()
    t = _tracklet(tr, 4, [(0.1 * i, 2.0, 3.0) for i in range(5)])
    t.obs[2] = t.obs[2][:5] + ("blue_hub",)
    tr.spare = [_spare(1.0, 2.0, 3.0)]
    _chains(tr)
    tr._write_slots()
    rows = {round(r[0], 1): r for r in tr.slots["blue0"].track}
    assert rows[0.2][3] and rows[0.2][4] is None and rows[0.1][4] is not None  # a sighting without a wide-shot box
    back = T.RobotTracker.from_dict(tr.to_dict())
    assert T.obs_view(back.done[0].obs[2]) == "blue_hub" and T.obs_view(back.done[0].obs[1]) is None
    assert back.spare[0][:3] == (1.0, 2.0, 3.0) and back.spare[0][6] == 0.12


# ---- cameras that get moved ---------------------------------------------------------------------

def _turned(cam, pan_deg, zoom=1.0):
    """The same camera panned about the vertical and zoomed."""
    import cv2
    a = np.radians(pan_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    R = cam.R @ Rz.T
    return c3.Camera(cam.f * zoom, cam.cx, cam.cy, cam.k1, cv2.Rodrigues(R)[0].ravel(), -R @ cam.centre, cam.size)


def _hub_cam():
    """A close-up camera at a field corner looking at the near HUB's tags."""
    import cv2
    tags, _ = c3.tag_layout(2026)
    target = np.mean([c3.tag_corners(2026, i).mean(0) for i in (18, 25, 26, 27)], axis=0)
    C = np.array([0.6, -0.3, 0.65])
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return c3.Camera(800.0, 470.0, 167.0, -0.25, cv2.Rodrigues(R)[0].ravel(), -R @ C, (940, 335))


def _shown(cam, ids):
    return {i: cam.project(c3.tag_corners(2026, i)) for i in ids}


def test_reaim_follows_a_turned_and_zoomed_camera():
    cam = _hub_cam()
    moved = _turned(cam, 9.0, zoom=1.05)
    got = c3.reaim(cam, _shown(moved, (18, 26, 27)), 2026)
    assert got.rms < 0.05 and abs(got.f - moved.f) < 2
    # the floor is where the moved camera puts it, not where the event's solve would
    px = moved.project([[4.0, 3.0, 0.0]])
    assert np.linalg.norm(got.floor(px)[0] - (4.0, 3.0)) < 0.03
    assert np.linalg.norm(cam.floor(px)[0] - (4.0, 3.0)) > 0.4


def test_reaim_leaves_out_a_tag_read_wrong():
    cam = _hub_cam()
    obs = _shown(_turned(cam, -4.0), (18, 25, 26, 27))
    obs[25] = obs[25] + (19.0, -6.0)
    got = c3.reaim(cam, obs, 2026)
    assert 25 not in got.tags and got.rms < 0.05


def test_shared_solve_recovers_one_camera_from_several_aims():
    cam = _hub_cam()
    views = [_shown(_turned(cam, pan, zoom), ids) for pan, zoom, ids in
             ((0, 1.0, (18, 25, 26, 27)), (8, 1.0, (18, 26, 27)), (-7, 0.97, (18, 25, 26, 27)), (14, 1.0, (18, 27)))]
    ref, cams = c3.solve_shared(views, cam.size, 2026, centre=(cam.cx, cam.cy))
    assert all(c is not None and c.rms < 0.3 for c in cams)
    assert np.linalg.norm(ref.centre - cam.centre) < 0.25


def test_a_still_camera_is_one_stretch_whatever_tags_show():
    cam = _hub_cam()
    fill = lambda ref: {**c3.tags_as_seen(c3.reaim(cam, ref, 2026), 2026), **ref} if len(ref) >= 2 else ref
    samples = [(0.0, _shown(cam, (18, 26))), (10.0, _shown(cam, (18,))), (20.0, {}), (30.0, _shown(cam, (27,))),
               (40.0, _shown(cam, (18, 27)))]
    assert len(mc.aim_segments(samples, fill=fill)) == 1


def test_a_camera_moved_mid_match_is_two_stretches():
    cam = _hub_cam()
    moved = _turned(cam, 1.0)  # about 14 px
    at = lambda t: _shown(cam if t < 33.0 else moved, (18, 26, 27))
    segs = mc.aim_segments([(t, at(t)) for t in (0.0, 12.0, 24.0, 36.0, 48.0)], look=at)
    assert len(segs) == 2 and abs(segs[1][0] - 33.0) < 1.0
    assert np.allclose(segs[1][1][18], moved.project(c3.tag_corners(2026, 18)))


def test_one_misread_frame_is_not_a_move():
    cam = _hub_cam()
    odd = {i: c + (9.0, 0.0) for i, c in _shown(cam, (18, 27)).items()}
    samples = [(0.0, _shown(cam, (18, 27))), (10.0, _shown(cam, (18, 27))), (20.0, odd), (30.0, _shown(cam, (18, 27)))]
    assert len(mc.aim_segments(samples)) == 1


def test_ghost_boxes_follow_the_camera():
    cam = _hub_cam()
    moved = _turned(cam, 3.0)
    thing = np.array([[3.0, 2.0, 0.0], [3.6, 2.4, 0.5]])
    a, b = cam.project(thing), moved.project(thing)
    box = [a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()]
    got = mc._ghosts_as_aimed([box], cam, moved, (0, 0, 940, 335))[0]
    assert abs(got.x0 - b[:, 0].min()) < 3 and abs(got.y1 - b[:, 1].max()) < 3


def test_wide_shot_moved_mid_match_is_followed():
    from pathlib import Path
    from autoscout.field import MoveWatch
    ref = cv2.imread(str(Path(__file__).parent.parent / "configs" / "events" / "2026cc_ref.jpg"))
    cal = Calibration.load("2026cc")
    assert ref is not None and ref.shape[:2] == tuple(cal.frame_size)[::-1]
    moved = cv2.warpAffine(ref, np.float32([[1, 0, 14], [0, 1, -9]]), ref.shape[1::-1])
    watch = MoveWatch(cal, ref, every=8.0)
    assert watch.check(0.0, ref) is None and watch.check(8.0, ref) is None
    assert watch.check(16.0, moved) is None  # once is not enough
    got = watch.check(17.0, moved)
    assert got is not None and watch.moves and watch.moves[0][0] == 17.0
    name = next(iter(cal.points))
    assert np.allclose(np.subtract(got.points[name], cal.points[name]), (14, -9), atol=1.5)
    assert watch.check(25.0, moved) is None  # and it stays there


def test_panels_of_two_shapes_are_looked_at_apart_and_come_back_in_order():
    calls = []

    def detector(panes, conf, imgsz):
        calls.append((imgsz, [p.shape for p in panes]))
        return [[Det(float(p[0, 0, 0]), 0.0, float(p[0, 0, 0]) + 20, 30.0, 0.5, "red")] for p in panes]

    panes = [np.full((30, 94 if i % 2 == 0 else 93, 3), i, np.uint8) for i in range(6)]
    together = mc.detect_panes(detector, panes)
    assert [len(shapes) for _, shapes in calls] == [6, 6]
    calls.clear()
    apart = mc.detect_panes(detector, panes, by_shape=True)
    assert [[d.x0 for d in found] for found in apart] == [[d.x0 for d in found] for found in together] == [[float(i)] for i in range(6)]
    assert [(size, len(shapes), len(set(shapes))) for size, shapes in calls] == [(320, 3, 1), (640, 3, 1)] * 2
    assert mc.detect_panes(detector, [], by_shape=True) == []
