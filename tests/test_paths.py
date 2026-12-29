import numpy as np
import pytest

from autoscout import paths
from autoscout.integration import export_result
from autoscout.paths import match_paths, path_rows


def result(rows, **extra):
    return {"match_key": "2026x_qm1", "event_key": "2026x", "year": 2026, "teams": {},
            "clock": {"auto_len": 20, "teleop_len": 140, "auto_end_vt": 30.0, "teleop_end_vt": 173.0},
            "identity": {"blue0": 254}, "raw_tracks": {"blue0": rows}, **extra}


def drive(t0, t1, x0=1.0, y=4.0, speed=2.0, seen=True):
    """Rows at 10 Hz, match times, driving along x. AUTO starts at video time 10."""
    n = round((t1 - t0) * 10)
    return [(10 + t0 + i / 10, x0 + speed * i / 10, y, seen, None) for i in range(n + 1)]


def robot(rows, **extra):
    return match_paths(result(rows, **extra))["robots"]["frc254"]


def test_a_straight_drive_is_one_run_in_match_time_and_centimeters():
    r = robot(drive(0, 4))
    assert r["alliance"] == "blue" and len(r["runs"]) == 1
    k0, xy = r["runs"][0]
    assert k0 == 0 and len(xy) == 2 * 21
    assert xy[20] == pytest.approx(500, abs=5) and xy[21] == 400  # t = 2 s
    assert r["seen_auto"] == pytest.approx(0.2, abs=0.02)


def test_guessed_positions_are_left_out():
    r = robot(drive(0, 2) + drive(2.1, 7.9, seen=False) + drive(8, 10))
    assert [k for k, _ in r["runs"]] == [0, 40]


def test_a_short_dropout_is_bridged():
    assert len(robot(drive(0, 2) + drive(2.8, 4, x0=6.6))["runs"]) == 1


def test_a_stray_jump_across_the_field_does_not_break_or_bend_the_path():
    rows = drive(0, 4, speed=0)
    rows[20] = (rows[20][0], 14.0, 1.0, True, None)
    runs = robot(rows)["runs"]
    assert len(runs) == 1 and set(runs[0][1][::2]) == {100}


def test_a_brief_unreachable_run_is_dropped():
    rows = drive(0, 4, speed=0) + drive(4.2, 4.8, x0=14.0, speed=0) + drive(5, 9, speed=0)
    assert all(x < 200 for _, xy in robot(rows)["runs"] for x in xy[::2])


def test_a_long_unreachable_stretch_is_kept_only_where_the_bumper_was_read():
    # 10 s at x = 1, then at once 6 s at x = 12, which the robot cannot have driven to: without a read the
    # shorter stretch is another robot's box and is left out
    rows = drive(0, 10, speed=0) + drive(10.1, 16, x0=12.0, speed=0)
    assert all(x < 200 for _, xy in robot(rows)["runs"] for x in xy[::2])
    # with this robot's number read on it, it is the robot: kept from when it could have got there
    r = robot(rows, read_spans={"blue0": [[10 + 14.0, 10 + 15.0]]})
    far = [(k0, xy) for k0, xy in r["runs"] if xy[0] > 1000]
    assert len(r["runs"]) == 2 and len(far) == 1 and far[0][0] / paths.HZ >= 10 + (11 - paths.JITTER_M) / paths.LINK_SPEED
    assert len(r["links"]) == 1 and r["seen"] > robot(rows)["seen"]  # and it drove there in between


def test_bad_positions_off_the_field_are_dropped():
    assert match_paths(result(drive(0, 4, x0=-5, speed=0))) is None


def test_a_slot_that_changes_robots_splits_between_them():
    paths = match_paths(result(drive(0, 8, speed=0), identity_timeline={"blue0": [[0, 14, 254], [14, 99, 971]]}))
    assert set(paths["robots"]) == {"frc254", "frc971"}


def test_close_up_sightings_fill_in():
    fused = [[10 + 10 + i / 5, "blue0", 3.0, 4.0] for i in range(10)]
    assert len(robot(drive(0, 2), fused_rows=fused)["runs"]) == 2


def test_results_without_tracks_export_as_before():
    old = result([])
    del old["raw_tracks"]
    assert "paths" not in export_result(old)["match"]


def test_export_carries_paths():
    match = export_result(result(drive(0, 4)))["match"]
    assert match["paths"]["end_s"] == 163 and "raw_tracks" not in match


def test_log_rows():
    rows = list(path_rows("2026x_qm1", match_paths(result(drive(-1, 1)))))
    assert rows[0] == {"match": "2026x_qm1", "team": "254", "alliance": "blue", "run": 0, "t": -1.0, "phase": "pre",
                       "x_m": pytest.approx(1.1, abs=0.2), "y_m": 4.0}
    assert rows[-1]["phase"] == "auto"


def test_a_sighting_on_the_far_half_at_the_start_is_another_robot():
    rows = drive(-1, 0.9, x0=14.0, speed=0) + drive(3, 6, speed=0)
    assert [k for k, _ in robot(rows)["runs"]] == [15]


def test_a_short_gap_between_two_runs_gets_an_estimated_link():
    # lost for 2 s while driving at 2 m/s: seen again where it would have got to
    r = robot(drive(0, 3) + drive(5, 8, x0=11.0))
    assert len(r["runs"]) == 2 and len(r["links"]) == 1
    k0, xy = r["links"][0]
    assert k0 == 16 and len(xy) == 2 * 9  # the samples strictly between 3 s and 5 s
    assert xy[0] == pytest.approx(735, abs=15) and xy[-2] == pytest.approx(1065, abs=15) and set(xy[1::2]) == {400}
    assert r["covered"] > r["seen"] and r["covered"] - r["seen"] == pytest.approx(9 / (160 * 5), abs=0.002)


def test_a_long_gap_or_an_impossible_one_is_not_linked():
    assert robot(drive(0, 3) + drive(12, 15, x0=3.0))["links"] == []  # 9 s unseen
    # 13 m in 1.2 s: one of the two is not this robot. The longer stretch is the path, and nothing links them.
    r = robot(drive(0, 3, speed=0) + drive(4.2, 8, x0=14.0, speed=0))
    assert len(r["runs"]) == 1 and set(r["runs"][0][1][::2]) == {1400} and r["links"] == [] and r["covered"] == r["seen"]


def test_a_robot_found_again_where_it_was_last_seen_stood_there():
    # parked, hidden for 4 s, seen again on the same spot
    r = robot(drive(0, 3, speed=0) + drive(7, 10, speed=0))
    assert len(r["runs"]) == 2 and len(r["links"]) == 1 and r["covered"] > r["seen"]
    assert set(r["links"][0][1][::2]) == {100}


def test_a_hidden_robot_carries_on_the_way_it_was_driving():
    # drives along x at 2 m/s, out of sight for 5 s, back at the same x and driving the other way: it went on and turned
    r = robot(drive(0, 3) + drive(8, 11, x0=7.0, speed=-2.0))
    xs = r["links"][0][1][::2]
    assert len(r["links"]) == 1 and max(xs) > 740 and max(xs) < 900
    assert max(abs(b - a) for a, b in zip(xs, xs[1:])) <= 100 * paths.LINK_SPEED / paths.HZ
    # against the wall the curve stays on the field
    wall = robot(drive(0, 3, x0=10.4) + drive(8, 11, x0=16.4, speed=-2.0))
    assert len(wall["links"]) == 1 and max(wall["links"][0][1][::2]) <= 1655


def test_two_boxes_named_one_robot_at_once_do_not_make_a_zigzag():
    # the robot parked at x = 1 for 6 s, and for 2 s of it a second box 3 m away carries its name too
    rows = sorted(drive(0, 6, speed=0) + [(t + 0.05, 4.0, y, seen, v) for t, _, y, seen, v in drive(2, 4, speed=0)])
    runs = robot(rows)["runs"]
    assert len(runs) == 1 and set(runs[0][1][::2]) == {100}


def test_a_gap_inside_a_run_is_driven_across_not_jumped():
    # seen at 2 m/s, missed for 0.8 s, seen again where it had got to: no sample moves faster than it drove
    xs = robot(drive(0, 2) + drive(2.8, 5, x0=6.6))["runs"][0][1][::2]
    assert max(b - a for a, b in zip(xs, xs[1:])) <= 45  # cm per 0.2 s


def _slot(points):  # rows (t, x, y, seen) at 10 Hz through (t, x, y) corner points
    import numpy as np
    ts = np.arange(points[0][0], points[-1][0] + 1e-9, 0.1)
    return [(float(t), float(np.interp(t, [p[0] for p in points], [p[1] for p in points])),
             float(np.interp(t, [p[0] for p in points], [p[2] for p in points])), True) for t in ts]


def test_two_robots_tracked_far_apart_cannot_trade_names():
    from autoscout.vision.identity import drivable_timeline
    tracks = {"red0": _slot([(0, 2.0, 2.0), (60, 2.0, 2.0)]), "red1": _slot([(0, 8.0, 6.0), (60, 8.0, 6.0)])}
    tl = {"red0": [(0, 20, 111), (20, 40, 222), (40, 60, 111)], "red1": [(0, 20, 222), (20, 40, 111), (40, 60, 222)]}
    assert drivable_timeline(tl, tracks) == {"red0": [(0, 60, 111)], "red1": [(0, 60, 222)]}


def test_a_name_swap_is_moved_to_where_the_two_robots_met():
    from autoscout.vision.identity import drivable_timeline
    # they meet at t = 23 and drive apart again; the reads put the swap at t = 20, while they were 5 m apart
    tracks = {"red0": _slot([(0, 2.0, 4.0), (18, 2.0, 4.0), (23, 5.0, 4.0), (28, 2.0, 4.0), (60, 2.0, 4.0)]),
              "red1": _slot([(0, 8.0, 4.0), (18, 8.0, 4.0), (23, 5.5, 4.0), (28, 8.0, 4.0), (60, 8.0, 4.0)])}
    out = drivable_timeline({"red0": [(0, 20, 111), (20, 60, 222)], "red1": [(0, 20, 222), (20, 60, 111)]}, tracks)
    assert [m for _, _, m in out["red0"]] == [111, 222] and abs(out["red0"][1][0] - 23) < 1.5
    assert out["red1"][1][0] == out["red0"][1][0]


def test_a_robot_is_placed_at_its_middle_not_at_the_bumper_the_camera_sees():
    # a box meets the floor at the robot's near edge; the robot's middle is further along the same line of sight
    cam = np.array([8.0, -5.0])
    assert paths._middle(8.0, 4.0, cam) == (8.0, 4.0 + paths.CENTRE_M)
    x, y = paths._middle(14.0, 3.0, cam)
    assert x > 14.0 and y > 3.0 and abs(np.hypot(x - 14.0, y - 3.0) - paths.CENTRE_M) < 1e-9
    assert paths._middle(8.0, 4.0, None) == (8.0, 4.0)  # an event with no solved camera: left as seen


def test_the_depth_of_a_robot_is_where_two_lines_of_sight_cross():
    from scripts.fit_centre_depth import crossing

    # the wide camera looks along y, the side camera along x at y = 4.3: the robot stands 0.3 m behind the foot at y = 4
    assert crossing((8, 4), (8, -5, 3), (3, 4.3, 0.6), (1, 0, -0.1)) == pytest.approx(0.3)
    assert crossing((8, 4), (8, -5, 3), (8, -1, 0.6), (0, 1, 0)) is None  # the same way: they cross anywhere
    assert crossing((8, 4), (8, -5, 3), (9.5, 4.3, 0.6), (1, 0, 0)) is None  # behind the side camera


def test_marks_can_be_put_on_the_floor_by_our_own_camera(monkeypatch):
    from autoscout.vision import camera3d
    from scripts.gt_score import recast

    # looking straight down from 5 m, and the marks' video is half the size the camera was solved at
    cam = camera3d.Camera(1000, 960, 540, 0.0, np.array([np.pi, 0, 0]), np.array([-8.0, 4.0, 5.0]), (1920, 1080))
    monkeypatch.setattr(camera3d, "load_event_camera", lambda _: cam)
    keep = {"uv": [10, 10], "field_xy": [1.0, 2.0], "view": "corner_left"}
    docs = [{"event_key": "2026x", "video": {"width": 960, "height": 540}, "click_height_m": 0.1,
             "keyframes": [{"uv": (cam.project([[9.0, 3.0, 0.1]])[0] / 2).tolist(), "field_xy": [0.0, 0.0], "view": "main"}, keep]}]
    main, corner = recast(docs)[0]["keyframes"]
    assert main["field_xy"] == pytest.approx([9.0, 3.0], abs=1e-6) and corner == keep
    assert docs[0]["keyframes"][0]["field_xy"] == [0.0, 0.0]  # the truth itself is left alone


def test_reads_from_another_camera_do_not_rename_a_stretch_named_by_its_own_bumper():
    from autoscout.vision.identity import identity_timeline

    # close-up reads put team 222 on red0 for the first 20 s; red0's own track read 111 the whole time
    timed = [(t, "red0", 222, 0.6) for t in range(0, 20)]
    keys, teams, glob = ["red0", "red1"], [111, 222], {"red0": 111, "red1": 222}
    assert len(identity_timeline(timed, keys, teams, glob, 0, 60)["red0"]) == 2  # unread: the reads rename it
    held = identity_timeline(timed, keys, teams, glob, 0, 60, read={"red0": [(0, 40)], "red1": [(0, 40)]})
    assert held == {"red0": [(-2.5, 62.5, 111)], "red1": [(-2.5, 62.5, 222)]}
    # where the track had no read of its own, the same reads still rename it
    late = [(t, "red0", 222, 0.6) for t in range(40, 60)]
    assert len(identity_timeline(late, keys, teams, glob, 0, 60, read={"red0": [(0, 20)], "red1": [(0, 20)]})["red0"]) == 2
