import pytest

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
