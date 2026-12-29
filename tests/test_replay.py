"""What the 3D replay is given: the export's extras, the dashboard's routes, and (with Node) the module itself."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoscout.integration import export_result
from autoscout.replay import replay_extras
from autoscout.web import app as web

ROOT = Path(__file__).parents[1]
RESULT = {
    "match_key": "2025test_qm1", "event_key": "2025test", "year": 2025, "teams": {}, "alliances": {},
    "clock": {"auto_len": 15, "teleop_len": 135, "auto_end_vt": 25.0, "teleop_end_vt": 163.0},
    "timeline": {"t": [5, 10, 11, 12, 13, 14, 170, 600], "red": [99, 0, 0, 80, 0, 4, 60, 0], "blue": [99, 0, 3, 3, 3, None, 90, 0]},
    "calibration": {"points": {"red_reef_center": [1300, 400], "blue_reef_center": [500, 400]}},
}


def test_score_is_kept_as_changes_within_the_match_without_one_off_misreads():
    # 5 s and 600 s are not this match, 80 is a digit misread for one reading, None is no reading at all
    assert replay_extras(RESULT)["score"] == [[0.0, 0, 0], [0.5, 0, 3]]  # it changed between two readings


def test_the_scoreboards_own_changes_are_used_when_they_were_kept():
    steps = {"clock": [[9.1, 14], [10.12, 13]], "score": [[11.217, 0, 3], [500.0, 9, 9]]}
    extras = replay_extras({**RESULT, "scoreboard_steps": steps})
    assert extras["score"] == [[1.22, 0, 3]] and extras["clock"] == [[-0.9, 14], [0.12, 13]]


def test_the_wide_camera_is_given_as_the_view_the_broadcast_shows():
    cam = replay_extras({"event_key": "2026cmptx"})["camera"]
    axes = np.array([cam["right"], cam["down"], cam["forward"]])
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-3) and np.isclose(np.linalg.det(axes), 1, atol=1e-3)
    left, up, right, down = cam["tan"]
    assert cam["at"][1] < 0 and left < 0 < right and up < 0 < down  # beside the field, looking down on it
    shifted = replay_extras({"event_key": "2026cmptx", "cam3d_shift": [30, 0, 5]})["camera"]  # this match's picture sat to the right
    assert shifted["lens"]["cx"] == cam["lens"]["cx"] + 30 and shifted["tan"][0] < left
    assert replay_extras({"event_key": "2026cmptx", "cam3d_shift": [30, 0, 0]})["camera"] == cam  # no tag seen: not known
    assert "camera" not in replay_extras({"event_key": "2026none"})


def test_the_straightened_broadcast_puts_a_tag_where_the_replay_draws_it():
    sys.path.insert(0, str(ROOT / "scripts"))
    from replay_video import Straight

    straight = Straight({"event_key": "2026cmptx"}, (1920, 1080))
    for point in ((8.27, 4.03, 0), (4.0, 1.0, 1.2), (13.0, 6.5, 0.5)):
        u, v = straight.place(point)
        seen = straight.cam.project(np.array([point], float))[0]
        assert np.hypot(straight.maps[0][v, u] - seen[0], straight.maps[1][v, u] - seen[1]) < 1.5


def test_camera_side_comes_from_the_calibrated_field_points():
    assert replay_extras(RESULT)["red_on_right"] is True
    points = {"red_hub_center": [100, 0], "blue_hub_center": [900, 0]}
    assert replay_extras({**RESULT, "calibration": {"points": points}})["red_on_right"] is False


def test_a_clip_of_the_stream_is_not_passed_off_as_tbas_video():
    assert "own_clip" not in replay_extras(RESULT)
    assert replay_extras({**RESULT, "own_clip": True})["own_clip"] is True


def test_nothing_is_said_about_what_a_result_does_not_have():
    assert replay_extras({}) == {}
    assert "replay" not in export_result({"match_key": "2025test_qm1"})["match"]


def test_the_export_carries_the_extras():
    assert export_result(RESULT)["match"]["replay"]["red_on_right"] is True


def test_dashboard_serves_the_module_and_the_match(monkeypatch):
    monkeypatch.setattr(web, "con", lambda: None)
    monkeypatch.setattr(web.db, "load_result", lambda _con, key: RESULT if key == RESULT["match_key"] else None)
    client = TestClient(web.app)
    module = client.get("/replay3d/viewer.js")
    assert module.status_code == 200 and module.headers["content-type"].startswith("text/javascript")
    assert client.get("/replay3d/../app.py").status_code == 404
    model = client.get("/replay3d/models/field-2025.bin")
    assert model.status_code == 200 and model.content[:2] == b"\x1f\x8b"
    assert client.get("/api/match/2025test_qm1/replay").json()["match_key"] == "2025test_qm1"
    assert client.get("/api/match/2025test_qm2/replay").status_code == 404


def test_module_files_keep_their_notices():
    folder = ROOT / "autoscout/web/static/replay3d"
    assert "Jonathan Norris" in (folder / "LICENSE-frc-vision-scout.txt").read_text(encoding="utf-8")
    assert (folder / "vendor/LICENSE-three.txt").exists()
    assert "Littleton Robotics" in (folder / "models/CREDITS.md").read_text(encoding="utf-8")
    for name in ("replay.js", "sim.js", "robots.js", "field.js", "controls.js"):
        assert "LICENSE-frc-vision-scout.txt" in (folder / name).read_text(encoding="utf-8")[:400], name


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_replay_module():
    done = subprocess.run(["node", "--test", "tests/replay3d.test.mjs"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
