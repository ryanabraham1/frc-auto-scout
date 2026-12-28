"""What the 3D replay is given: the export's extras, the dashboard's routes, and (with Node) the module itself."""
import shutil
import subprocess
from pathlib import Path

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
    assert replay_extras(RESULT)["score"] == [[0.0, 0, 0], [1.0, 0, 3]]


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
    assert client.get("/api/match/2025test_qm1/replay").json()["match_key"] == "2025test_qm1"
    assert client.get("/api/match/2025test_qm2/replay").status_code == 404


def test_module_files_keep_their_notices():
    folder = ROOT / "autoscout/web/static/replay3d"
    assert "Jonathan Norris" in (folder / "LICENSE-frc-vision-scout.txt").read_text(encoding="utf-8")
    assert (folder / "vendor/LICENSE-three.txt").exists()
    for name in ("replay.js", "sim.js", "robots.js", "field.js", "controls.js"):
        assert "LICENSE-frc-vision-scout.txt" in (folder / name).read_text(encoding="utf-8")[:400], name


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_replay_module():
    done = subprocess.run(["node", "--test", "tests/replay3d.test.mjs"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
