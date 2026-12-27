"""A new season is accepted once its plugin and field file exist, with no other edit."""
import importlib

from autoscout import config, games, seasons


def test_current_seasons():
    assert {2025, 2026} <= set(seasons.SUPPORTED_YEARS)
    assert seasons.EVENT.fullmatch("2026txhou") and seasons.MATCH.fullmatch("2025cc_sf3m1")
    assert not seasons.EVENT.fullmatch("2024cc")


def test_new_season_needs_plugin_and_field_file(tmp_path, monkeypatch):
    for year in (2025, 2026):
        (tmp_path / f"{year}.yaml").write_text("")
    monkeypatch.setattr(config, "FIELDS_DIR", tmp_path)
    monkeypatch.setitem(games.REGISTRY, 2099, object)
    try:
        assert 2099 not in importlib.reload(seasons).SUPPORTED_YEARS
        (tmp_path / "2099.yaml").write_text("")
        importlib.reload(seasons)
        assert seasons.EVENT.fullmatch("2099casj") and seasons.MATCH.fullmatch("2099casj_qm1")
        assert seasons.names().endswith("and 2099")
    finally:
        monkeypatch.undo()
        importlib.reload(seasons)
