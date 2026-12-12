import numpy as np

from autoscout.vision import spot_state as S
from autoscout.vision.tracker import saved_read_spans


def test_fill_time_finds_the_step():
    ts = np.arange(0, 60, 0.25)
    p = np.where(ts < 31.0, 0.1, 0.9)
    t, sharp = S.fill_time(ts, p, np.ones(len(ts)), 0, 60)
    assert abs(t - 31.0) <= 0.25 and sharp > 0.9


def test_fill_time_ignores_a_short_blip_and_respects_the_window():
    ts = np.arange(0, 60, 0.25)
    p = np.where(ts < 40.0, 0.1, 0.9)
    p[(ts > 12) & (ts < 13)] = 0.95  # a robot holding a piece at the spot for a moment
    t, _ = S.fill_time(ts, p, np.ones(len(ts)), 0, 60)
    assert abs(t - 40.0) <= 0.25
    t, _ = S.fill_time(ts, p, np.ones(len(ts)), 0, 20)  # an AUTO-only window: the best step inside it
    assert t <= 20


def test_series_fill_downweights_covered_frames():
    ts = np.arange(0, 40, 0.25)
    wide = np.where(ts < 20, 0.1, 0.9)
    cover = np.zeros(len(ts))
    wide_wrong = wide.copy()
    wide_wrong[(ts >= 8) & (ts < 20)] = 0.97  # a robot in front looks like a piece...
    cover[(ts >= 8) & (ts < 20)] = 0.8  # ...and is known to cover the patch
    close = np.where(ts < 20, 0.2, 0.8)
    t, _ = S.series_fill(ts, [(wide_wrong, cover), (close, np.zeros(len(ts)))], 0, 40)
    assert abs(t - 20) <= 0.5


def test_spot_box_and_crop_shapes():
    class Cam:
        f = 1000.0
        centre = np.zeros(3)

        @staticmethod
        def project(P):
            P = np.asarray(P, float)
            return 1000.0 * P[:, :2] / P[:, 2:3] + 500

    box = S.spot_box(Cam, [[0, 0, 10], [0.3, 0, 10]], 0.05)
    assert box[2] - box[0] == box[3] - box[1] >= S.MIN_PX
    patch = S.crop(np.zeros((100, 100, 3), np.uint8), (-20, -20, 30, 30))
    assert patch.shape == (S.PATCH, S.PATCH, 3)


def test_saved_read_spans_only_counts_clear_own_reads():
    saved = {"teams": {"red": [1, 2, 3], "blue": [4, 5, 6]}, "tracklets": [
        {"team": 1, "obs": [[10.0], [20.0]], "reads": {"1": 3.0}},
        {"team": 2, "obs": [[5.0], [8.0]], "reads": {"1": 4.0, "2": 1.0}},  # reads another team more: not sure
        {"team": 3, "obs": [[1.0], [2.0]], "reads": {}},
    ]}
    spans = saved_read_spans(saved)
    assert spans["red0"] == [[10.0, 20.0]] and spans["red1"] == [] and spans["red2"] == []


def test_reefscape_times_official_branches_from_spot_states(monkeypatch):
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as R

    ts = np.arange(0.0, 160.0, 0.25)
    step = lambda at: np.where(ts < at, 0.02, 0.98).round(3).tolist()  # noqa: E731
    spots = {"times": ts.tolist(), "spots": [
        {"alliance": "red", "branch": "A", "level": "L4", "view": v, "p": step(70.0), "cover": [0.0] * len(ts)}
        for v in ("wide", "cam")] + [
        {"alliance": "red", "branch": "B", "level": "L2", "view": "wide", "p": step(12.0), "cover": [0.0] * len(ts)}]}
    ctx = SimpleNamespace(spot_states=spots, clock=SimpleNamespace(auto_end_vt=18.0, auto_len=15.0, teleop_end_vt=153.0))
    nodes = [{"branch": "A", "level": "L4", "phase": "teleop", "t": 95.0, "fit": 0.9},
             {"branch": "B", "level": "L2", "phase": "auto"},
             {"branch": "C", "level": "L3", "phase": "teleop", "t": 40.0, "fit": 0.9}]  # no patches: left as it was
    monkeypatch.setattr(R, "SPOT_MODE", "replace")
    out = R.Reefscape2025._spot_times(ctx, "red", nodes)
    assert abs(out[0]["t"] - 70.0) <= 0.25 and out[0]["views"] == ["spots"]
    assert abs(out[1]["t"] - 12.0) <= 0.25
    assert out[2] == nodes[2]
    monkeypatch.setattr(R, "SPOT_MODE", "fill")  # only branches the detector boxes left untimed
    out = R.Reefscape2025._spot_times(ctx, "red", nodes)
    assert out[0]["t"] == 95.0 and abs(out[1]["t"] - 12.0) <= 0.25
    monkeypatch.setattr(R, "SPOT_MODE", "off")
    assert R.Reefscape2025._spot_times(ctx, "red", nodes) == nodes
