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


def test_fill_candidates_offers_what_each_view_saw():
    ts, clear = np.arange(0, 100, 0.25), np.zeros(400)
    step = lambda at: np.where(ts < at, 0.05, 0.95)  # noqa: E731
    got = [t for t, _ in S.fill_candidates(ts, [(step(30.0), clear), (step(70.0), clear)], 5, 95)]
    assert any(abs(t - 30) <= 0.25 for t in got) and any(abs(t - 70) <= 0.25 for t in got)
    # a resting box says which of the two
    assert abs(S.fill_candidates(ts, [(step(30.0), clear), (step(70.0), clear)], 5, 95, [(30.5, 0.75, 0.6)])[0][0] - 30) <= 1.0


def test_fill_candidates_ignores_a_view_that_never_saw_it_fill():
    ts, clear = np.arange(0, 100, 0.25), np.zeros(400)
    never, step = np.full(400, 0.05), np.where(ts < 40, 0.05, 0.95)
    assert S.fill_candidates(ts, [(never, clear)], 5, 95) == []
    best = S.fill_candidates(ts, [(never, clear), (step, clear)], 5, 95)[0]
    assert abs(best[0] - 40) <= 0.25 and best[1] > 0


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


def test_reefscape_picks_the_fill_a_robot_was_there_for():
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as R

    ts = np.arange(0.0, 160.0, 0.25)
    view = lambda at: {"alliance": "red", "branch": "A", "level": "L4", "p": np.where(ts < at, 0.05, 0.95).tolist(),  # noqa: E731
                       "cover": [0.0] * len(ts)}
    ctx = SimpleNamespace(spot_states={"times": ts.tolist(), "spots": [view(50.0), view(90.0)]},
                          clock=SimpleNamespace(auto_end_vt=18.0, auto_len=15.0, teleop_end_vt=153.0))
    node = {"branch": "A", "level": "L4", "phase": "teleop"}
    for real in (50.0, 90.0):
        at = lambda _pose, t0, t1: ({1: float(t0 <= real <= t1)}, {})  # noqa: E731
        late = [{"cat": "L4", "phase": "teleop", "t": 91.0}]  # the score was entered then either way
        assert abs(R.Reefscape2025._spot_times(ctx, "red", [node], at, late)[0]["t"] - real) <= 0.25


def _seen(ts, full, cover=0.0, hi=0.97, lo=0.02):
    return [hi if f else lo for f in full], [cover] * len(ts)


def test_a_spot_nobody_filled_is_not_read_as_filled():
    ts = np.arange(0.0, 60.0, 0.25)
    held = (ts > 20) & (ts < 22)  # a coral held in front of the branch, then taken away
    assert S.read_fill(ts, [_seen(ts, held)], 0.0, 58.0)[0] is None
    assert S.read_fill(ts, [_seen(ts, held * 0)], 0.0, 58.0)[0] is None
    assert S.read_fill(ts, [], 0.0, 58.0) == (None, 0.0)


def test_a_filled_spot_is_read_with_its_time_though_a_robot_hid_it():
    ts = np.arange(0.0, 60.0, 0.25)
    wide, cover = np.where(ts >= 30, 0.97, 0.02), np.zeros(len(ts))
    hidden = (ts > 35) & (ts < 45)
    wide[hidden], cover[hidden] = 0.02, 1.0
    t, odds = S.read_fill(ts, [(wide, cover)], 0.0, 58.0)
    assert abs(t - 30.0) <= 0.5 and odds > S.FULL_ODDS


def test_the_reef_is_read_from_the_scan_with_no_score_or_official_map():
    from autoscout.vision import reef3d

    ts = np.arange(1.0, 157.0, 0.25)
    clock = {"auto_end_vt": 17.0, "auto_len": 15, "teleop_end_vt": 154.0}
    fills = {("red", "A", "L4"): 9.0, ("red", "B", "L2"): 100.0, ("blue", "C", "L3"): 50.0, ("red", "D", "L3"): None}
    spots = {"times": ts.tolist(), "spots": []}
    for (alliance, branch, level), t in fills.items():
        for view in ("wide", "cam"):
            p, cover = _seen(ts, ts >= (1e9 if t is None else t))
            spots["spots"].append({"alliance": alliance, "branch": branch, "level": level, "view": view, "p": p, "cover": cover})
    got = reef3d.read_reef([], {}, "red", spots, clock)
    assert [(n["branch"], n["level"], n["phase"]) for n in got] == [("A", "L4", "auto"), ("B", "L2", "teleop")]
    assert abs(got[0]["t"] - 9.0) <= 0.5 and abs(got[1]["t"] - 100.0) <= 0.5
