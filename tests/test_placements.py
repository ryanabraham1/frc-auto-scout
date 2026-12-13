from types import SimpleNamespace

import numpy as np
import pytest

from autoscout.games.template_new_season import NewSeason
from autoscout.vision.placements import Target, resolve
from scripts.audit_placements import audit, result_rows


def context(times, visitors):
    tracks = {f"blue{i}": [(t, 1. if start <= t <= end else 6., 2., True) for t in times]
              for i, (start, end) in enumerate(visitors)}
    return SimpleNamespace(match=SimpleNamespace(teams=lambda a: [11, 22] if a == "blue" else []),
                           tracks=tracks, team_at=lambda slot, t: [11, 22][int(slot[-1])])


def target(location="left"):
    return Target("blue", location, "high", "auto", (1., 3., 1.8), (1., 2.), 0., 15.)


def camera(times, moment, name="wide", location="left"):
    return dict(alliance="blue", location=location, level="high", view=name,
                p=np.where(times < moment, .01, .99), cover=np.zeros(len(times)))


def test_template_delayed_reveal_and_fast_second_placement():
    ts = np.arange(0., 15., .1)
    ctx = context(ts, [(4., 5.), (12., 14.)])
    delayed = dict(camera(ts, 9.5), cover=((ts > 4.4) & (ts < 9.5)).astype(float))
    second = dict(camera(ts, 5.5, location="right"), cover=((ts > 4.9) & (ts < 5.5)).astype(float))
    ctx.spot_states = dict(times=ts, spots=[delayed, camera(ts, 30., "close"), second])
    game = object.__new__(NewSeason)
    game.occupied_targets = lambda ctx: [target(), target("right")]
    result = game.analyze(ctx)
    assert [e["team"] for e in result["events"]] == [11, 11]
    assert result["teams"][11]["placements"] == 2
    assert result["placements"][0]["t"] <= 5.
    assert result["placements"][0]["observed_t"] == pytest.approx(9.5)


def test_clear_empty_frames_rule_out_an_earlier_passer():
    ts = np.arange(0., 15., .1)
    ctx = context(ts, [(4., 5.)])
    row, = resolve(ctx, [target()], dict(times=ts, spots=[camera(ts, 9.5)]))
    assert row["team"] is None and row["status"] == "no robot"


def test_no_scorer_from_static_or_missing_views():
    ts = np.arange(0., 15., .1)
    ctx = context(ts, [(4., 6.)])
    for views in [[], [camera(ts, -1.)], [camera(ts, 50.)], [dict(camera(ts, 5.), cover=np.ones(len(ts)))]]:
        row, = resolve(ctx, [target()], dict(times=ts, spots=views))
        assert row["team"] is None and row["t"] is None


def test_two_robots_are_reviewable_and_duplicates_are_rejected():
    ts = np.arange(0., 15., .1)
    ctx = context(ts, [(4., 6.), (4., 6.)])
    obs = dict(times=ts, spots=[camera(ts, 5.)])
    row, = resolve(ctx, [target()], obs)
    assert row["team"] is None and len(row["candidates"]) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        resolve(ctx, [target(), target()], obs)


def test_audit_requires_independent_scorer_labels_and_counts_all_misses():
    base = dict(alliance="blue", level="high", phase="auto")
    expected = [dict(base, location=k, team=11, t=4.) for k in "ABCDE"]
    actual = [dict(base, location=k, team=11, t=4.) for k in "AABF"]
    actual.extend([dict(base, location="C", team=None, t=8.), dict(base, location="D", team=22, t=4.)])
    report = audit(expected, actual)
    assert report["scorer_labels"] == 5 and report["correct_scorer"] == 1
    assert report["correct_time"] == 2
    assert {issue[-1] for issue in report["issues"]} == {
        "duplicate", "missing", "unexpected", "wrong time", "unresolved scorer", "wrong scorer"}
    assert audit([dict(base, location="B")], [actual[2]])["scorer_labels"] == 0


def test_2025_audit_uses_placement_time():
    e = dict(alliance="red", phase="auto", team=42, t=20., node=dict(branch="K", level="L4", t=11.))
    row, = result_rows(dict(year=2025, events=[e]))
    assert row["location"] == "K" and row["t"] == 11.
