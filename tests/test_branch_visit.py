from types import SimpleNamespace

import numpy as np

from autoscout.games.reefscape2025 import Reefscape2025
from autoscout.vision import branch_visit, reef3d, spot_state


def test_delayed_reveal_prefers_visit_to_single_frame_crossing():
    t = np.arange(10., 17., .1)
    p = np.column_stack((t, np.where(t < 12, .1, 3.), t * 0, np.ones(len(t))))
    other = p.copy()
    other[:, 1] = 3.
    other[-5, 1] = 0.
    got = branch_visit.visit({1: p, 2: other}, np.zeros(2), 16.7, 10., 25., [12.])
    assert got[0] == 1 and got[1] < 12


def test_unbounded_predictions_cannot_place_a_piece():
    ctx = SimpleNamespace(tracks={"blue0": [(t, 1, 2, t in (1, 4)) for t in range(8)]},
                          team_at=lambda slot, t: 42)
    samples = branch_visit.trajectories(ctx, "blue", [42])[42]
    assert list(samples[:, 0]) == [1, 2, 3, 4]
    assert 0 < samples[1, 3] < 1


def test_blind_view_does_not_veto_clear_transition():
    ts = np.arange(0, 30, .25)
    empty = np.full_like(ts, .01)
    clear = np.where(ts < 12, .01, .99)
    t, sharp = spot_state.resolved_fill(ts, [(empty, empty), (clear, empty)], 1, 29, .6)
    assert abs(t - 12) < .3 and sharp >= .85


def test_two_fast_branch_scores_stay_with_the_observed_robot():
    actions = [dict(t=t, piece="coral", cat="L4", p={1: .2, 2: .8},
                    node={"level": "L4", "at_spot": {"1": .95, "2": .02}}) for t in (10., 10.7)]
    assert all(p[1] > .8 for p in Reefscape2025.assign_actions(actions, [1, 2]))


def test_official_fill_without_a_scoreboard_jump(monkeypatch):
    game = Reefscape2025()
    match = SimpleNamespace(event_key="event", teams=lambda a: [1, 2], breakdown={"blue": {"present": True}})
    ctx = SimpleNamespace(coral_obs=[1], cam3d=object(), match=match, tracks={}, clock=None)
    node = dict(branch="J", level="L4", t=11., fit=1., phase="auto")
    monkeypatch.setattr(reef3d, "views", lambda *args: {})
    monkeypatch.setattr(reef3d, "official_nodes", lambda *args: [node])
    monkeypatch.setattr(reef3d, "node_fills", lambda *args: [node])
    monkeypatch.setattr(game, "_spot_evidence", lambda *args: lambda *args: ({1: .98, 2: .02}, {}))
    monkeypatch.setattr(game, "_credit", lambda *args: ({1: .5, 2: .5}, .5))
    actions = []
    game._match_nodes(ctx, "blue", actions)
    assert len(actions) == 1
    result = actions[0]["node"]
    assert result["posted_t"] is None and result["t"] == 11.
    assert np.allclose(result["center_m"], np.mean(reef3d.coral_ends("blue", "J", "L4"), axis=0), atol=.0001)
