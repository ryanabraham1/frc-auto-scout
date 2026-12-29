"""Where a large piece goes and who sent it (vision/piece_paths.py), and the 2025 ALGAE credit made from it."""
from types import SimpleNamespace

import numpy as np
import pytest

from autoscout.games import reefscape2025 as r25
from autoscout.vision import piece_paths as pp
from tests.test_held_pieces import _ball, _camera

R = 0.205
NET = {"net": ((8.55, 4.15, 1.95), (9.0, 7.8, 2.45))}
STATION = {"human": ((9.05, 8.45, 0.2), (10.95, 9.9, 2.4))}


def _seen(cam, points, t0=0.0):
    """Sightings ten times a second of a piece at these places."""
    return np.array([(t0 + i / 10, *_ball(cam, *p)) for i, p in enumerate(points)], float)


def _throw(a, b, n=8):
    s = np.linspace(0, 1, n)[:, None]
    p = np.array(a) + (np.array(b) - np.array(a)) * s
    p[:, 2] += 0.6 * (4 * s * (1 - s))[:, 0]
    return [tuple(q) for q in p]


def _track(x, y, n=60):
    return [(i / 10, x, y, True, None) for i in range(n)]


def test_a_carried_piece_put_in_the_goal_is_its_robots():
    cam = _camera()
    carried = [(5.5 + 0.1 * i, 6.0, 1.0) for i in range(20)]
    P = _seen(cam, carried + _throw((7.5, 6.0, 1.5), (8.75, 6.0, 2.2)) + [(8.75, 6.0, 2.2)] * 10)
    tracks = {"a": [(i / 10, 5.5 + 0.1 * min(i, 20), 6.0, True, None) for i in range(40)], "b": _track(6.5, 3.0)}
    [e] = pp.entries(pp.link(P), pp.Boxes(cam, NET, R))
    assert 1.9 < e["t"] < 2.8 and list(e["goals"]) == ["net"]
    had = pp.origins(cam, e["back"], pp.seen_at(tracks), pp.Boxes(cam, STATION, R), R)
    assert max(had, key=had.get) == "a"


def test_a_throw_that_passes_a_robot_is_the_human_players():
    cam = _camera()
    P = _seen(cam, [(9.6, 8.9, 1.5)] * 5 + _throw((9.6, 8.9, 1.5), (8.8, 6.5, 2.2)) + [(8.8, 6.5, 2.2)] * 10)
    [e] = pp.entries(pp.link(P), pp.Boxes(cam, NET, R))
    had = pp.origins(cam, e["back"], pp.seen_at({"a": _track(9.3, 7.6)}), pp.Boxes(cam, STATION, R), R)
    assert max(had, key=had.get) == "human"


def test_one_that_bounces_out_or_was_always_there_did_not_go_in():
    cam = _camera()
    goals = pp.Boxes(cam, NET, R)
    out = _throw((7.5, 6.0, 1.5), (8.75, 6.0, 2.2)) + _throw((8.75, 6.0, 2.2), (6.8, 6.0, 0.2), 10) + [(6.8, 6.0, 0.2)] * 5
    assert pp.entries(pp.link(_seen(cam, out)), goals) == []
    assert pp.entries(pp.link(_seen(cam, [(8.75, 6.0, 2.2)] * 20)), goals) == []


def test_a_piece_hidden_for_a_moment_is_still_one_piece():
    cam = _camera()
    P = _seen(cam, [(7.4, 6.0, 1.5)] * 10 + _throw((7.4, 6.0, 1.5), (8.75, 6.0, 2.2)) + [(8.75, 6.0, 2.2)] * 30)
    P = P[(P[:, 0] < 1.15) | (P[:, 0] > 1.75) & (P[:, 0] < 2.5) | (P[:, 0] > 3.2)]  # lost in flight, and once in the net
    E = pp.entries(pp.link(P), pp.Boxes(cam, NET, R))
    assert len(E) == 1 and E[0]["back"][0, 0] < 0.1


def test_a_goal_that_is_passed_through_counts_each_visit():
    cam = _camera()
    slot = {"slot": ((11.3, 7.95, 0.25), (11.8, 8.7, 0.75))}
    P = _seen(cam, [(11.5, 5.0 + 0.3 * i, 0.5) for i in range(20)])  # through it and on
    [e] = pp.entries(pp.link(P), pp.Boxes(cam, slot, R), through=["slot"])
    assert 0.6 < e["t"] < 1.3


def _sent(monkeypatch, sent, posts, cat, official):
    """Decoded blue scores at these times after the algae `sent` were given to them."""
    plugin = r25.Reefscape2025()
    monkeypatch.setattr(plugin, "algae_sent", lambda ctx: sent)
    monkeypatch.setattr(plugin, "official_counts", lambda bd: {"teleop": {"net": official, "processor": official}})
    monkeypatch.setattr(plugin, "_credit", lambda *a: ({1: 1.0}, 0.3))
    ctx = SimpleNamespace(match=SimpleNamespace(teams=lambda a: [1, 2, 3], breakdown={"blue": {"any": 1}}))
    actions = [{"t": t, "cat": cat, "p": {1: 1.0}, "conf": 0.3} for t in posts]
    assert plugin._match_sent(ctx, "blue", actions)
    return actions


def _algae(t, by, cat="net", sure=1.0):
    return {"t": t, "alliance": "blue", "cat": cat, "by": by, "sure": sure, "p": {by: 1.0} if by in (1, 2, 3) else {}}


def test_each_score_goes_to_who_sent_its_algae_however_late_it_posts(monkeypatch):
    A = _sent(monkeypatch, [_algae(10, 2), _algae(20, "human_player"), _algae(30, 3)], [12.5, 38.0, 41.0], "net", 3)
    assert max(A[0]["p"], key=A[0]["p"].get) == 2 and max(A[2]["p"], key=A[2]["p"].get) == 3
    assert A[1]["nobody"] == "human_player" and A[1]["p"] == {}


def test_a_robot_of_the_other_alliance_earns_nobody_the_processor(monkeypatch):
    [A] = _sent(monkeypatch, [_algae(10, 77, "processor")], [12.0], "processor", 1)
    assert A["nobody"] == 77 and A["p"] == {}


@pytest.mark.parametrize("posts, official, credited", [([12.5], 2, [2, 3]), ([12.5, 21.0, 60.0], 2, [2, 3, None])])
def test_scores_misread_off_the_overlay_are_made_up_for(monkeypatch, posts, official, credited):
    A = _sent(monkeypatch, [_algae(10, 2), _algae(20, 3)], posts, "net", official)
    assert sorted(9 if a.get("extra") else max(a["p"], key=a["p"].get) for a in A) == sorted(c or 9 for c in credited)


def test_an_algae_that_went_in_long_before_or_after_is_not_the_scores(monkeypatch):
    [A] = _sent(monkeypatch, [_algae(10, 2), _algae(140, 3)], [56.0], "net", 1)
    assert "sent" not in A and A["p"] == {1: 1.0}


@pytest.mark.parametrize("processed, by", [(1, "human_player"), (0, 2)])
def test_a_human_player_throws_only_when_the_other_alliance_processed_one(processed, by):
    cam = _camera()  # an algae held in front of blue's human player, by a robot, then put in blue's NET
    P = _seen(cam, [(9.3, 8.6, 1.5)] * 10 + _throw((9.3, 8.6, 1.5), (8.8, 7.0, 2.2)) + [(8.8, 7.0, 2.2)] * 10)
    ctx = SimpleNamespace(balls={"algae": P}, cam3d=cam, tracks={"blue1": _track(9.3, 7.9)}, team_at=lambda slot, t: 2,
                          slot_of=lambda team, t: "blue1", match=SimpleNamespace(breakdown={"red": {"wallAlgaeCount": processed}}))
    [e] = r25.Reefscape2025().algae_sent(ctx)
    assert (e["alliance"], e["cat"], e["by"]) == ("blue", "net", by)
