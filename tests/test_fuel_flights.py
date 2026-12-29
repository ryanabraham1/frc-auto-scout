"""FUEL flights measured in metres (vision/fuel_flights.py), and what the 2026 analysis makes of them. No model runs."""
from types import SimpleNamespace

import numpy as np
import pytest

from autoscout.field import FieldModel
from autoscout.games.base import MatchContext
from autoscout.games.rebuilt2026 import Rebuilt2026, drawn_arc
from autoscout.vision import camera3d, fuel_flights as ff

FPS = 30.0
SIZE, AREA = (1920, 1080), (0, 0, 1920, 700)
HUB = ff.HUBS[0]  # red's


@pytest.fixture(scope="module")
def cam():
    return camera3d.load_event_camera("2026cmptx")


def shot(at, to, up, z0=0.57, z1=ff.HUB_Z):
    """Speed that takes a ball from `at` to `to` when it leaves upward at `up` (drag found by trying)."""
    v = np.array([0.0, 0.0, up])
    for _ in range(8):
        X = np.r_[at, z0, v][None]
        t, p = ff.comes_down(X, z1)
        v[:2] += (np.array(to) - p[0]) / t[0]
    return v


def filmed(cam, balls, n=200, noise=0.4, seed=1):
    """Marks of balls [(picture of launch, place, speed, height it ends at)], and of one that lies still."""
    g, rows = np.random.default_rng(seed), []
    for f0, at, v, end in balls:
        X = np.r_[at, 0.57, v][None]
        stop = ff.comes_down(X, end)[0][0]
        F = np.arange(np.ceil(f0), f0 + stop * FPS)
        uv = cam.project(ff.fly(X, (F - f0)[None] / FPS)[0][0]) + g.normal(0, noise, (len(F), 2))
        rows.append(np.c_[F, uv, np.ones(len(F))])
    still = cam.project([[8.0, 3.0, ff.R]])[0]
    rows.append(np.c_[np.arange(n), np.tile(still, (n, 1)), np.ones(n)])
    M = np.concatenate(rows)
    M = M[(M[:, 2] > 3) & (M[:, 2] < AREA[3] - 3) & (M[:, 1] > 3) & (M[:, 1] < 1917)]
    M = M[np.argsort(M[:, 0], kind="stable")]
    return {"t": 10 + np.arange(n) / FPS, "n": np.bincount(M[:, 0].astype(int), minlength=n), "marks": M[:, 1:]}


def standing(**places):
    return {f"{a}{i}": [(10 + k / 10, *places.get(f"{a}{i}", (1.0 + 14 * (a == "red"), 0.7 + 3 * i)), True, None) for k in range(80)]
            for a in ("red", "blue") for i in range(3)}


def test_flying_forth_and_back_ends_where_it_began():
    X = np.array([[14.0, 3.0, 0.57, -2.0, 1.0, 6.5]])
    p, v = ff.fly(X, np.array([[0.8]]))
    back, _ = ff.fly(np.c_[p[:, 0], v[:, 0]], np.array([[-0.8]]))
    assert np.abs(back[0, 0] - X[0, :3]).max() < 0.03


def test_two_robots_firing_at_once_each_get_their_balls_and_their_misses(cam):
    a, b = (14.2, 3.0), (13.4, 5.6)
    balls = [(20 + 5 * k, a, shot(a, HUB + (0.1, 0.0), 6.0), ff.HUB_Z) for k in range(14)]
    balls += [(22 + 7 * k, b, shot(b, HUB, 6.3), ff.HUB_Z) for k in range(8)]
    balls += [(110 + 9 * k, b, shot(b, HUB + (-1.1, -0.9), 6.3), ff.R) for k in range(4)]
    got = ff.launches(filmed(cam, balls), cam, standing(red0=a, red1=b), SIZE, AREA)
    who = [L.arc["slot"] for L in got]
    assert (who.count("red0"), who.count("red1"), len(got)) == (14, 12, 26)
    assert sum(L.target == "red_hub" for L in got) == 22
    assert all(L.target is None for L in got if L.release_t > 10 + 109 / FPS and L.arc["slot"] == "red1")
    first = min(got, key=lambda L: L.release_t)
    assert abs(first.release_t - (10 + 20 / FPS)) < 0.06 and np.abs(np.array(first.arc["p"][:2]) - a).max() < 0.35
    assert abs(first.entry_t - first.release_t - ff.comes_down(np.r_[a, 0.57, balls[0][2]][None], ff.HUB_Z)[0][0]) < 0.08


def test_no_marks_no_flights(cam):
    empty = {"t": 10 + np.arange(60) / FPS, "n": np.zeros(60, int), "marks": np.zeros((0, 3))}
    assert ff.launches(empty, cam, standing(), SIZE, AREA) is None


def test_a_robot_not_seen_for_a_while_may_be_further_off():
    rows = [(t / 10, 5.0, 2.0, not 20 <= t < 60, None) for t in range(100)]
    r = ff.tracked({"red0": rows}, 0.0, 300, FPS)
    assert r.sd[15, 0] == ff.RELEASE_SXY and 0.6 < r.sd[120, 0] <= np.hypot(ff.RELEASE_SXY, 1.0)


def entry(slot, t, sure=1.0, n=1):
    return SimpleNamespace(entry_t=t, release_t=t - 1.0, n_pieces=n, arc={"slot": slot, "in": sure, "at_hub": True})


def scored(jumps):
    return MatchContext(None, FieldModel.load(2026), None,
                        SimpleNamespace(auto_end_vt=20.0, teleop_end_vt=160.0, phase=lambda t: ("auto", 20.0 - t)),
                        SimpleNamespace(deltas=lambda alliance: jumps if alliance == "red" else []), {}, {"red0": 1, "red1": 2}, {}, {})


def test_points_go_to_whose_balls_fell_in_just_before_however_late_the_score_is():
    balls = [entry("red0", 1 + 0.4 * k) for k in range(20)] + [entry("red1", 12 + 0.4 * k) for k in range(12)] + [entry("HP_red", 18.0)]
    ctx = scored([(L.entry_t + 1.7, 1) for L in balls])
    plugin = Rebuilt2026()
    lag = plugin.count_lag(ctx, balls)
    assert abs(lag - 1.7) < 0.15
    out, credit = plugin.entry_weights(ctx, "red", [1, 2], balls, lag)
    assert abs(sum(out[1].values()) - 20) < 0.1 and abs(sum(out[2].values()) - 12) < 0.4 and sum(out["HP"].values()) > 0.6
    assert {c["team"] for c in credit} == {1, 2}


def test_what_the_replay_draws():
    L = SimpleNamespace(arc={"slot": "red0", "t": 5.0, "end": 6.1, "p": [14.0, 3.0, 0.57], "to": [11.9, 4.0, 1.83], "at_hub": True, "in": 0.9})
    assert drawn_arc(L)["arc"] == [1.1, 1400, 300, 57, 1190, 400, 183, 1]
    L.arc["at_hub"] = False
    assert drawn_arc(L)["arc"][-1] is None


def test_a_defender_beside_the_shooter_gets_none_of_its_balls(cam):
    at = np.array([14.6, 3.2])
    balls = [(30 + 7 * k, at, shot(at, HUB + (0.03 * (k % 5 - 2), 0.0), 6.3 + 0.04 * (k % 4)), ff.HUB_Z) for k in range(12)]
    table = filmed(cam, balls)
    tracks = standing(red1=(14.9, 3.6), blue2=(14.6, 3.15))  # the defender's place is even the nearer one
    got = ff.launches(table, cam, tracks, SIZE, AREA)
    assert len(got) >= 10 and {L.arc["slot"] for L in got} == {"red1"}
