"""Who holds an algae, and who let go of one beside the BARGE (vision/held_pieces.py, 2025 NET credit)."""
import numpy as np

from autoscout.vision import held_pieces as hp


def _camera():
    """A broadcast-like camera: 20 m behind the y=W side at mid field, 6 m up, looking at the field centre."""
    import cv2

    from autoscout.vision import camera3d as c3

    centre = np.array([8.0, 20.0, 6.0])
    look = np.array([8.3, 4.0, 0.5]) - centre
    z = look / np.linalg.norm(look)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return c3.Camera(f=1330.0, cx=960.0, cy=330.0, k1=0.0, rvec=cv2.Rodrigues(R)[0].ravel(), tvec=-R @ centre,
                     size=(1920, 1080))


def _ball(cam, x, y, z, radius=0.205):
    px = cam.project(np.array([[x, y, z]]))[0]
    return (float(px[0]), float(px[1]), float(cam.K[0, 0]) * radius / float(cam.depth(np.array([[x, y, z]]))[0]))


def test_each_robot_gets_the_piece_on_top_of_it():
    cam = _camera()
    robots = {"blue0": (6.0, 2.0), "blue1": (7.5, 6.0)}
    held = hp.assign(cam, [_ball(cam, 7.5, 6.0, 2.0)], robots, 0.205)
    assert held["blue1"] > 1.5 and held["blue0"] == -1.0  # one holds it up, the other is plainly empty


def test_two_robots_close_together_each_hold_one_piece_not_neither():
    # Two robots one behind the other, each with a piece up: both pieces fit both robots' lines. A robot
    # controls one piece at most, so each holds one; neither is read as empty (that would be a release).
    cam = _camera()
    robots = {"blue0": (6.9, 4.4), "blue1": (6.9, 5.2)}
    balls = [_ball(cam, 6.9, 4.4, 1.9), _ball(cam, 6.9, 5.2, 2.2)]
    held = hp.assign(cam, balls, robots, 0.205)
    assert held.get("blue0", -1) >= 1.0 and held.get("blue1", -1) >= 1.0


def test_a_piece_two_free_robots_fit_equally_is_nobodys_and_neither_is_empty():
    cam = _camera()
    robots = {"blue0": (6.9, 4.4), "blue1": (6.9, 4.5)}
    held = hp.assign(cam, [_ball(cam, 6.9, 4.45, 1.9)], robots, 0.205)
    assert held == {}  # unknown for both: not proof either let go of anything


def test_a_piece_in_the_goal_is_not_held():
    cam = _camera()
    net = ((8.774 - .35, 0.2, 1.9), (8.774 + .35, 7.85, 2.8))
    b = _ball(cam, 8.774, 5.0, 2.3)
    balls = np.array([[1.0, -1, -1, 0], [1.0, b[0], b[1], b[2]]], np.float32)
    tracks = {"blue0": [(1.0, 8.3, 5.0, True, None)]}
    assert hp.holding(cam, balls, tracks, 0.205)["blue0"][0][1] >= 1.0  # on its line, it would be held...
    assert hp.holding(cam, balls, tracks, 0.205, exclude=[net])["blue0"] == [[1.0, -1.0]]  # ...but it's scored


def test_release_is_the_last_moment_held_before_being_seen_without_it():
    held = [[t / 10, 2.0] for t in range(300, 330)]
    # lost behind the BARGE's banner for 1.5 s, then seen empty: it let go at the last sighting holding it
    empty = [[t / 10, -1.0] for t in range(345, 360)]
    assert hp.releases(held + empty) == [(30.0, 32.9)]


def test_no_release_while_it_still_holds_one_or_held_too_briefly():
    flicker = [[30.0, 2.0], [30.1, 2.0], [30.2, 2.0], [30.3, -1.0], [30.4, 2.0], [30.5, 2.0]]
    assert hp.releases(flicker) == []  # one empty frame between sightings holding it
    brief = [[30.0, 2.0], [30.1, -1.0], [30.2, -1.0], [30.3, -1.0], [30.4, -1.0]]
    assert hp.releases(brief) == []
    low = [[t / 10, 0.3] for t in range(300, 320)] + [[t / 10, -1.0] for t in range(320, 330)]
    assert hp.releases(low) == []  # carried low (an intake), never raised to shoot


def test_net_scores_go_to_the_robots_that_let_go_beside_the_barge(monkeypatch):
    """2025cmptx f1m1: three blue robots each raised an algae at the BARGE and let go within 0.6 s; the
    three NET scores posted 1-3 s later must go one to each, not all to the one standing closest."""
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as r

    plugin = r.Reefscape2025()
    teams = {"blue0": 2910, "blue1": 1323, "blue2": 4272}
    released = [{"t": 32.93, "slot": "blue2", "x": 7.9, "y": 6.0, "held": 3.3},
                {"t": 33.33, "slot": "blue1", "x": 7.0, "y": 6.5, "held": 2.4},
                {"t": 33.53, "slot": "blue0", "x": 7.5, "y": 4.4, "held": 3.3},
                {"t": 33.6, "slot": "red0", "x": 9.7, "y": 4.0, "held": 4.0}]
    monkeypatch.setattr(plugin, "algae_releases", lambda ctx: released)
    ctx = SimpleNamespace(match=SimpleNamespace(teams=lambda a: [2910, 1323, 4272]),
                          team_at=lambda slot, t: teams.get(slot))
    near = {2910: .1, 1323: .1, 4272: .8}  # proximity alone: 4272, every time
    actions = [{"t": t, "cat": "net", "p": dict(near), "conf": .5} for t in (34.53, 34.53, 35.54)]
    plugin._match_algae(ctx, "blue", actions)
    winners = [max(A["p"], key=A["p"].get) for A in actions]
    assert sorted(winners) == [1323, 2910, 4272]
    assert all("released" in A for A in actions)


def _hp_case(mode, monkeypatch):
    from collections import defaultdict
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as r

    monkeypatch.setattr(r, "HP_NET", mode)
    plugin = r.Reefscape2025()
    weights = {ph: defaultdict(lambda: defaultdict(float)) for ph in ("auto", "teleop")}
    for who in (1, 2):
        weights["teleop"][who]["net"] = 1.0
    events = [{"t": 40.0, "alliance": "red", "kind": "processor", "team": 4},
              # blue: a NET before any red PROCESSOR post (can't be the human player), a robot seen shooting,
              # and one nobody was seen shooting after the PROCESSOR post
              {"t": 30.0, "alliance": "blue", "kind": "net", "phase": "teleop", "team": 1, "shares": {"1": .6}, "_w": {1: 1.0}},
              {"t": 45.0, "alliance": "blue", "kind": "net", "phase": "teleop", "team": 1, "shares": {"1": .9},
               "released": {"t": 44.0, "team": 1}, "_w": {1: .0}},
              {"t": 50.0, "alliance": "blue", "kind": "net", "phase": "teleop", "team": 2, "shares": {"2": .5}, "_w": {2: 1.0}}]
    ctx = SimpleNamespace(match=SimpleNamespace(breakdown={"red": {"wallAlgaeCount": 1}, "blue": {"wallAlgaeCount": 0}}))
    n = plugin._human_player_net(ctx, events, weights)
    return n, events, weights


def test_the_human_player_throws_only_what_the_other_alliance_processed(monkeypatch):
    n, events, weights = _hp_case("all", monkeypatch)
    assert n == {"red": 0, "blue": 1}
    hp = [e for e in events if e.get("human_player")]
    # one throw, after the PROCESSOR post, and the NET no robot was seen shooting
    assert [e["t"] for e in hp] == [50.0] and hp[0]["team"] is None
    assert weights["teleop"][2]["net"] == 0.0 and weights["teleop"][1]["net"] == 1.0
    assert not any("_w" in e for e in events)


def test_no_human_player_throws_when_switched_off(monkeypatch):
    n, events, _ = _hp_case("off", monkeypatch)
    assert n == {"red": 0, "blue": 0} and not any(e.get("human_player") for e in events)


def _z(*runs):
    """Samples at 10 Hz from t = 30 s: (height, count) runs, or a list of heights as they are."""
    zs = [z for r in runs for z in (r if isinstance(r, list) else [r[0]] * r[1])]
    return [[round(30 + i / 10, 2), z] for i, z in enumerate(zs)]


def test_a_piece_lowered_in_its_hands_was_not_let_go_of(monkeypatch):
    carried = _z((1.3, 10), [1.1, 0.95, 0.8], (0.8, 15))
    assert hp.releases(carried) == []
    # nor when it lets go of it down there (the PROCESSOR, the carpet): that is no shot
    assert hp.releases(carried + [[34.0 + i / 10, -1.0] for i in range(10)]) == []
    monkeypatch.setattr(hp, "LOWERED", False)  # what it said before: three sightings under 1 m were a release
    assert hp.releases(carried) == [(30.0, 31.0)]


def test_a_shot_right_after_raising_it_again_still_counts():
    assert hp.releases(_z((2.0, 5), [1.6, 1.3, 0.95, 0.75, 1.05], (1.4, 3), (-1.0, 6))) == [(30.0, 31.2)]


def test_heights_that_waver_around_the_threshold_are_one_hold():
    assert hp.releases(_z([1.1, 1.0, 0.9, 1.0, 1.1, 0.9, 0.9], (-1.0, 6))) == [(30.0, 30.6)]
    # flicker, then seen again a little lower: still its own
    assert hp.releases(_z((1.2, 5), (-1.0, 2), (0.9, 10))) == []


def test_another_piece_on_the_carpet_does_not_hide_a_release():
    # it shot from 1.9 m; the next blob on its line lies at 0.2 m, farther down than a hand moves in 0.1 s
    assert hp.releases(_z((1.9, 8), (0.2, 6))) == [(30.0, 30.7)]


def test_an_algae_shot_seen_twice_is_credited_once(monkeypatch):
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as r

    counted = r.Reefscape2025._shot_counted
    shot = [{"t": 40.0, "team": 1}]
    assert not counted(SimpleNamespace(t0=40.4), 2, shot)  # another robot's launch
    assert not counted(SimpleNamespace(t0=45.0), 1, shot)  # another shot of its own
    assert counted(SimpleNamespace(t0=40.4), 1, shot) and shot == []  # the one let go of at 40.0 s
    assert not counted(SimpleNamespace(t0=41.0), 1, shot)  # one release is one shot
    assert counted(SimpleNamespace(t0=50.0, kind="net_shot"), 1, [])  # its flight was paired itself
    monkeypatch.setattr(r, "NET_LAUNCH", "all")
    assert not counted(SimpleNamespace(t0=50.0, kind="net_shot"), 1, [])


def test_pieces_that_touch_in_the_picture_are_told_apart():
    import cv2

    frame = np.zeros((400, 600, 3), np.uint8)
    teal = cv2.cvtColor(np.uint8([[[90, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    for x in (200, 234):
        cv2.circle(frame, (x, 200), 20, teal, -1)
    cv2.circle(frame, (400, 100), 20, teal, -1)
    seen = hp.BallFinder((78, 60, 80), (100, 255, 255)).step(0.0, frame)
    assert sorted(round(b[1], -1) for b in seen) == [200, 230, 400]
    assert all(16 <= b[3] <= 22 for b in seen)
