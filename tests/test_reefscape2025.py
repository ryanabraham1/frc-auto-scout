import numpy as np

from autoscout.games.reefscape2025 import Reefscape2025
from autoscout.vision.element_changes import ElementWatcher


def _jump(points, score, allowed=None):
    allowed = allowed or {"net": 4, "teleop_L3": 4, "teleop_L2": 3, "leave": 3, "foul2": 2}
    return {"points": points, "allowed": allowed, "score": {k: score.get(k, 0.0) for k in allowed}}


def test_joint_decoding_follows_the_official_counts():
    # three +4 jumps with a robot equally near the reef and the barge: each alone would be "L3", but
    # officially there was one L3 and two NET algae
    need = {"net": 2, "teleop_L3": 1, "teleop_L2": 0, "leave": 0}
    jumps = [_jump(4, {"net": 0.5, "teleop_L3": 0.6}), _jump(4, {"net": 0.5, "teleop_L3": 0.6}),
             _jump(4, {"net": 0.9, "teleop_L3": 0.1})]
    out = Reefscape2025.decode_jumps(jumps, need, 0)
    flat = [k for c in out for k in c]
    assert flat.count("net") == 2 and flat.count("teleop_L3") == 1
    assert out[2] == ["net"]  # the clearest net jump stays net


def test_leave_points_are_not_read_as_coral():
    need = {"net": 0, "teleop_L3": 0, "teleop_L2": 0, "leave": 2}
    out = Reefscape2025.decode_jumps([_jump(3, {"teleop_L2": 0.8}), _jump(3, {"teleop_L2": 0.8})], need, 0)
    assert out == [["leave"], ["leave"]]


def test_one_robot_is_not_credited_two_quick_coral():
    # two coral 1 s apart, both robots at the reef, A slightly likelier each time: one each
    acts = [{"t": 10.0, "piece": "coral", "cat": "L4", "p": {1: 0.55, 2: 0.45}},
            {"t": 11.0, "piece": "coral", "cat": "L4", "p": {1: 0.55, 2: 0.45}}]
    cr = Reefscape2025.assign_actions(acts, [1, 2])
    assert abs(sum(c[1] for c in cr) - 1.0) < 0.25  # about one coral for team 1, not two
    far = [dict(a, t=a["t"] + 20 * i) for i, a in enumerate(acts)]
    cr = Reefscape2025.assign_actions(far, [1, 2])
    assert all(c[1] > 0.5 for c in cr)  # far apart: no constraint, each follows its likelihood


def test_watcher_finds_a_piece_that_stays_and_ignores_one_that_passes():
    w = ElementWatcher({"reef": (0, 0, 60, 60)}, (100, 100))
    for i in range(80):
        t = i * 0.25
        f = np.zeros((100, 100, 3), np.uint8)
        if t >= 10:
            f[20:30, 20:35] = 255  # coral placed at t=10 and left there
        if 4 <= t < 5:
            f[40:55, 40:55] = 255  # something white passing by for a second
        w.step(t, f)
    ch = w.changes(min_area=20)
    assert len(ch) == 1 and abs(ch[0]["t"] - 10) < 1.0 and 20 <= ch[0]["x"] <= 35


def test_algae_counter_decides_net_vs_coral():
    # a robot sits at the barge, so on positions alone this +4 would be NET; the algae counter didn't move
    need = {"net": 0, "teleop_L3": 1, "teleop_L2": 0, "leave": 0}
    j = _jump(4, {"net": 0.9, "teleop_L3": 0.1})
    j["algae"] = 0
    assert Reefscape2025.decode_jumps([j], need, 0) == [["teleop_L3"]]
    j["algae"] = 1
    assert Reefscape2025.decode_jumps([j], {**need, "net": 1, "teleop_L3": 0}, 0) == [["net"]]


def test_overlay_counter_deltas():
    from autoscout.overlay import ScoreSample, ScoreTimeline

    s = [ScoreSample(t, None, 0, 0) for t in (0.0, 0.5, 1.0, 1.5)]
    tl = ScoreTimeline(samples=s, clock=None, blue=np.zeros(4), red=np.zeros(4),
                       counters={"red_algae": np.array([0, 0, 1, 3])})
    assert tl.counter_deltas("red_algae") == [(1.0, 1), (1.5, 2)]
    assert tl.to_dict()["counters"]["red_algae"] == [0, 0, 1, 3]


def _fake_match(H_true, n=60, seed=0):
    """A wide-shot track of team 1 at random spots and a close-up that sees it through H_true."""
    import cv2

    rng = np.random.default_rng(seed)
    Hi = np.linalg.inv(np.asarray(H_true, float))
    rows, boxes = [], []
    for i in range(n):
        t = i * 1.0
        p = rng.uniform([2, 2], [6, 6])
        rows.append([t, float(p[0]), float(p[1]), True, [0, 0, 1, 1]])
        px = cv2.perspectiveTransform(np.array([[p]], float), Hi)[0, 0]
        boxes.append([t, "blue_reef", px[0] - 30, px[1] - 50, px[0] + 30, px[1], "blue", 1, 0.9])
    return {"raw_tracks": {"blue0": rows}, "identity": {"blue0": 1}, "identity_timeline": {}, "aux_boxes": boxes}


def test_closeup_camera_calibrates_from_robots_seen_in_both_views():
    from autoscout.vision.fusion import calibrate_views, to_field

    H = [[0.01, 0.0, 1.0], [0.0, 0.012, 0.5], [0.0, 0.0001, 1.0]]
    r = _fake_match(H)
    r["aux_boxes"][3][2:6] = [900, 900, 960, 950]  # a misread: far from where the track is
    v = calibrate_views([r])["blue_reef"]
    assert v["inliers"] >= 55 and v["err_m"] < 0.05
    b = r["aux_boxes"][10]
    x, y = to_field(v["H"], (b[2] + b[4]) / 2, b[5])
    assert abs(x - r["raw_tracks"]["blue0"][10][1]) < 0.05


def test_closeup_sighting_fills_a_gap_in_the_wide_shot_track():
    from autoscout import games
    from autoscout.games.base import MatchContext
    from autoscout.vision.fusion import fuse_tracks

    # Put this sighting on carpet, outside the solid REEF exclusion zone.
    H = [[0.01, 0.0, -0.3], [0.0, 0.012, 0.5], [0.0, 0.0001, 1.0]]
    tracks = {"blue0": [(-1.0, 3.0, 3.0, True, [0, 0, 1, 1]), (0.1, 3.0, 3.0, False, None),
                        (0.2, 3.0, 3.0, False, None), (5.0, 3.0, 3.0, True, [0, 0, 1, 1])]}
    ctx = MatchContext(match=None, field=games.get(2025).field, cal=None, clock=None, timeline=None,
                       tracks=tracks, identity={"blue0": 1}, identity_conf={}, launches={})
    # the close-up reads team 1 at pixel (100, 300) at t=0.15, while the wide shot only coasts
    ctx.aux_boxes = [[0.15, "blue_reef", 70, 250, 130, 300, "blue", 1, 0.9],
                     [2.5, "blue_reef", 70, 250, 130, 300, "blue", 1, 0.9]]
    n = fuse_tracks(ctx, {"blue_reef": {"H": H}})
    assert n == 2
    filled = [r for r in ctx.tracks["blue0"] if r[3] and r[4] is None]
    assert len(filled) == 3  # two coasting rows took the position, and one row was added in the gap
    assert all(abs(r[1] - 3.0) > 0.1 for r in filled)
    # a sighting right next to a wide-shot observation leaves the wide shot's position alone
    ctx.aux_boxes = [[4.9, "blue_reef", 70, 250, 130, 300, "blue", 1, 0.9]]
    assert fuse_tracks(ctx, {"blue_reef": {"H": H}}) == 0


def test_fusion_leaves_the_wide_shot_tracks_untouched():
    from autoscout import games
    from autoscout.games.base import MatchContext
    from autoscout.vision.fusion import fuse_tracks

    H = [[0.01, 0.0, -0.3], [0.0, 0.012, 0.5], [0.0, 0.0001, 1.0]]
    wide = {"blue0": [(-1.0, 3.0, 3.0, True, [0, 0, 1, 1]), (0.1, 3.0, 3.0, False, None)]}
    before = [list(r) for r in wide["blue0"]]
    ctx = MatchContext(match=None, field=games.get(2025).field, cal=None, clock=None, timeline=None,
                       tracks=wide, identity={"blue0": 1}, identity_conf={}, launches={})
    ctx.aux_boxes = [[0.15, "blue_reef", 70, 250, 130, 300, "blue", 1, 0.9]]
    assert fuse_tracks(ctx, {"blue_reef": {"H": H}}) == 1
    assert [list(r) for r in wide["blue0"]] == before  # the caller's tracks (saved as raw_tracks) unchanged
    assert ctx.tracks["blue0"][1][3] is True and ctx.fused_rows


def test_tracks_are_remapped_when_the_event_is_recalibrated():
    from autoscout.field import Calibration
    from autoscout.pipeline import remap_tracks

    cal = Calibration.load("2025casj")
    box = [500, 400, 560, 460]
    p = cal.to_field([(530, 460)])[0]
    tracks = {"blue0": [(0.0, 0.0, 0.0, True, box), (0.1, 0.5, 0.5, False, None)]}
    out = remap_tracks(tracks, cal)["blue0"]
    assert abs(out[0][1] - p[0]) < 1e-6 and abs(out[0][2] - p[1]) < 1e-6
    assert abs(out[1][1] - (0.5 + p[0])) < 1e-6  # a coasting row moves with the sighting before it


def test_an_unseen_stretch_is_remapped_through_both_maps():
    """Two maps that agree at one end of a gap and differ by metres at the other: a robot out of sight goes
    where its own pixel says, not where the last sighting's shift would throw it."""
    from types import SimpleNamespace

    from autoscout.pipeline import remap_tracks

    bend = lambda p, k: np.asarray(p, float) / 100 + k * (np.asarray(p, float)[:, :1] / 1000) ** 2
    cal = SimpleNamespace(view=(0, 0, 1280, 720), to_field=lambda p: bend(p, 0.0), px_per_meter_at=lambda p: [100.0] * len(p))
    old = SimpleNamespace(to_field=lambda p: bend(p, 3.0))
    px_of = {}
    old.to_image = lambda pts: np.array([px_of[round(float(p[0]), 6)] for p in pts], float)
    px = [(500 + 25 * i, 440) for i in range(11)]  # drives across the picture, hidden on the way
    box = lambda p: [p[0] - 30, p[1] - 60, p[0] + 30, p[1]]
    px_of.update({round(float(old.to_field([p])[0][0]), 6): p for p in px})
    tr = [(i * .1, *map(float, old.to_field([p])[0]), i in (0, 10), box(p) if i in (0, 10) else None)
          for i, p in enumerate(px)]
    out = remap_tracks({"blue0": tr}, cal, old)["blue0"]
    want = cal.to_field(px)
    assert max(np.hypot(r[1] - w[0], r[2] - w[1]) for r, w in zip(out, want)) < 0.05
    held = remap_tracks({"blue0": tr}, cal)["blue0"]  # without the old map: moved as the sighting before it was
    assert max(np.hypot(r[1] - w[0], r[2] - w[1]) for r, w in zip(held, want)) > 1.0


def test_closeup_reads_fill_missing_reef_dwell_without_extrapolating():
    from types import SimpleNamespace
    from autoscout.games.base import MatchContext
    from autoscout import games

    ctx = MatchContext(match=None, field=games.get(2025).field, cal=None, clock=None,
                       timeline=None, tracks={}, identity={}, identity_conf={}, launches={})
    ctx.aux_boxes = [[t, 'blue_reef', 0, 0, 50, 50, 'blue', tm, conf]
                     for t, tm, conf in [(8, 1, 1), (8.5, 1, 1), (10, 1, 1),
                                         (9, 2, 1), (9.5, 2, .1)]]
    ctx.cal = SimpleNamespace(aux_watch={'blue_reef': [0, 0, 50, 50]})
    ctx.aux_boxes += [[t, 'blue_reef', 100, 0, 150, 50, 'blue', 3, 1.] for t in (8, 8.5)]
    _, dwell = games.get(2025)._evidence(ctx, 'blue', [1, 2, 3], 10, pre=3, post=0)
    assert dwell[1]['reef'] == .5
    assert dwell[2]['reef'] == 0
    assert dwell[3]['reef'] == 0


def test_missing_reach_does_not_disadvantage_an_unseen_scorer(monkeypatch):
    from autoscout.games.base import MatchContext
    from autoscout import games

    plugin = games.get(2025)
    ctx = MatchContext(match=None, field=plugin.field, cal=None, clock=None, timeline=None,
                       tracks={}, identity={}, identity_conf={}, launches={}, lift_obs={'blue0': []})
    monkeypatch.setattr(plugin, '_evidence', lambda *args: (
        {1: {'reef': .3}, 2: {'reef': .3}}, {1: {'reef': 1.}, 2: {'reef': 1.}}))
    monkeypatch.setattr(plugin, '_reach', lambda ctx, tm, *args: 1. if tm == 1 else None)
    shares, _ = plugin._credit(ctx, 'blue', [1, 2], 10, 'L4')
    assert shares == {1: .5, 2: .5}


def test_l1_credit_does_not_reward_a_raised_elevator(monkeypatch):
    from autoscout.games.base import MatchContext
    from autoscout import games

    plugin = games.get(2025)
    ctx = MatchContext(match=None, field=plugin.field, cal=None, clock=None, timeline=None,
                       tracks={}, identity={}, identity_conf={}, launches={}, lift_obs={'blue0': []})
    monkeypatch.setattr(plugin, '_evidence', lambda *args: (
        {1: {'reef': .3}, 2: {'reef': .3}}, {1: {'reef': 1.}, 2: {'reef': 1.}}))
    def no_reach(*args):
        raise AssertionError('L1 does not require lifting')
    monkeypatch.setattr(plugin, '_reach', no_reach)
    assert plugin._credit(ctx, 'blue', [1, 2], 10, 'L1')[0] == {1: .5, 2: .5}


def test_fused_sightings_do_not_refresh_the_wide_shot_join_anchor():
    from autoscout.vision.fusion import _last_seen

    box = [0, 0, 10, 10]
    rows = [(0, 2, 2, True, box), (4, 2, 2, True, None), (5, 2, 2, False, None)]
    assert _last_seen(rows, 5) == rows[0]


def test_closeup_fit_uses_the_corrected_wide_calibration(tmp_path, monkeypatch):
    import json
    from autoscout import pipeline
    from autoscout.field import Calibration
    from autoscout.vision import fusion

    cal = Calibration.load('2025casj')
    saved = {'calibration': {'view': list(cal.view), 'points': {}},
             'raw_tracks': {'blue0': [[0, 0, 0, True, [500, 400, 560, 460]]]}}
    path = tmp_path / '2025casj_qm1.json'
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(pipeline, 'RESULTS_DIR', tmp_path)
    monkeypatch.setattr(pipeline, 'CAMS_DIR', tmp_path)
    monkeypatch.setattr(Calibration, 'load', lambda event: cal)
    seen = []
    def fit(results):
        seen.extend(results)
        return {}
    monkeypatch.setattr(fusion, 'calibrate_views', fit)
    pipeline.calibrate_closeups('2025casj')
    from autoscout.vision.tracker import at_event_depth

    spot = cal.to_field([(530, 460)])[0]  # and at the depth the tracker places robots at this event
    want = at_event_depth({'blue0': [(0, *spot, True, None)]}, '2025casj', 0.0)['blue0'][0][1:3]
    assert np.allclose(seen[0]['raw_tracks']['blue0'][0][1:3], want)
    assert json.loads(path.read_text()) == saved


def test_event_prior_favours_the_teams_that_score_and_skips_this_match(monkeypatch):
    from types import SimpleNamespace
    from autoscout import games

    plugin = games.get(2025)
    from autoscout.games import reefscape2025

    monkeypatch.setattr(reefscape2025, 'PRIOR_ALPHA', 1.0)  # off by default; the mechanism itself is tested
    monkeypatch.setattr(plugin, 'official_counts', lambda bd: {
        'auto': dict.fromkeys(('L1', 'L2', 'L3', 'L4'), 0), 'teleop': {'L1': 0, 'L2': 0, 'L3': 0, 'L4': bd}})
    teams = [1, 2, 3, 4, 5, 6]
    rates = {1: 20, 2: 2, 3: 2, 4: 8, 5: 8, 6: 8}
    rows = []
    for i in range(16):
        red = [teams[i % 6], teams[(i + 1) % 6], teams[(i + 3) % 6]]
        blue = [t for t in teams if t not in red]
        rows.append(SimpleNamespace(key=f"qm{i}", red=red, blue=blue,
                                    breakdown={a: sum(rates[t] for t in tm) for a, tm in (("red", red), ("blue", blue))},
                                    teams=lambda a, red=red, blue=blue: red if a == "red" else blue))
    # this match's own result says team 2 is the star; the prior must not see it
    rows[0].breakdown = {"red": 99, "blue": 99}
    prior = plugin.event_prior("qm0", rows)
    w = {t: v["L4"] for a in prior for t, v in prior[a].items()}
    assert w[1] > 2 * w[rows[0].red[1]] and w[2] < 1
    assert plugin.event_prior("qm0", rows[:5]) is None  # too few other matches


def _cam_ctx(boxes, reach=None):
    from autoscout import games
    from autoscout.games.base import MatchContext

    ctx = MatchContext(match=None, field=games.get(2025).field, cal=None, clock=None, timeline=None,
                       tracks={}, identity={}, identity_conf={}, launches={})
    ctx.aux_boxes = boxes
    ctx.aux_reach = reach or [None] * len(boxes)
    return ctx


def test_closeup_placement_favours_the_robot_with_its_elevator_up():
    from autoscout import games

    plugin = games.get(2025)
    pl = {"elem": "blue_reef@cam", "t": 10.0, "x": 300.0, "y": 800.0}
    # two robots both under the new coral; only one has its mechanism raised
    boxes = [[10.0, "blue_reef", 250, 850, 350, 950, "blue", 1, 1.0],
             [10.0, "blue_reef", 260, 850, 360, 950, "blue", 2, 1.0]]
    shares = plugin._cam_placement_credit(_cam_ctx(boxes, [0.9, 0.0]), "blue", [1, 2, 3], pl)
    assert shares[1] > 2 * shares[2]
    # unmeasured reach is neutral
    shares = plugin._cam_placement_credit(_cam_ctx(boxes), "blue", [1, 2, 3], pl)
    assert abs(shares[1] - shares[2]) < 0.05


def test_closeup_robot_shown_elsewhere_did_not_place_the_coral():
    from autoscout import games

    plugin = games.get(2025)
    # coral appears at the left of the close-up; the only robot boxed there is far right (2025casj qm1,
    # where the real placer was cut off at the camera's edge)
    pl = {"elem": "blue_reef@cam", "t": 12.2, "x": 409.0, "y": 783.0}
    boxes = [[12.5, "blue_reef", 692, 865, 805, 932, "blue", 1351, 1.0]]
    shares, fit = plugin._cam_placement_credit(_cam_ctx(boxes), "blue", [649, 1351, 6418], pl, True)
    assert 1351 not in shares and shares == {649: .5, 6418: .5} and 0 < fit < 1
    # with nobody boxed at all the close-up says nothing
    assert plugin._cam_placement_credit(_cam_ctx([]), "blue", [649, 1351, 6418], pl) == {}


def test_weak_placement_geometry_does_not_override_other_evidence(monkeypatch):
    from autoscout import games
    from autoscout.games.base import MatchContext

    plugin = games.get(2025)
    ctx = MatchContext(match=None, field=plugin.field, cal=None, clock=None, timeline=None,
                       tracks={}, identity={}, identity_conf={}, launches={})
    ctx.element_changes = [{"elem": "blue_reef", "t": 9.0, "x": 0, "y": 0}]
    ctx.match = type("M", (), {"teams": staticmethod(lambda a: [1, 2, 3])})()
    monkeypatch.setattr(plugin, "_reef_model", lambda ctx: {})
    # only robot 1 is visible near the reef, and even it fits the spot poorly
    monkeypatch.setattr(plugin, "_placement_credit", lambda *a, **k: ({1: 1.0}, 0.35))
    actions = [{"t": 10.0, "cat": "L4", "piece": "coral", "p": {1: 0.1, 2: 0.8, 3: 0.1}, "conf": 1.0}]
    plugin._match_placements(ctx, "blue", actions)
    assert max(actions[0]["p"], key=actions[0]["p"].get) == 2


def test_closeup_trough_change_cannot_consume_a_high_coral_post():
    from types import SimpleNamespace
    plugin = Reefscape2025()
    ctx = SimpleNamespace(cal=SimpleNamespace(aux_watch={"blue_reef": [0, 0, 320, 320]}))
    actions = [{"t": 20., "cat": "L4"}, {"t": 21., "cat": "L4"}]
    placements = [{"elem": "blue_reef@cam", "t": t, "h": h}
                  for t, h in [(17.2, .7), (19.1, .71), (19.1, .2)]]
    paired = plugin._pair(actions, [0, 1], placements, lambda p, level: plugin._cam_level_px(ctx, p, level))
    assert len(paired) == 2
    assert all(p["h"] > .6 for _, p in paired)


def test_joint_credit_compares_placement_times_with_estimated_placement_times(monkeypatch):
    from autoscout.games import reefscape2025

    monkeypatch.setattr(reefscape2025, "REFRACTORY_COST", 1.0)  # the spacing rule, when switched on
    actions = [{"t": 20., "t_place": 17.5, "piece": "coral", "cat": "L3", "p": {1: .95, 2: .05}},
               {"t": 20.2, "piece": "coral", "cat": "L4", "p": {1: .6, 2: .4}}]
    credit = Reefscape2025.assign_actions(actions, [1, 2])
    assert credit[0][1] > credit[0][2]
    assert credit[1][2] > credit[1][1]


def test_a_robot_across_the_barge_is_not_at_its_own_net():
    from types import SimpleNamespace
    from autoscout.games.reefscape2025 import Reefscape2025

    plugin = Reefscape2025()
    track = [(i / 10, 9.5, 5.0, True, None) for i in range(20)]  # blue, just past midfield
    plugin._fresh = lambda ctx, slot: track
    assert plugin._dwell(SimpleNamespace(), "blue0", 0, 2, "blue")["net"] == 0
    track[:] = [(i / 10, 8.0, 5.0, True, None) for i in range(20)]
    assert plugin._dwell(SimpleNamespace(), "blue0", 0, 2, "blue")["net"] > 1.5


def test_coral_credit_is_sharpened_and_algae_credit_is_not(monkeypatch):
    from collections import defaultdict
    from types import SimpleNamespace

    from autoscout.games import reefscape2025 as r

    plugin = Reefscape2025()
    acts = {"L4": {"t": 50.0, "cat": "L4", "phase": "teleop", "piece": "coral", "p": {1: 0.6, 2: 0.4}, "conf": 1.0, "jump": 5},
            "net": {"t": 90.0, "cat": "net", "phase": "teleop", "piece": "algae", "p": {1: 0.6, 2: 0.4}, "conf": 1.0, "jump": 4}}
    monkeypatch.setattr(plugin, "_credit", lambda ctx, a, teams, t, cat: (dict(acts[cat]["p"]), 1.0))
    for name in ("_match_placements", "_match_nodes", "_match_algae"):
        monkeypatch.setattr(plugin, name, lambda *a, **k: None)
    monkeypatch.setattr(plugin, "_evidence", lambda *a, **k: ({1: {"reef": 0.1, "net": 0.1, "processor": 9.0},
                                                               2: {"reef": 0.1, "net": 0.1, "processor": 9.0}}, {}))
    monkeypatch.setattr(r.Reefscape2025, "decode_jumps", staticmethod(lambda jumps, need, foul: [["teleop_L4"], ["net"]]))
    tl = SimpleNamespace(deltas=lambda a: [(50.0, 5), (90.0, 4)], counters={}, counter_deltas=lambda k: [])
    ctx = SimpleNamespace(timeline=tl, clock=SimpleNamespace(start_vt=0.0, auto_end_vt=15.0, teleop_end_vt=150.0),
                          match=SimpleNamespace(breakdown=None, key="m"), element_changes=[], event_matches=[])
    weights = {ph: defaultdict(lambda: defaultdict(float)) for ph in ("auto", "teleop")}
    events = []
    plugin._decode_alliance(ctx, "red", [1, 2], weights, events)
    by = {e["kind"]: e["shares"] for e in events}
    assert by["L4"]["1"] > 0.75  # 0.6 against 0.4, cubed
    assert abs(by["net"]["1"] - 0.6) < 0.03  # algae left as computed


def _spot_action(p=None):
    return {"t": 60.0, "cat": "L4", "phase": "teleop", "piece": "coral", "p": p or {1: 0.2, 2: 0.6, 3: 0.2},
            "conf": 0.3, "jump": 5, "node": {}}


def test_a_robot_seen_elsewhere_did_not_place_a_coral_nobody_was_seen_placing():
    plugin = Reefscape2025()
    A = _spot_action()
    # nobody at the branch; team 2 was seen across the field, team 1 was not seen at all (behind the REEF)
    plugin._credit_spot(None, "red", [1, 2, 3], A, 59.0, {1: 0.0, 2: 0.0, 3: 0.0}, {1: None, 2: "away", 3: "away"}, True, 1.0)
    assert max(A["p"], key=A["p"].get) == 1 and A["node"]["hidden"] == [1]
    # with nobody seen elsewhere there is nothing to rule out: the other evidence stands
    B = _spot_action()
    plugin._credit_spot(None, "red", [1, 2, 3], B, 59.0, {1: 0.0, 2: 0.0, 3: 0.0}, {1: None, 2: None, 3: None}, True, 1.0)
    assert B["p"] == {1: 0.2, 2: 0.6, 3: 0.2}


def test_a_late_score_post_is_credited_from_when_its_coral_landed(monkeypatch):
    plugin = Reefscape2025()
    asked = []

    def credit(ctx, a, teams, t, cat):
        asked.append(t)
        return {1: 0.1, 2: 0.1, 3: 0.8}, 0.5

    monkeypatch.setattr(plugin, "_credit", credit)
    A = _spot_action()
    A["t"] = 80.0  # the scorer tapped it in 21 s after the coral came to rest at 59 s
    plugin._credit_spot(None, "red", [1, 2, 3], A, 59.0, {1: 0.9, 2: 0.0, 3: 0.0}, {1: "at", 2: "away", 3: None}, True, 1.0)
    assert asked == [60.0]  # who stood at the REEF around the post says nothing
    assert max(A["p"], key=A["p"].get) == 1 and A["t_place"] == 59.0


def _trough(monkeypatch, actions, landings, stands):
    """_match_trough on given trough landings [(t, face)], with stands = [(team, face, from, to)]."""
    from types import SimpleNamespace

    from autoscout.vision import reef3d

    monkeypatch.setattr(reef3d, "views", lambda event, a: {})
    monkeypatch.setattr(reef3d, "trough_fills", lambda *_: [
        {"t": t, "face": f, "branch": reef3d.LETTERS[2 * f], "views": ["cam"], "fit": 1.0} for t, f in landings])
    plugin = Reefscape2025()

    def at(poses, t0, t1):
        w = {tm: 0.0 for tm in (1, 2, 3)}
        for tm, face, s0, s1 in stands:
            if s0 < t1 and s1 > t0 and any(np.allclose(reef3d.face_pose("blue", face), p) for p in poses):
                w[tm] = 1.0
        return w, {tm: "at" if v else "away" for tm, v in w.items()}

    monkeypatch.setattr(plugin, "_spot_evidence", lambda *_: at)
    monkeypatch.setattr(plugin, "_credit", lambda *_: ({1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 0.5))
    ctx = SimpleNamespace(coral_obs=[1], cam3d=object(), clock=SimpleNamespace(auto_end_vt=20.0),
                          match=SimpleNamespace(event_key="e", teams=lambda a: [1, 2, 3]))
    plugin._match_trough(ctx, "blue", actions)
    return [max(A["p"], key=A["p"].get) for A in actions]


def test_an_auto_l1_read_when_robots_left_the_line_goes_to_the_coral_that_landed_later(monkeypatch):
    l1 = lambda t, phase: {"cat": "L1", "phase": phase, "t": t, "p": {1: 0.98, 2: 0.01, 3: 0.01}, "conf": 0.5}  # noqa: E731
    assert _trough(monkeypatch, [l1(8.0, "auto")], [(14.0, 2)], [(2, 2, 12.0, 14.5)]) == [2]
    # in TELEOP no L1 is entered before its coral lands
    assert _trough(monkeypatch, [l1(58.0, "teleop")], [(64.0, 2)], [(2, 2, 62.0, 64.5)]) == [1]


def test_a_coral_that_slid_round_a_corner_is_the_robots_beside_it_not_one_that_left(monkeypatch):
    A = {"cat": "L1", "phase": "teleop", "t": 65.0, "p": {1: 0.3, 2: 0.4, 3: 0.3}, "conf": 0.5}
    assert _trough(monkeypatch, [A], [(64.0, 2)], [(1, 2, 58.0, 61.0), (3, 1, 62.5, 64.0)]) == [3]


def test_a_recalibrated_event_is_remapped_as_this_video_is_framed():
    """2025casj qm1's picture sat 87 px left of the event's: re-mapped without that, its robots were 1.2 m off."""
    from autoscout.field import Calibration
    from autoscout.pipeline import _as_framed

    base = Calibration.load("2025casj")
    here = _as_framed(base, "2025casj_none", {"cam3d_shift": [-87.0, -3.0, 2]})
    spot = [(6.8, 4.8)]
    assert np.allclose(here.to_image(spot) - base.to_image(spot), [-87.0, -3.0], atol=0.01)
    assert _as_framed(base, "2025casj_none", {"cam3d_shift": [0.0, 0.0, 0]}) is base  # not measured
