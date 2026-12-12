import json
from types import SimpleNamespace

import numpy as np
import pytest

from autoscout.vision import appearance, ridge
from autoscout.vision.tracker import RobotTracker, Tracklet
from scripts.identity_fms import compare
from scripts.identity_holdout import score, with_features


def vector(index):
    result = np.zeros(ridge.DIMENSION, np.float32)
    result[index] = 1
    return result


def fragment(number, team=None, feature=0):
    return Tracklet(number, emb=vector(feature), reads={} if team is None else {team: 2.0},
                    obs=[(number + tick / 10, 1, 2, (0, 0, 50, 50), 'red') for tick in range(8)])


@pytest.fixture
def match():
    tracker = RobotTracker(None, None, {'red': [1, 2, 3], 'blue': [4, 5, 6]})
    tracker.done = [fragment(0, 1), fragment(1, 4, 1), fragment(2)]
    return tracker


def test_joint_scoring_never_reuses_an_inferred_team(match):
    first, second, query = match.done
    query.team = 4
    query.app = {4: 1}
    for iteration in range(2):
        assert ridge.score(match.done, match.all_teams, []) == 1
        assert query.mapp == {1: 1, 4: -0.35}
        assert not first.mapp and not second.mapp and not query.app
        match.done.reverse()
    second.manual = 0
    assert ridge.score(match.done, match.all_teams, []) == 0
    assert not query.mapp
    assert ridge.score(match.done, match.all_teams, [(4, vector(1))]) == 1
    query.manual = 4
    match.ridge_identity = True
    match.relabel([(4, vector(1))], {2: 4})
    assert not query.mapp and query.team == 4


def test_references_require_usable_direct_reads(match):
    invalid = [fragment(index + 3, 2) for index in range(9)]
    invalid[0].recovered = True
    invalid[1].reads = {2: 1.49}
    invalid[2].reads = {2: 2, 3: 0.61}
    invalid[3].manual = 2
    invalid[4].emb = None
    invalid[5].emb = vector(0)[:-1]
    invalid[6].emb[0] = np.nan
    invalid[7].emb *= 0
    invalid[8].obs = invalid[8].obs[:1]
    assert not ridge.references(invalid, match.all_teams)
    assert not ridge.references([fragment(33, 8)], match.all_teams)


def test_ties_and_large_gallery(match):
    match.done[1].emb = vector(0)
    ridge.score(match.done, match.all_teams, [])
    assert match.done[-1].mapp == {1: 0, 4: 0}
    match.done[1].emb = vector(1)
    ridge.score(match.done, match.all_teams, [(4, vector(1))] * ridge.DIMENSION)
    assert match.done[-1].mapp == {1: 1, 4: -0.35}


def test_only_earlier_same_event_roster_references(tmp_path):
    for key in ('2025abc_qm2', '2025abc_qm10', '2025abc_qm11', '2025other_qm1'):
        ridge.save(tmp_path, key, [(1, vector(0)), (8, vector(1))])
    earlier = ridge.load(tmp_path, '2025abc_qm10', [1])
    assert [team for team, feature in earlier] == [1]
    assert not ridge.load(tmp_path, '2025abc_sf1m1', [1])
    ridge.save(tmp_path, '2025abc_qm2', [])
    assert not ridge.load(tmp_path, '2025abc_qm10', [1])


def test_split_pools_only_its_own_crops(match, monkeypatch):
    def fake_features(crops, model, backbone):
        assert backbone == 'dinov2'
        return np.stack([vector(index) for index in crops])

    monkeypatch.setattr(appearance, 'features', fake_features)
    original = match.done[0]
    match.done = [original]
    match._next = 1
    match.ridge_identity = True
    original.crops = [(0, 0), (0.5, 1)]
    original.read_log = [(0, 1, 2.0), (0.6, 2, 2.0)]
    match.finalize()
    first, last = sorted(match.done, key=lambda item: item.t0)
    assert not first.crops and not last.crops
    assert np.array_equal(first.emb, vector(0)) and np.array_equal(last.emb, vector(1))
    assert RobotTracker.from_dict(match.to_dict()).ridge_identity
    match.ridge_identity = False
    assert 'ridge_identity' not in match.to_dict()


def test_replay_accepts_only_aligned_features(match, tmp_path, monkeypatch):
    path = tmp_path / '2025abc_qm10_tracklets.json'
    folder = tmp_path / 'recut'
    folder.mkdir()
    raw = match.to_dict()
    raw['tracklets'][0]['team'] = 1
    path.write_text(json.dumps(raw))
    recut = match.to_dict()
    recut['tracklets'][0].update(team=6, reads={'6': 99}, emb=vector(3).tolist())
    replay = folder / path.name
    replay.write_text(json.dumps(recut))
    row = with_features(path, folder)['tracklets'][0]
    assert row['reads'] == {'1': 2.0} and row['emb'][3] == 1

    def inspect_fold(instance):
        assert instance.ridge_identity
        assert all(item.team is None for item in instance.done)
        assert len(ridge.references(instance.done, instance.all_teams)) == 1

    monkeypatch.setattr(RobotTracker, 'relabel', inspect_fold)
    assert score((path, 2, {}, folder, tmp_path))[1]['none'] == 16
    recut['tracklets'][0]['obs'] = []
    replay.write_text(json.dumps(recut))
    with pytest.raises(ValueError, match='Misaligned'):
        with_features(path, folder)
    raw['ridge_identity'] = True
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='baseline'):
        with_features(path, folder)


def test_fms_checks_only_informative_alliances_and_counts_misses(match):
    facts = {team: {'cage': False, 'moved': None} for team in match.all_teams}
    outcome = {f'{name}{index}': 'No' for index in (1, 2, 3) for name in ('autoLineRobot', 'endGameRobot')}
    record = SimpleNamespace(teams=match.teams.get, breakdown={
        'blue': outcome, 'red': dict(outcome, autoLineRobot1='Yes', endGameRobot2='DeepCage')})
    assert compare(record, facts) == {('moved', 'unseen'): 3, ('cage', 'agree'): 2, ('cage', 'disagree'): 1}
