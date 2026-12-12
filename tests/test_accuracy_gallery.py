import json

import numpy as np
import pytest

from autoscout.vision import tracker
from autoscout.vision.tracker import RobotTracker, Tracklet
from scripts.identity_holdout import gallery_summary, score


def fragment(number, vector, team=None):
    return Tracklet(number, emb=np.asarray(vector), reads={} if team is None else {team: 2.0},
                    obs=[(number * 4 + index / 10, 2, 3, (0, 0, 50, 50), 'red') for index in range(30)])


@pytest.fixture
def match(monkeypatch):
    monkeypatch.setattr(tracker, 'NEAREST_GALLERY', True)
    monkeypatch.setattr(tracker, 'READ_PRIORITY', False)
    return RobotTracker(None, None, {'red': [1, 2, 3], 'blue': [4, 5, 6]})


def test_nearest_angle_changes_only_unread_weight(match, monkeypatch):
    query = fragment(4, [1, 0])
    match.done = [fragment(0, [1, 0], 1), fragment(1, [0, 1], 1), fragment(2, [0, 1], 1),
                  fragment(3, [0.8, 0.6], 2), query]
    match.add_match_appearance()
    assert query.mapp == {1: 1, 2: -1}
    assert match._unary_raw(query, 1) == -16
    query.reads = {2: 2.0}
    match.add_match_appearance()
    assert query.mapp[2] == 1
    assert match._unary_raw(query, 2) == -14
    query.reads = {}
    monkeypatch.setattr(tracker, 'NEAREST_GALLERY', False)
    match.add_match_appearance()
    assert query.mapp == {1: -1, 2: 1}


def test_read_priority_only_suppresses_match_evidence_for_clear_reads(match, monkeypatch):
    monkeypatch.setattr(tracker, 'READ_PRIORITY', True)
    query = fragment(2, [1, 0], 1)
    query.mapp = {1: -1, 2: 1}
    assert match._unary_raw(query, 1) == -6
    assert match._unary_raw(query, 2) == 3
    for reads in ({1: 0.5}, {1: 2.0, 2: 0.1}, {}):
        query.reads = reads
        enabled = match._unary_raw(query, 1)
        monkeypatch.setattr(tracker, 'READ_PRIORITY', False)
        assert enabled == match._unary_raw(query, 1)
        monkeypatch.setattr(tracker, 'READ_PRIORITY', True)


def test_self_inferred_and_recovered_are_not_references(match):
    first = fragment(0, [1, 0], 1)
    inferred = fragment(1, [0, 1])
    inferred.team = 2
    recovered = fragment(2, [1, 0], 3)
    recovered.recovered = True
    match.done = [first, inferred, recovered, fragment(3, [0, 1], 2)]
    match.add_match_appearance()
    assert not first.mapp and not recovered.mapp
    assert inferred.mapp == {1: -1, 2: 1}
    match.done[-1].manual = tracker.NOT_ROBOT
    match.add_match_appearance()
    assert not inferred.mapp


def test_ties_manual_and_incompatible_vectors(match):
    query = fragment(2, [1, 0])
    match.done = [fragment(0, [2, 0], 1), fragment(1, [1, 0], 1), query,
                  fragment(3, [0, 0], 3), fragment(4, [np.nan, 1], 3), fragment(5, [1, 0, 0], 3)]
    match.done[1].manual = 2
    for _ in range(2):
        match.add_match_appearance()
        assert query.mapp == {1: 0, 2: 0}
        assert match.stats['match_appearance_scored'] == 1
        match.done.reverse()


def test_holdout_ignores_reused_recovery_ids(match, tmp_path, monkeypatch):
    match.done = [fragment(1, [1, 0], 1), fragment(2, [0, 1], 2), fragment(3, [1, 1], 3)]
    match.done[-1].recovered = True
    path = tmp_path / 'tracklets.json'
    path.write_text(json.dumps(match.to_dict()))

    def relabel(instance):
        instance._drop_recovered()
        hidden, = [item for item in instance.done if not item.reads]
        hidden.team = hidden.id
        replacement = fragment(hidden.id, [1, 1])
        replacement.recovered = True
        instance.done.append(replacement)

    monkeypatch.setattr(RobotTracker, 'relabel', relabel)
    assert score((path, 2, {}))[1] == {'ok': 60, 'none': 0, 'teammate': 0, 'opponent': 0}


def test_gallery_summary_resamples_matches():
    pair = ({'ok': 8, 'none': 2}, {'ok': 9, 'none': 1})
    assert '95% CI' not in gallery_summary([pair])
    assert 'delta +10.000 pp (paired 95% CI +10.000, +10.000)' in gallery_summary([pair, pair])
    with pytest.raises(ValueError):
        gallery_summary([])
