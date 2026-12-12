import pytest

from autoscout.vision import tracker
from autoscout.vision.anchor_bridge import bridge_votes
from autoscout.vision.tracker import RobotTracker, Tracklet


def segment(number, start, position, team=None):
    observations = [(start + offset, position, 2, (0, 0, 20, 20), 'red') for offset in (0, 0.5, 1)]
    return Tracklet(number, obs=observations, reads={team: 2.0} if team else {})


@pytest.fixture
def crossing(monkeypatch):
    monkeypatch.setattr(tracker, 'NEAREST_GALLERY', False)
    monkeypatch.setattr(tracker, 'ANCHOR_BRIDGE', True)
    match = RobotTracker(None, None, {'red': [1, 2, 3], 'blue': [4, 5, 6]})
    match.done = [segment(1, 0, 1, 1), segment(2, 0, 7, 2), segment(3, 2, 1),
                  segment(4, 4, 1, 1), segment(5, 4, 7, 2)]
    return match


def votes(match):
    return bridge_votes(match.done, match.teams, match._anchor_team, match._link_raw, tracker.MAX_SPEED)


def test_both_directions_support_same_team(crossing, monkeypatch):
    assert votes(crossing) == {3: 1}
    crossing.done.reverse()
    crossing.label()
    query = crossing.done[2]
    assert query.team == 1
    assert crossing.stats['anchor_bridge_votes'] == 1
    assert crossing._unary_raw(query, 1) == -6
    monkeypatch.setattr(tracker, 'ANCHOR_BRIDGE', False)
    assert crossing._unary_raw(query, 1) == 0


@pytest.mark.parametrize('case', ['manual', 'read', 'recovered', 'dissent', 'overlap', 'late', 'tie', 'reverse', 'unknown'])
def test_ambiguous_or_untrusted_bridge_abstains(crossing, case):
    first, rival, query, after, other = crossing.done
    if case == 'manual':
        query.manual = tracker.NOT_ROBOT
    elif case == 'read':
        query.reads = {2: 0.2}
    elif case == 'recovered':
        first.recovered = True
    elif case == 'dissent':
        rival.reads[1] = 0.1
    elif case == 'overlap':
        crossing.done.append(segment(6, 1.5, 1, 1))
    elif case == 'late':
        after.obs = segment(4, 10, 1).obs
    elif case == 'tie':
        other.obs = after.obs
    elif case == 'reverse':
        other.obs, after.obs = after.obs, other.obs
    elif case == 'unknown':
        query.obs = [(*obs[:4], None) for obs in query.obs]
    assert votes(crossing) == {}
