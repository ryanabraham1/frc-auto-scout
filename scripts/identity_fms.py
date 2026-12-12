"""Compare unmasked tracker paths against 2025 FMS facts, without using FMS to infer identities.

python -m scripts.identity_fms 2025casj --dev-count 20 --feature-dir data/replay_dino
Uses cached match breakdowns, clocks and saved fragments. As in bench2025, compare only
alliances with different official outcomes. Report unseen robots separately, not as agreement.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from autoscout import config, games
from autoscout.pipeline import RESULTS_DIR, _track_fields
from autoscout.tba import MatchInfo
from autoscout.vision import ridge
from autoscout.vision.tracker import RobotTracker
from scripts.bench2025 import track_facts
from scripts.identity_holdout import match_key, with_features


def facts(data, clock, earlier):
    tracker = RobotTracker.from_dict(data)
    for fragment in tracker.done:
        fragment.team = None
    tracker.relabel(earlier)
    slots = tracker.all_slots()
    result = {**tracker.teams, 'clock': clock,
              'identity': {slot.key: tracker.teams[slot.alliance][slot.index] for slot in slots},
              **_track_fields({slot.key: slot.track for slot in slots})}
    return track_facts(result, games.get(2025).field)


def compare(match, predicted):
    counts = Counter()
    for side in ('red', 'blue'):
        records = match.breakdown[side]
        for fact, field, positive in [('moved', 'autoLineRobot', {'Yes'}),
                                      ('cage', 'endGameRobot', {'DeepCage', 'ShallowCage'})]:
            truth = [records[f'{field}{index}'] in positive for index in (1, 2, 3)]
            if len(set(truth)) == 1:
                continue
            for team, expected in zip(match.teams(side), truth):
                observed = predicted[team][fact]
                outcome = 'unseen' if observed is None else 'agree' if observed == expected else 'disagree'
                counts[fact, outcome] += 1
    return counts


def match_clock(key, event, video_dir):
    result = RESULTS_DIR / f'{key}.json'
    if result.exists() or video_dir is None:
        return json.loads(result.read_text())['clock']
    from autoscout import overlay
    from autoscout.field import Calibration
    from autoscout.video import Video

    cached = config.DATA_DIR / 'tba_cache' / f'match__{key}.json'
    videos = MatchInfo.from_tba(json.loads(cached.read_text())).videos
    path = next(video_dir / f'{name}.mp4' for name in videos if (video_dir / f'{name}.mp4').exists())
    video = Video(str(path))
    saved = Calibration.load(event).overlay
    layout = (overlay.OverlayLayout.from_dict(saved)
              if saved and tuple(saved.get('frame_size', ())) == (video.width, video.height)
              else overlay.detect_layout(video))
    field = games.get(2025).field
    clock = overlay.read_timeline(video, layout, field.auto_len, field.teleop_len).clock
    if clock is None:
        raise ValueError(f'Could not recover clock for {key}')
    print(key, 'clock from video:', clock.to_dict())
    return clock.to_dict()


def evaluate(event, feature_dir, dev_count, bank_dir, video_dir):
    files = sorted(RESULTS_DIR.glob(f'{event}_qm*_tracklets.json'),
                   key=lambda path: int(match_key(path).split('_qm')[1]))
    if not event.startswith('2025') or not 0 < dev_count < len(files):
        raise ValueError('Expected one 2025 event with development and evaluation matches')
    baseline, candidate = Counter(), Counter()
    for index, path in enumerate(files):
        key = match_key(path)
        recut = with_features(path, feature_dir)
        if index < dev_count:
            donor = RobotTracker.from_dict(recut)
            ridge.save(bank_dir, key, ridge.references(donor.done, donor.all_teams))
            continue
        clock = match_clock(key, event, video_dir)
        earlier = ridge.load(bank_dir, key, recut['teams']['red'] + recut['teams']['blue'])
        before = facts(json.loads(path.read_text()), clock, None)
        after = facts(recut, clock, earlier)
        cached = config.DATA_DIR / 'tba_cache' / f'match__{key}.json'
        match = MatchInfo.from_tba(json.loads(cached.read_text()))
        baseline.update(compare(match, before))
        candidate.update(compare(match, after))
    print(len(files) - dev_count, 'evaluation matches')
    print('Baseline:', baseline)
    print('Ridge:', candidate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('event')
    parser.add_argument('--feature-dir', type=Path, required=True)
    parser.add_argument('--dev-count', type=int, required=True)
    parser.add_argument('--video-dir', type=Path, help='Read missing clocks from local videos')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        evaluate(args.event, args.feature_dir, args.dev_count, Path(directory), args.video_dir)
