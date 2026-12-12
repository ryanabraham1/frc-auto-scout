"""Held-out robot identity accuracy of the tracker's offline labelling, from saved tracklets (no video).

Tracklets with a clear bumper read provide proxy labels. In each of K folds the reads of 1/K of them are
hidden, the match is relabelled, and we score the share of hidden observations given the team read.
This does not measure truly unreadable robots or independent scouting accuracy.

usage: python scripts/identity_holdout.py [GLOB] [--k 4] [--set NAME=VALUE ...]
  GLOB: match keys to score, e.g. "2025casj_*" (default: all)
  --set: override a tracker constant for an A/B, e.g. --set MATCH_APP_WEIGHT=0
  --dir: read the tracklets from another folder (e.g. data/reembed/dinov2, scripts/reembed_appearance.py)
  --compare-gallery: paired baseline vs nearest gallery, resampling whole matches
  --compare-bridge: paired baseline vs bidirectional motion votes
  --compare-read-priority: remove same-match appearance pressure on unanimous reads
"""
import argparse
import glob
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout.pipeline import RESULTS_DIR  # noqa: E402
from autoscout.vision import tracker as T  # noqa: E402


def _anchor(t):
    if len(t.obs) < 2 or not t.reads:
        return None
    top = max(t.reads, key=t.reads.get)
    rest = sum(v for k, v in t.reads.items() if k != top)
    return top if t.reads[top] >= 1.5 and rest <= 0.3 * t.reads[top] else None


def score(args):
    path, k, sets = args
    if k < 2:
        raise ValueError('Holdout needs at least two folds')
    for name, v in sets.items():
        setattr(T, name, v)
    d = json.loads(Path(path).read_text())
    base = T.RobotTracker.from_dict(d)
    base._drop_recovered()
    anchors = [(t.id, g) for t in base.done if (g := _anchor(t)) in base.alliance_of]
    if len(anchors) < k:
        return path, {}
    random.Random(0).shuffle(anchors)
    out = {"ok": 0, "none": 0, "teammate": 0, "opponent": 0}
    for f in range(k):
        held = dict(anchors[f::k])
        tr = T.RobotTracker.from_dict(d)
        originals = [fragment for fragment in tr.done if not fragment.recovered and fragment.id in held]
        for fragment in originals:
            fragment.reads = {}
        tr.relabel()
        for fragment in originals:
            expected = held[fragment.id]
            kind = ("ok" if fragment.team == expected else "none" if fragment.team is None
                    else "teammate" if tr.alliance_of[fragment.team] == tr.alliance_of[expected] else "opponent")
            out[kind] += len(fragment.obs)
    return path, out


def gallery_summary(pairs):
    import numpy as np

    counts = np.array([[before['ok'], after['ok'], sum(before.values())] for before, after in pairs])
    if not len(counts) or not counts[:, 2].sum():
        raise ValueError('No eligible held-out observations')
    baseline, candidate, total = counts.sum(axis=0)
    result = (f'{len(counts)} matches, {total} obs: {baseline / total:.3%} -> {candidate / total:.3%}; '
              f'delta {100 * (candidate - baseline) / total:+.3f} pp')
    if len(counts) == 1:
        return result
    samples = np.random.default_rng(0).integers(len(counts), size=(4000, len(counts)))
    old, new, size = counts[samples].sum(axis=1).T
    low, high = np.percentile(100 * (new - old) / size, [2.5, 97.5])
    return result + f' (paired 95% CI {low:+.3f}, {high:+.3f})'


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("glob", nargs="?", default="*")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--dir", type=Path, default=RESULTS_DIR)
    comparisons = ap.add_mutually_exclusive_group()
    comparisons.add_argument('--compare-gallery', dest='feature', action='store_const', const='NEAREST_GALLERY')
    comparisons.add_argument('--compare-bridge', dest='feature', action='store_const', const='ANCHOR_BRIDGE')
    comparisons.add_argument('--compare-read-priority', dest='feature', action='store_const', const='READ_PRIORITY')
    ap.add_argument('--workers', type=int)
    ap.add_argument('--dev-count', type=int, default=0, help='Separate first N qualification matches by number')
    a = ap.parse_args()
    if a.k < 2:
        ap.error('--k must be at least two')
    sets = {k: (float(v) if "." in v else int(v)) for k, v in (s.split("=") for s in a.set)}
    files = sorted(glob.glob(str(a.dir / f"{a.glob}_tracklets.json")))
    if a.dev_count:
        keys = [re.fullmatch(r'(.+)_qm(\d+)_tracklets.json', Path(path).name) for path in files]
        if (not a.feature or not 0 < a.dev_count < len(files) or not all(keys)
                or len({key[1] for key in keys}) != 1):
            ap.error('--dev-count requires a comparison and qualification matches from one event')
        files = [path for _, path in sorted((int(key[2]), path) for key, path in zip(keys, files))]
    events: dict = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        if a.feature:
            jobs = [(path, a.k, {**sets, a.feature: enabled}) for path in files for enabled in (False, True)]
            results = iter(ex.map(score, jobs))
            pairs = []
            development = []
            for index, (path, before) in enumerate(results):
                other_path, after = next(results)
                if path != other_path or sum(before.values()) != sum(after.values()):
                    raise ValueError(f'Mismatched paired evaluation: {path}')
                if before:
                    group = development if index < a.dev_count else pairs
                    group.append((before, after))
            if a.dev_count:
                print('Development:', gallery_summary(development))
                print('Evaluation:', gallery_summary(pairs))
            print('All:', gallery_summary(development + pairs))
            raise SystemExit(0)
        for path, out in ex.map(score, [(f, a.k, sets) for f in files]):
            if out:
                e = events.setdefault(Path(path).name.split("_")[0], dict.fromkeys(out, 0))
                for kk, v in out.items():
                    e[kk] += v
    tot = dict.fromkeys(["ok", "none", "teammate", "opponent"], 0)
    for ev, e in sorted(events.items()):
        n = sum(e.values())
        print(f"{ev:10s} acc {e['ok'] / n:.3f} | dropped {e['none'] / n:.3f} teammate {e['teammate'] / n:.3f} "
              f"opponent {e['opponent'] / n:.3f} | {n} obs")
        for kk in tot:
            tot[kk] += e[kk]
    n = max(sum(tot.values()), 1)
    print(f"{'ALL':10s} acc {tot['ok'] / n:.3f} | dropped {tot['none'] / n:.3f} teammate {tot['teammate'] / n:.3f} "
          f"opponent {tot['opponent'] / n:.3f} | {n} obs")
