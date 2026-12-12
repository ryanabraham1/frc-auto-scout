"""Held-out robot identity accuracy of the tracker's offline labelling, from saved tracklets (no video).

Tracklets with a clear bumper read are ground truth. In each of K folds the reads of 1/K of them are
hidden, the match is relabelled, and we score the share of hidden observations given the team read.
That is how well the tracker names a robot nobody could read: the stretches stats get smeared over.

usage: python scripts/identity_holdout.py [GLOB] [--k 4] [--set NAME=VALUE ...]
  GLOB: match keys to score, e.g. "2025casj_*" (default: all)
  --set: override a tracker constant for an A/B, e.g. --set MATCH_APP_WEIGHT=0
  --dir: read the tracklets from another folder (e.g. data/reembed/dinov2, scripts/reembed_appearance.py)
  --compare-gallery: paired baseline vs nearest gallery, resampling whole matches
"""
import argparse
import glob
import json
import random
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
        for t in originals:
            if t.id in held:
                g = held[t.id]
                kind = ("ok" if t.team == g else "none" if t.team is None
                        else "teammate" if tr.alliance_of[t.team] == tr.alliance_of[g] else "opponent")
                out[kind] += len(t.obs)
    return path, out


def gallery_summary(pairs):
    import numpy as np

    counts = np.array([[before['ok'], after['ok'], sum(before.values())] for before, after in pairs])
    if not len(counts) or not counts[:, 2].sum():
        raise ValueError('No eligible held-out observations')
    baseline, candidate, total = counts.sum(axis=0)
    samples = np.random.default_rng(0).integers(len(counts), size=(4000, len(counts)))
    old, new, size = counts[samples].sum(axis=1).T
    low, high = np.percentile(100 * (new - old) / size, [2.5, 97.5])
    return (f'{len(counts)} matches, {total} obs: {baseline / total:.3%} -> {candidate / total:.3%}; '
            f'delta {100 * (candidate - baseline) / total:+.3f} pp (paired 95% CI {low:+.3f}, {high:+.3f})')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("glob", nargs="?", default="*")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--dir", type=Path, default=RESULTS_DIR)
    ap.add_argument('--compare-gallery', action='store_true')
    ap.add_argument('--workers', type=int)
    a = ap.parse_args()
    sets = {k: (float(v) if "." in v else int(v)) for k, v in (s.split("=") for s in a.set)}
    files = sorted(glob.glob(str(a.dir / f"{a.glob}_tracklets.json")))
    events: dict = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        if a.compare_gallery:
            jobs = [(path, a.k, dict(sets, NEAREST_GALLERY=enabled)) for path in files for enabled in (False, True)]
            results = iter(ex.map(score, jobs))
            pairs = []
            for path, before in results:
                other_path, after = next(results)
                if path != other_path or sum(before.values()) != sum(after.values()):
                    raise ValueError(f'Mismatched gallery evaluation: {path}')
                if before:
                    pairs.append((before, after))
            print(gallery_summary(pairs))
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
