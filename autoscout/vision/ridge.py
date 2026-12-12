"""Fit a roster classifier from bumper-confirmed DINOv2 tracklets, never inferred identities."""
from __future__ import annotations

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

DIMENSION = 384 + 116
WEIGHT = 45.0
REGULARIZATION = 0.01
MARGIN = 0.65


def clear_read(fragment):
    if len(fragment.obs) < 2 or not fragment.reads:
        return None
    top = max(fragment.reads, key=fragment.reads.get)
    rest = sum(value for team, value in fragment.reads.items() if team != top)
    return top if fragment.reads[top] >= 1.5 and rest <= 0.3 * fragment.reads[top] else None


def _valid(vector):
    return vector is not None and vector.shape == (DIMENSION,) and 0.99 < np.linalg.norm(vector) < 1.01


def references(fragments, teams):
    return [(team, fragment.emb) for fragment in fragments
            if not fragment.recovered and fragment.manual is None and _valid(fragment.emb)
            and (team := clear_read(fragment)) in teams]


def score(fragments, teams, earlier):
    """One joint fit for both alliances. No appearance vote on training or manual fragments."""
    queries = []
    for fragment in fragments:
        fragment.app = {}
        fragment.mapp = {}
        if (not fragment.recovered and fragment.manual is None and len(fragment.obs) >= 2
                and clear_read(fragment) is None and _valid(fragment.emb)):
            queries.append(fragment)
    refs = references(fragments, teams)
    refs.extend((team, vector) for team, vector in earlier if team in teams and _valid(vector))
    roster = sorted({team for team, vector in refs})
    if not queries or len(roster) < 2:
        return 0
    labels, vectors = zip(*refs)
    design = np.asarray(vectors, dtype=float)
    targets = (np.asarray(labels)[:, None] == roster).astype(float)
    samples = np.stack([fragment.emb for fragment in queries])
    if len(design) <= DIMENSION:
        gram = design @ design.T + REGULARIZATION * np.eye(len(design))
        scores = samples @ design.T @ np.linalg.solve(gram, targets)
    else:
        gram = design.T @ design + REGULARIZATION * np.eye(DIMENSION)
        scores = samples @ np.linalg.solve(gram, design.T @ targets)
    best = scores.max(axis=1, keepdims=True)
    second = np.partition(scores, -2, axis=1)[:, -2:-1]
    rivals = np.where(scores == best, second, best)
    margins = np.clip((scores - rivals) / MARGIN, -0.35, 1.0)
    for fragment, row in zip(queries, margins):
        fragment.mapp = dict(zip(roster, row.tolist()))
    return len(queries)


def save(directory: Path, match: str, examples):
    """Replace the entire qualification match, including when corrections leave it empty."""
    if not re.fullmatch(r'2025[a-z0-9]+_qm\d+', match):
        return
    directory.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=directory, delete=False)
    try:
        with temp:
            np.savez(temp, teams=np.array([team for team, vector in examples], dtype=int),
                     vectors=np.array([vector for team, vector in examples], dtype=np.float32))
        Path(temp.name).replace(directory / f'{match}.npz')
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load(directory: Path, match: str, teams):
    """Qualification order, not processing order. Playoffs and unknown formats use local reads only."""
    key = re.fullmatch(r'(2025[a-z0-9]+)_qm(\d+)', match)
    if not key:
        return []
    examples = []
    for path in sorted(directory.glob(f'{key[1]}_qm*.npz')):
        number = path.stem.removeprefix(f'{key[1]}_qm')
        if not number.isdigit() or int(number) >= int(key[2]):
            continue
        with np.load(path, allow_pickle=False) as archive:
            examples.extend((int(team), vector) for team, vector in zip(archive['teams'], archive['vectors'])
                            if team in teams and _valid(vector))
    return examples
