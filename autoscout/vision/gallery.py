"""Compare unread tracklets to the closest verified look in the current match."""
from __future__ import annotations

import numpy as np


def score_gallery(tracklets, teams, anchor_team, margin: float, read_top: int) -> int:
    """Freeze references before scoring. Never use assigned identities as references."""
    groups = {}
    for tracklet in tracklets:
        tracklet.mapp = {}
        if tracklet.emb is None or tracklet.recovered:
            continue
        vector = np.asarray(tracklet.emb, dtype=np.float32)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            continue
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-8:
            continue
        groups.setdefault(vector.size, []).append((tracklet, vector / norm, anchor_team(tracklet)))

    scored = 0
    for group in groups.values():
        vectors = np.stack([vector for _, vector, _ in group])
        ids = np.array([tracklet.id for tracklet, _, _ in group])
        for roster in teams.values():
            scores = {}
            for team in roster:
                indices = [index for index, (_, _, label) in enumerate(group) if label == team]
                if not indices:
                    continue
                similarities = vectors @ vectors[indices].T
                similarities[ids[:, None] == ids[indices]] = -np.inf
                scores[team] = np.sort(similarities, axis=1)[:, -read_top:]
            if len(scores) < 2:
                continue
            for index, (tracklet, _, _) in enumerate(group):
                matches = {}
                for team, rows in scores.items():
                    row = rows[index]
                    if np.isfinite(row[-1]):
                        matches[team] = float(row[np.isfinite(row)].mean() if tracklet.reads else row[-1])
                if len(matches) < 2:
                    continue
                for team, similarity in matches.items():
                    rival = max(value for other, value in matches.items() if other != team)
                    tracklet.mapp[team] = max(-1.0, min(1.0, (similarity - rival) / margin))
                scored += 1
    return scored
