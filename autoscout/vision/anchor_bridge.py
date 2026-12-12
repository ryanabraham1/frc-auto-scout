"""Support unread fragments when earlier and later verified motion agree."""
from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate
from math import dist


def bridge_votes(fragments, teams, anchor_team, link, max_speed, max_gap=4.0):
    references = {}
    for fragment in fragments:
        if fragment.recovered or len(fragment.obs) < 2:
            continue
        team = anchor_team(fragment)
        if team is None or (fragment.manual is None and len(fragment.reads) != 1):
            continue
        references.setdefault(team, []).append(fragment)

    indices = {}
    for team, anchors in references.items():
        ordered = sorted(anchors, key=lambda item: (item.t0, item.id))
        indices[team] = ([item.t0 for item in ordered], list(accumulate((item.t1 for item in ordered), max)), ordered)

    votes = {}
    for query in fragments:
        if query.manual is not None or query.reads or query.recovered or len(query.obs) < 2:
            continue
        for alliance, roster in teams.items():
            if query.alliance_frac(alliance) < 0.8:
                continue
            earlier, later = [], []
            for team in roster:
                if team not in indices:
                    continue
                starts, ends, ordered = indices[team]
                boundary = bisect_left(starts, query.t0)
                if not boundary or boundary == len(ordered):
                    continue
                before, after = ordered[boundary - 1:boundary + 1]
                if ends[boundary - 1] > query.t0 or after.t0 < query.t1:
                    continue
                if max(query.t0 - before.t1, after.t0 - query.t1) > max_gap:
                    continue
                for left, right, scores in ((before, query, earlier), (query, after, later)):
                    feasible = dist(left.p1, right.p0) <= 0.6 + max_speed * (right.t0 - left.t1)
                    scores.append((link(left, right) if feasible else float('inf'), team))
            if len(earlier) < 2:
                continue
            earlier.sort()
            later.sort()
            if earlier[0][1] != later[0][1]:
                continue
            if all(scores[0][0] <= 3 and scores[1][0] - scores[0][0] >= 2 for scores in (earlier, later)):
                votes[query.id] = earlier[0][1]
    return votes
