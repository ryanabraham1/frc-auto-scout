"""How often a 2025 ALGAE score goes to who really made it, against scores checked on footage
(benchmarks/attribution/algae_2025.footage_checks.json: every NET and PROCESSOR score of its matches).

A score is right when the scouting report counts it for the robot that made it, or for no robot when the human
player threw it or a robot of the other alliance put it in. Counts are compared per alliance and goal, as a
scouting report shows them, so nothing depends on which of two posts a second apart was which.

usage: python scripts/algae_credit.py [--half development|held_out|fresh|all] [--show] [--set module.NAME=value ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, ".")
from scripts.bench2025 import _one  # noqa: E402

TRUTH = Path("benchmarks/attribution/algae_2025.footage_checks.json")
GOALS = {"net": "algae_net", "processor": "algae_processor"}


def grade(result: dict, truth: dict) -> list[dict]:
    """One row per alliance and goal: scores, how many went to the right place, and the counts themselves."""
    rows = []
    for a in ("red", "blue"):
        for goal, field in GOALS.items():
            labels = [x for x in truth["labels"] if x["alliance"] == a and x["kind"] == goal]
            want = Counter(x["team"] if x["by"] == "robot" else None for x in labels)
            got = Counter({t: result["teams"][t][field] for t in truth["teams"][a]})
            got[None] = len(labels) - sum(got.values())
            rows.append({"alliance": a, "goal": goal, "n": len(labels), "right": sum((want & got).values()),
                         "robots": sum(n for t, n in want.items() if t is not None),
                         "robots_right": sum(n for t, n in (want & got).items() if t is not None),
                         "want": dict(want), "got": {t: n for t, n in got.items() if n}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="development", choices=("development", "held_out", "fresh", "all"))
    ap.add_argument("--set", action="append", default=[], metavar="MODULE.NAME=VALUE")
    ap.add_argument("--show", action="store_true", help="every alliance and goal with a miss")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    patches = {}
    for s in args.set:
        name, value = s.split("=", 1)
        try:
            patches[name] = json.loads(value)
        except ValueError:
            patches[name] = {"True": True, "False": False}.get(value, value)
    truth = {k: m for k, m in json.loads(TRUTH.read_text())["matches"].items() if args.half in ("all", m["half"])}
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(_one, [(k, patches, list(truth)) for k in truth]))
    total = defaultdict(Counter)
    for r in results:
        for row in grade(r, truth[r["match_key"]]):
            for key in ("n", "right", "robots", "robots_right"):
                total[row["goal"]][key] += row[key]
            if args.show and row["right"] < row["n"]:
                print(f"{r['match_key']} {row['alliance']} {row['goal']}: true {row['want']} ours {row['got']}")
    for goal, c in total.items():
        print(f"{goal}: {c['right']}/{c['n']} = {100 * c['right'] / max(c['n'], 1):.1f}%  "
              f"(robots' own scores {c['robots_right']}/{c['robots']})")


if __name__ == "__main__":
    main()
