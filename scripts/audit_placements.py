"""Compare single-fill placements with independent labels, or check map coverage alone."""
import argparse
import json
from collections import Counter
from pathlib import Path


def result_rows(result):
    if "placements" in result:
        return result["placements"]
    # 2025 reference adapter. Trough locations have no unique official slot.
    if result.get("year") != 2025:
        raise ValueError("Expected placements or a 2025 result")
    return [dict(alliance=e["alliance"], location=n["branch"], level=n["level"],
                 phase=e["phase"], team=e.get("team"), t=n["t"])
            for e in result["events"] if (n := e.get("node")) and n["level"] in ("L2", "L3", "L4")]


def key(row):
    return row["alliance"], row["location"], row["level"]


def audit(expected, actual, tolerance=1.5):
    """Grade a complete map. Duplicate predictions never earn partial credit."""
    truth = {key(row): row for row in expected}
    if len(truth) != len(expected):
        raise ValueError("Expected a single truth entry per location and level")
    predictions = {}
    for row in actual:
        predictions.setdefault(key(row), []).append(row)
    issues = []
    counts = Counter()
    for k, label in truth.items():
        found = predictions.get(k, [])
        if label.get("team") is not None:
            counts["scorer_labels"] += 1
        if label.get("t") is not None:
            counts["time_labels"] += 1
        if len(found) != 1:
            issues.append([*k, "duplicate" if found else "missing"])
            continue
        row = found[0]
        if row["phase"] != label["phase"]:
            issues.append([*k, "wrong phase"])
            continue
        counts["matched"] += 1
        if row.get("team") is None:
            issues.append([*k, "unresolved scorer"])
        elif label.get("team") is not None:
            if row["team"] == label["team"]:
                counts["correct_scorer"] += 1
            else:
                issues.append([*k, "wrong scorer"])
        if row.get("t") is None:
            issues.append([*k, "unresolved time"])
        elif label.get("t") is not None:
            if abs(row["t"] - label["t"]) <= tolerance:
                counts["correct_time"] += 1
            else:
                issues.append([*k, "wrong time"])
    for k in predictions.keys() - truth.keys():
        issues.append([*k, "unexpected"])
    return dict(expected=len(truth), predicted=len(actual), matched=counts["matched"],
                scorer_labels=counts["scorer_labels"], correct_scorer=counts["correct_scorer"],
                time_labels=counts["time_labels"], correct_time=counts["correct_time"], issues=issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--tolerance", type=float, default=1.5)
    args = parser.parse_args()
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if truth["match_key"] != result["match_key"]:
        parser.error("Match keys differ")
    print(json.dumps(audit(truth["placements"], result_rows(result), args.tolerance), indent=2))
