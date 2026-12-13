"""Export one row per L2-L4 placement for footage review. Coordinates are in field metres."""
import argparse
import csv
import json
from pathlib import Path


def review_rows(result):
    start = result["clock"]["auto_end_vt"] - result["clock"]["auto_len"] - 1.
    seen = set()
    for e in sorted(result["events"], key=lambda e: e.get("node", {}).get("t", e["t"])):
        n = e.get("node")
        if not n or n["level"] not in ("L2", "L3", "L4"):
            continue
        key = (e["alliance"], n["branch"], n["level"])
        if key in seen:
            raise ValueError(f"Duplicate placement {key}")
        seen.add(key)
        close = [team for team, fit in n["at_spot"].items() if fit >= .5]
        status = ("score time only" if n["timed"] != "coral" else "no strong position" if not close
                  else "multiple robots" if len(close) > 1 else "credit conflict" if close[0] != str(e["team"])
                  else "single candidate")
        x, y, z = n["center_m"]
        yield {"review_video_s": round(n["t"] - start, 2), "source_video_s": n["t"],
               "alliance": key[0], "phase": e["phase"], "branch": key[1], "level": key[2],
               "team": e["team"], "center_x_m": x, "center_y_m": y, "center_z_m": z,
               "first_fill_estimate_s": n["observed_t"], "paired_score_s": n["posted_t"],
               "evidence": status, "team_position_fits": json.dumps(n["at_spot"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(review_rows(json.loads(args.result.read_text())))
    if not rows:
        parser.error("No branch placements in this result")
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
