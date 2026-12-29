"""Compare paths to Parallax hand tracks with its own gt_scoring module.

Clone github.com/Paradox2102/frc-vision-scorer (tested at 16737b0, no
LFS weights needed). With numpy and scipy installed, run from this repo:

    python scripts/gt_score.py --parallax ../parallax --check 2026cur_qm8
    python scripts/gt_score.py --parallax ../parallax 2026cur_qm8=paths.json
    python scripts/gt_score.py --parallax ../parallax --format ours 2026cur_qm8=result.json
    python scripts/gt_score.py --parallax ../parallax --format rival 2026cur_qm8=tracks.csv

paths.json is a list of {team, frame OR seconds, x_m, y_m, state} records.
Times refer to the GT source video (zero-based, NOT seconds from AUTO).
Use WPILib metres (x from blue to red, y from near to far in these feeds).
state is "seen" or "filled". For unknown teams supply team=null and a
stable slot. Optional slot defaults to team. Use a common sampling grid.
By default include both kinds of path and count gaps, even at the edges,
against all visible GT marks. --window specifies a fixed processing range
in seconds relative to the annotated AUTO start, shared by both systems.

--limit scores at another distance than Parallax's 1 m. Below about 0.5 m the
marks themselves are the larger error: on 2026casnd_qm14 their own floor map is
0.33 m from two cameras solved separately, and by side cameras the marks of
2026cur_qm8 and 2026hop_qm45 are 0.27 m off in the middle case, our paths 0.14.
--recast puts the marks' pixels on the floor with our event camera instead of
the marks' own map (main view only). Score both programs the same way.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def rival_rows(path, fps):
    """Convert FRC Vision Scout analysis frames to source frames, preserving WPILib metres."""
    # config.video_frame_step at 256af8e uses every second frame of
    # 59.94/60 fps video. A match.json override takes precedence.
    match = path.with_name("match.json")
    info = json.loads(match.read_text(encoding="utf-8")) if match.is_file() else {}
    step = int(info.get("video_frame_step") or (1 if fps <= 45 else round(fps / 30)))
    if step < 1:
        raise ValueError("Invalid video_frame_step")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["status"] == "absent" or not (r["x_m"] and r["y_m"]):
                continue
            # dashboard_export treats a side view as seen, even when the
            # wide camera's status is coasted.
            seen = r["status"] == "detected" or r.get("pos_state") == "v"
            yield dict(frame=int(r["frame"]) * step, slot=r["slot"], team=r["team"] or None,
                       x_m=float(r["x_m"]), y_m=float(r["y_m"]), state="seen" if seen else "filled")


def our_rows(result):
    """Use exactly the paths our UI draws, including its short estimated links."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoscout.paths import match_paths

    paths = match_paths(result)
    if not paths:
        return
    # Convert AUTO-relative ticks back to *video* seconds with our own
    # clock. Using the hand-marked AUTO start here would move every point.
    clock = result["clock"]
    start = clock["auto_end_vt"] - clock["auto_len"]
    for team, robot in paths["robots"].items():
        for kind, state in (("runs", "seen"), ("links", "filled")):
            for first, xy in robot[kind]:
                for i in range(0, len(xy), 2):
                    yield dict(team=team, seconds=start + (first + i // 2) / paths["hz"],
                               x_m=xy[i] / 100, y_m=xy[i + 1] / 100, state=state)


def load_rows(key, path, fmt, fps):
    if fmt == "rival":
        return rival_rows(path, fps)
    data = json.loads(path.read_text(encoding="utf-8"))
    if fmt == "ours":
        if data["match_key"] != key:
            raise ValueError(f"{path} is for {data['match_key']}, expected {key}")
        return our_rows(data)
    return data


def replay(gs, docs, rows, seen_only=False, window=None):
    video = docs[0]["video"]
    fps = video["fps"]
    start = docs[0]["match_t0_frame"]
    if any(d["video"] != video or d["match_t0_frame"] != start for d in docs):
        raise ValueError("Inconsistent truth video or AUTO start")
    frames = {}
    for row in rows:
        frame = row["frame"] if "frame" in row else round(row["seconds"] * fps)
        if frame != int(frame) or not all(map(math.isfinite, (row["x_m"], row["y_m"]))):
            raise ValueError(f"Invalid frame or position: {row}")
        robots = frames.setdefault(frame, {})
        team = gs.norm_team(row["team"])
        slot = row.get("slot", team)
        if not slot or row["state"] not in ("seen", "filled") or slot in robots:
            raise ValueError(f"Missing or duplicate slot, or invalid state: {row}")
        if seen_only and row["state"] == "filled":
            continue
        robots[slot] = dict(slot=slot, team_number=team, field_pos=[row["x_m"], row["y_m"]])

    bounds = [0, video["frame_count"] - 1]
    if window:
        bounds = [start + t * fps for t in window]
    meta = {
        "summary": {"processing_ranges": [bounds], "periods": [{"label": "auto", "start_frame": start}]},
        "frames": [{"frame_num": f, "robots": list(r.values())} for f, r in frames.items()],
    }
    # Rows have already been mapped to the GT source frame grid.
    return gs.replay_from_meta(meta, src_fps=fps, fingerprint=video["fingerprint"])


def score(gs, docs, rows, limit=None, **options):
    track = replay(gs, docs, rows, **options)
    result = gs.score_match(docs, track, match_key=docs[0]["match_key"],
                            **({"match_radius_m": limit} if limit else {}))
    summary = result["headline"]
    marks = summary["n_processed"]
    if not marks:
        raise ValueError("No visible truth marks in window")
    hits = sum(r["visible"]["n_matched"] for r in result["robots"])
    # Parallax coverage averages robots equally. Also report the pooled
    # fraction to keep tracked = right + wrong + unlabelled across marks.
    return dict(marks=marks, tracked=hits / marks, right=summary["label_correct"],
                wrong=summary["label_wrong"], unlabelled=summary["unlabeled"],
                none=1 - hits / marks, median_m=summary["err"]["median"],
                parallax_coverage=summary["coverage"])


def truth_rows(docs, shuffle):
    for i, doc in enumerate(docs):
        team = docs[(i + int(shuffle)) % len(docs)]["team"]
        for k in doc["keyframes"]:
            if k["state"] in ("visible", "estimated") and k.get("field_xy"):
                x, y = k["field_xy"]
                yield dict(frame=k["frame"], x_m=x, y_m=y, team=team,
                           state="seen" if k["state"] == "visible" else "filled")


def recast(docs):
    """The marks with their main-view clicks put on the floor by our event camera."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autoscout.vision import camera3d

    cam = camera3d.load_event_camera(docs[0]["event_key"])
    if cam is None:
        raise ValueError(f"No solved camera for {docs[0]['event_key']}")
    out = []
    for doc in docs:
        size = doc["video"]["width"], doc["video"]["height"]
        marks = []
        for k in doc["keyframes"]:
            if k.get("uv") and k.get("field_xy") and k.get("view", "main") == "main":
                px = [u * c / s for u, c, s in zip(k["uv"], cam.size, size)]
                k = {**k, "field_xy": cam.floor([px], doc.get("click_height_m") or 0.0)[0][:2].tolist()}
            marks.append(k)
        out.append({**doc, "keyframes": marks})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parallax", required=True, type=Path)
    parser.add_argument("--format", choices=("common", "ours", "rival"), default="common")
    parser.add_argument("--save-rows", type=Path, help="also write common JSON files in this directory")
    parser.add_argument("--check", action="store_true", help="score truth and cyclically permuted labels")
    parser.add_argument("--seen-only", action="store_true")
    parser.add_argument("--window", nargs=2, type=float, metavar=("FROM", "TO"))
    parser.add_argument("--limit", type=float, metavar="M", help="farthest a robot may be from its mark (1)")
    parser.add_argument("--recast", action="store_true", help="put the marks on the floor with our event camera")
    parser.add_argument("inputs", nargs="+", metavar="MATCH[=PATH]")
    args = parser.parse_args()
    sys.path.insert(0, str(args.parallax.resolve()))
    from web.field import gt_scoring as gs

    results = {}
    for item in args.inputs:
        key, _, filename = item.partition("=")
        folder = args.parallax / "data/eval/ground_truth" / key
        docs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]
        if not docs or any(d["match_key"] != key for d in docs) or key in results:
            parser.error(f"Missing, inconsistent or duplicate match: {key}")
        if args.recast:
            docs = recast(docs)
        options = dict(limit=args.limit, seen_only=args.seen_only, window=args.window)
        if args.check:
            for shuffled in (False, True):
                row = score(gs, docs, truth_rows(docs, shuffled), **options)
                print(key, "shuffled" if shuffled else "self", json.dumps(row))
                if row["tracked"] != 1 or row["wrong"] != int(shuffled) or row["median_m"] != 0:
                    raise RuntimeError("Truth round-trip failed")
            continue
        if not filename:
            parser.error("Expected MATCH=PATH")
        rows = load_rows(key, Path(filename), args.format, docs[0]["video"]["fps"])
        if args.save_rows:
            rows = list(rows)
            args.save_rows.mkdir(parents=True, exist_ok=True)
            dest = args.save_rows / f"{key}.json"
            if dest.resolve() == Path(filename).resolve():
                parser.error("Refusing to overwrite input with converted paths")
            dest.write_text(json.dumps(rows), encoding="utf-8")
        results[key] = score(gs, docs, rows, **options)
    if results:
        # Equal match weights. A missing median is undefined, never zero.
        mean = {}
        for metric in next(iter(results.values())):
            values = [r[metric] for r in results.values()]
            mean[metric] = None if None in values else statistics.mean(values)
        print(json.dumps({**results, "mean": mean}, indent=2))


if __name__ == "__main__":
    main()
