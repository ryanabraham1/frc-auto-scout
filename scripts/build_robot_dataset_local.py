"""Robot-detector pseudo labels from matches already processed on this PC (no downloads).

Each saved result names its video, its own wide-shot crop and field points (framing shifts from match
to match) and its match clock, so clips are cut from inside the match and tracks are checked against
that match's field. Matches are spread evenly over each event's schedule.

usage: python scripts/build_robot_dataset_local.py --teacher W.pt [--second W2.pt] [--with-own]
           [--per-event 12] [--clips 2] [--clip-s 15] [--skip MATCH ...] [EVENT ...]

--teacher / --second: detectors of two families (for example Team 2102's YOLO and RT-DETR); --with-own
adds the deployed detector as one more opinion. Boxes are kept by agreement (autoscout/train/agreement.py)
and then by the track filter (autoscout/train/pseudo_label.py). Benchmark matches (data/det_eval) and
--skip matches are never labelled, so they stay honest tests.
"""
import argparse
import json
import re
from pathlib import Path

from autoscout import config, games
from autoscout.field import Calibration
from autoscout.train.agreement import AgreementTeacher
from autoscout.train.pseudo_label import label_clip
from autoscout.train.sam_label import DATASET
from autoscout.train.train_robots import held_out
from autoscout.video import Video
from autoscout.vision.detect import RobotDetector, default_detector

ap = argparse.ArgumentParser()
ap.add_argument("events", nargs="*")
ap.add_argument("--teacher", required=True)
ap.add_argument("--teacher-imgsz", type=int, default=1280)
ap.add_argument("--second")
ap.add_argument("--second-imgsz", type=int, default=1024)
ap.add_argument("--with-own", action="store_true")
ap.add_argument("--per-event", type=int, default=12)
ap.add_argument("--clips", type=int, default=2)
ap.add_argument("--clip-s", type=float, default=15.0)
ap.add_argument("--hz", type=float, default=6.0)
ap.add_argument("--every", type=int, default=4, help="write every n-th processed frame")
ap.add_argument("--skip", nargs="*", default=[])
ap.add_argument("--out", default=str(DATASET))
a = ap.parse_args()


def video_of(r: dict) -> Path | None:
    kept = sorted((config.DATA_DIR / "integration" / "clips").glob(f"{r['match_key']}_*.mp4"), key=lambda p: p.stat().st_mtime)
    v = str(r.get("video") or "")
    for p in [*kept[-1:], Path(v), config.DATA_DIR / "videos" / f"{v}.mp4", config.DATA_DIR / "integration" / "clips" / f"{v}.mp4"]:
        if p.is_file():
            return p
    return None


teacher = RobotDetector(a.teacher, conf=0.12, imgsz=a.teacher_imgsz)
if a.second:
    teacher = AgreementTeacher(teacher, RobotDetector(a.second, conf=0.12, imgsz=a.second_imgsz))
if a.with_own:
    teacher = AgreementTeacher(teacher, default_detector(conf=0.12))

skip = held_out() | set(a.skip)
by_event: dict[str, list[dict]] = {}
for p in sorted((config.DATA_DIR / "results").glob("*.json")):
    if not re.fullmatch(r"20\d{2}[a-z0-9]+_qm\d+", p.stem) or p.stem in skip:
        continue
    try:
        r = json.loads(p.read_text())
    except ValueError:
        continue
    c = r.get("calibration") or {}
    if c.get("view") and len(c.get("points") or {}) >= 4 and r.get("clock") and (not a.events or r["event_key"] in a.events):
        by_event.setdefault(r["event_key"], []).append(r)

out = Path(a.out)
done_file = out / "clips_done.json"
done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
for ev, rs in sorted(by_event.items()):
    rs.sort(key=lambda r: r["match_number"])
    n = min(a.per_event, len(rs))
    for r in [rs[int(i * (len(rs) - 1) / max(n - 1, 1))] for i in range(n)]:
        path = video_of(r)
        if path is None:
            print(r["match_key"], "no local video", flush=True)
            continue
        v = Video(path)
        c, clk = r["calibration"], r["clock"]
        cal = Calibration(event_key=ev, year=r["year"], view=tuple(c["view"]),
                          points={k: tuple(q) for k, q in c["points"].items()})
        t0, t1 = clk["auto_end_vt"] - clk["auto_len"], min(clk["teleop_end_vt"], v.duration)
        if (v.width, v.height) != (1920, 1080) or t1 - t0 < 3 * a.clip_s:
            print(r["match_key"], "skipped: video does not fit its result", flush=True)
            continue
        for i in range(a.clips):
            s = t0 + 2 + i * (t1 - t0 - a.clip_s - 4) / max(a.clips - 1, 1)
            stem = f"{r['match_key']}_{int(s)}"
            if stem in done:
                continue
            # these teachers are strong: a robot parked all clip is kept, and what they saw but the track
            # filter dropped is painted out rather than taught as background
            k = label_clip(v, teacher, s, a.clip_s, a.hz, a.every, stem, cal=cal, fm=games.get(r["year"]).field,
                           dataset=out, keep_still=0.6, paint=True)
            done.add(stem)
            out.mkdir(parents=True, exist_ok=True)
            done_file.write_text(json.dumps(sorted(done)))
            print(stem, k, "frames", flush=True)
        v.close()
print("dataset:", out, flush=True)
