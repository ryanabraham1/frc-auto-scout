"""Recompute saved tracklets' appearance features with another backbone, for an A/B of robot identity.

Processing keeps one appearance feature per tracklet (vision/appearance.py) and drops the crops. To try
another backbone without processing matches again, this re-cuts the same crops from the video (the
tracklet's box every READ_EVERY s, as the tracker does), embeds them, and writes copies of the
tracklets with the new features to a separate folder. The saved results are not touched.

    python scripts/reembed_appearance.py "2025casj_*" --backbone dinov2
    python scripts/identity_holdout.py "2025casj_*"                                   # current features
    python scripts/identity_holdout.py "2025casj_*" --dir data/reembed/dinov2         # new features

Needs the match videos (data/videos) and, for dinov2, a GPU to be quick (it runs on CPU too, slowly).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout import config  # noqa: E402
from autoscout.pipeline import RESULTS_DIR, VIDEO_DIR  # noqa: E402
from autoscout.video import Video  # noqa: E402
from autoscout.vision import appearance  # noqa: E402
from autoscout.vision.tracker import APP_SIZE, READ_EVERY  # noqa: E402


def crop_plan(tracklets: list[dict]) -> dict[int, list[tuple[float, tuple]]]:
    """{tracklet index: [(t, box)]}: the boxes the tracker would have cut appearance crops from."""
    plan = {}
    for i, x in enumerate(tracklets):
        last, rows = -1e9, []
        for o in x["obs"]:
            t, box = o[0], o[3]
            if t - last >= READ_EVERY and box[2] - box[0] >= 24:
                rows.append((t, tuple(box)))
                last = t
        if rows:
            plan[i] = rows
    return plan


def cut_crops(video: Video, plan: dict) -> dict[int, list[np.ndarray]]:
    """Crops for the plan, decoding the video once from the first to the last time needed."""
    want: dict[float, list] = {}
    for i, rows in plan.items():
        for t, box in rows:
            want.setdefault(round(t, 3), []).append((i, box))
    if not want:
        return {}
    times = np.array(sorted(want))
    half = 0.5 / video.fps
    out: dict[int, list] = {}
    for t, frame in video.iter_frames(float(times[0]) - half, float(times[-1]) + half):
        k = int(np.searchsorted(times, t - half))
        if k >= len(times) or abs(times[k] - t) > half:
            continue
        for i, box in want.pop(float(times[k]), []):
            x0, y0, x1, y1 = [int(v) for v in box]
            c = frame[max(0, y0): y1, max(0, x0): x1]
            if c.size:
                out.setdefault(i, []).append(cv2.resize(c, (APP_SIZE, APP_SIZE)))
    return out


def reembed(path: Path, out_dir: Path, backbone: str) -> str:
    key = path.name[: -len("_tracklets.json")]
    result = RESULTS_DIR / f"{key}.json"
    if not result.exists():
        return f"{key}: no result"
    vid = VIDEO_DIR / f"{json.loads(result.read_text()).get('video')}.mp4"
    if not vid.exists():
        return f"{key}: no video at {vid}"
    d = json.loads(path.read_text())
    crops = cut_crops(Video(str(vid)), crop_plan(d["tracklets"]))
    flat = [c for i in sorted(crops) for c in crops[i]]
    F = appearance.features(flat, backbone=backbone)
    k = 0
    for i, x in enumerate(d["tracklets"]):
        x["emb"] = None
    for i in sorted(crops):
        n = len(crops[i])
        d["tracklets"][i]["emb"] = [round(float(v), 4) for v in appearance.mean_unit(F[k: k + n])]
        k += n
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / path.name).write_text(json.dumps(d))
    return f"{key}: {len(crops)} tracklets, {len(flat)} crops"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("glob", help='match keys, e.g. "2025casj_*"')
    ap.add_argument("--backbone", default="dinov2", choices=["dinov2", "detector"])
    ap.add_argument("--out", type=Path, help="default data/reembed/<backbone>")
    a = ap.parse_args()
    out = a.out or config.DATA_DIR / "reembed" / a.backbone
    for f in sorted(glob.glob(str(RESULTS_DIR / f"{a.glob}_tracklets.json"))):
        print(reembed(Path(f), out, a.backbone), flush=True)
