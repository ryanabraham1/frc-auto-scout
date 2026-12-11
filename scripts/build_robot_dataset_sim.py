"""Robot-detector training frames from sim matches, with the sim's exact boxes.

scripts/sim/simdata.mjs renders sim matches through a real event's cameras and records, for every robot
in every view, the box of the pixels that show it and how much of it is hidden. Here each still becomes
two training images, cropped as the pipeline crops that event's broadcast: the wide shot, and the close-up
cameras side by side (as the broadcast shows them, and so that at the training size each one is about as
large as the pipeline's close-up pass makes it; alone, a small panel would be blown up to twice that):

  * a robot at least MIN_VISIBLE in view is a label (its visible box);
  * a robot less visible than that is painted out, so a sliver of bumper is neither a robot nor background;
  * the image is then worn down the way a broadcast is (rescaled, blurred, noisy, recompressed), because
    a clean render is the easiest thing for a detector to tell from real footage.

usage: python scripts/build_robot_dataset_sim.py SIM_DIR [SIM_DIR ...] [--out data/datasets/robots_sim]
Each SIM_DIR is one sim match; it is named as a match of its own (2026sim<event>_qm<n>, n from the
folder's trailing number), so the training split keeps all its frames on one side.
"""
import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

from autoscout import config
from autoscout.train.pseudo_label import paint_out
from autoscout.train.sam_label import write_label
from autoscout.vision.detect import Det

MIN_VISIBLE = 0.35  # share of the robot's own pixels in view for it to be a label
MIN_PX = 12  # a visible box smaller than this on either side is no label


def broadcast(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """What a camera, a stream encoder and a re-encode do to a picture."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    out = 255.0 * (out / 255.0) ** rng.uniform(0.75, 1.3)  # gamma
    out = (out - 127.5) * rng.uniform(0.85, 1.2) + 127.5 + rng.uniform(-14, 14)  # contrast, brightness
    grey = out.mean(2, keepdims=True)
    out = grey + (out - grey) * rng.uniform(0.7, 1.25)  # saturation
    out = np.clip(out, 0, 255).astype(np.uint8)
    s = rng.uniform(0.55, 1.0)  # a 720p or softer stream shown at 1080p
    if s < 0.97:
        out = cv2.resize(cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.6:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1.5, 6.0), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(28, 80)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


def side_by_side(panels: list, gap: int = 10) -> tuple[np.ndarray, list]:
    """Pictures in a row on grey, with their labels moved along."""
    h = max(p.shape[0] for p, _ in panels)
    row = np.full((h, sum(p.shape[1] for p, _ in panels) + gap * (len(panels) - 1), 3), 114, np.uint8)
    labels, x = [], 0
    for p, ls in panels:
        row[: p.shape[0], x: x + p.shape[1]] = p
        labels += [(a, x0 + x, y0, x1 + x, y1) for a, x0, y0, x1, y1 in ls]
        x += p.shape[1] + gap
    return row, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sims", nargs="+")
    ap.add_argument("--out", default=str(config.DATA_DIR / "datasets" / "robots_sim"))
    ap.add_argument("--every", type=int, default=1, help="use every n-th still")
    a = ap.parse_args()
    out, n_img, n_box, n_hidden = Path(a.out), 0, 0, 0
    for k, sim in enumerate(map(Path, a.sims), 1):
        spec = json.loads((sim / "labels.json").read_text())
        cams = spec["cams"]
        event = cams.get("event", "sim")
        rng = random.Random(spec.get("seed", k))
        regions = {v["name"]: list(v["region"]) for v in cams["views"]}
        if cams.get("wide_view"):  # the wide shot as the pipeline crops it for this event
            x, y, w, h = cams["wide_view"]
            regions["wide"] = [x, y, x + w, y + h]
        for fr in spec["frames"][:: a.every]:
            img = cv2.imread(str(sim / fr["file"]))
            if img is None:
                continue
            number = re.search(r"(\d+)$", sim.name)
            stem = f"{event[:4]}sim{event[4:]}_qm{number[1] if number else k}_{fr['n']:05d}"
            panels = []  # the close-ups of this still: (picture, labels)
            for name, (x0, y0, x1, y1) in regions.items():
                labels, hidden = [], []
                for b in fr["boxes"]:
                    if b["view"] != name or not b["box"]:
                        continue
                    bx0, by0, bx1, by1 = (max(x0, b["box"][0]) - x0, max(y0, b["box"][1]) - y0,
                                          min(x1, b["box"][2]) - x0, min(y1, b["box"][3]) - y0)
                    if bx1 - bx0 < 2 or by1 - by0 < 2:
                        continue  # outside this crop
                    # cut by the crop's edge counts as hidden too
                    inside = ((bx1 - bx0) * (by1 - by0)) / max(1.0, (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
                    visible = b["visible"] * inside
                    if visible >= MIN_VISIBLE and min(bx1 - bx0, by1 - by0) >= MIN_PX:
                        labels.append((b["alliance"], bx0, by0, bx1, by1))
                    else:
                        hidden.append(Det(bx0, by0, bx1, by1, 1.0, b["alliance"]))
                crop = broadcast(paint_out(np.ascontiguousarray(img[y0:y1, x0:x1]), hidden, labels), rng)
                n_box, n_hidden = n_box + len(labels), n_hidden + len(hidden)
                if name == "wide":
                    write_label(crop, labels, f"{stem}_wide", out)
                    n_img += 1
                else:
                    panels.append((crop, labels))
            if panels:
                write_label(*side_by_side(panels), f"{stem}_closeups", out)
                n_img += 1
        print(sim.name, event, len(spec["frames"][:: a.every]), "stills", flush=True)
    print(f"{n_img} images, {n_box} robot labels, {n_hidden} slivers painted out -> {out}")


if __name__ == "__main__":
    main()
