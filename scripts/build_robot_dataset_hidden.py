"""Robot-detector training frames for robots that are partly hidden, labelled without hand work.

At the REEF, the BARGE, a HUB or behind a referee the detector loses robots a person still sees. Two sources:

  real  the deployed detector runs over whole matches. A robot that vanishes and comes back in the same
        place within HOLD_S was there all along: its box is filled in, and it becomes a label where the
        picture inside the box still looks like the robot did before or after (tile by tile, `still_seen`).
        Where it does not, the box is painted out: neither a robot nor background. Frames with a filled
        box are the hard ones the detector missed; as many ordinary frames of the same match go with them.
        A match has three robots a side. A frame is used only if exactly three of each are accounted for
        (labelled or painted out): with fewer, a robot stands there unlabelled and would be taught as
        background; with more, one of them is a person or a sign.
        Every written frame also gets a copy with things pasted over some of its robots (`cover`).
  sim   simulated matches that come with truth.json (boxes, visible share per robot) and their video.

usage: python scripts/build_robot_dataset_hidden.py real [--per-event 14] [--stop-after N] [--skip MATCH ...] [--out DIR]
       python scripts/build_robot_dataset_hidden.py sim SIM_DIR ... [--every 45] [--out DIR]
"""
import argparse
import json
import pickle
import random
from pathlib import Path

import cv2
import numpy as np

from autoscout import config, games
from autoscout.field import Calibration
from autoscout.pipeline import _stale_calibration
from autoscout.train.pseudo_label import link, on_field, is_person, one_label_per_robot, paint_out
from autoscout.train.sam_label import write_label
from autoscout.train.train_robots import held_out
from autoscout.video import Video
from autoscout.vision.detect import Det, PersonVeto, default_detector, iou

HZ = 5.0
HOLD_S = 5.0  # s a robot may be gone and still be the same one, if it comes back in the same place
MOVED = 0.45  # IoU of the last box before and the first after: below this it has moved
SHORT_S = 0.8  # s of a gap filled whatever the robot did (it is interpolated)
MIN_TRACK_S, MIN_PEAK = 1.5, 0.5
SEEN = 0.35  # share of the box's tiles that must still look like the robot
MIN_VISIBLE = 0.30  # sim: share of the robot in view


def video_of(r: dict) -> Path | None:
    v, d = str(r.get("video") or ""), config.DATA_DIR
    for p in (*sorted((d / "integration" / "clips").glob(f"{r['match_key']}_*.mp4"))[-1:], Path(v),
              d / "videos" / f"{v}.mp4", d / "integration" / "clips" / f"{v}.mp4"):
        if p.is_file():
            return p
    return None


def cut(img, box, size=(48, 32)):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    c = img[y0:max(y0 + 2, y1), x0:max(x0 + 2, x1)]
    return cv2.resize(c, size, interpolation=cv2.INTER_AREA).astype(np.float32) if c.size else None


def still_seen(now, ref) -> float:
    """Share of the box's 6x4 tiles that look the same as in the reference picture of the robot."""
    if now is None or ref is None:
        return 0.0
    ok = n = 0
    for y in range(0, 32, 8):
        for x in range(0, 48, 8):
            a, b = now[y:y + 8, x:x + 8].ravel(), ref[y:y + 8, x:x + 8].ravel()
            a, b = a - a.mean(), b - b.mean()
            m = float(np.linalg.norm(a) * np.linalg.norm(b))
            n += 1
            ok += m > 1.0 and float(a @ b) / m > 0.6
    return ok / n


def cover(img, boxes, rng):
    """A copy with something over some robots: a slab or column of the same frame, or a net's mesh."""
    out, H, W, did = img.copy(), *img.shape[:2], False
    for _a, *b in boxes:
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3]))
        w, h = x1 - x0, y1 - y0
        if w < 12 or h < 12 or rng.random() > 0.45:
            continue
        kind = rng.random()
        if kind < 0.35:  # a net or truss: thin see-through lines over all of it
            colour, step = rng.choice([(210, 210, 210), (60, 60, 60), (150, 60, 40), (40, 40, 160)]), rng.randint(5, 11)
            layer = out[y0:y1, x0:x1].copy()
            for k in range(-h, w, step):
                cv2.line(layer, (k, 0), (k + h, h), colour, 1)
                cv2.line(layer, (k + h, 0), (k, h), colour, 1)
            m = rng.uniform(0.35, 0.7)
            out[y0:y1, x0:x1] = cv2.addWeighted(layer, m, out[y0:y1, x0:x1], 1 - m, 0)
        else:
            if kind < 0.75:  # a column (a person, a post, a robot) over one side
                cw, ch = int(w * rng.uniform(0.25, 0.55)), h
                cx, cy = (x0 if rng.random() < 0.5 else x1 - cw), y0
            else:  # a slab over the bottom, never all of the bumper
                cw, ch = int(w * rng.uniform(0.6, 0.85)), int(h * rng.uniform(0.25, 0.5))
                cx, cy = (x0 if rng.random() < 0.5 else x1 - cw), y1 - ch
            sx, sy = rng.randint(0, W - cw), rng.randint(0, H - ch)
            if any(sx < q[3] and sx + cw > q[1] and sy < q[4] and sy + ch > q[2] for q in boxes):
                continue
            out[cy:cy + ch, cx:cx + cw] = img[sy:sy + ch, sx:sx + cw]
        did = True
    return out if did else None


def tracks_of(dets, people, cal, fm, off):
    """[(alliance, {frame: box}, {frame: (before, after)} for filled frames that need a look)]"""
    out = []
    for tr in link(dets, max_miss=int(HOLD_S * HZ)):
        R = [r for r in tr.rows]
        if (R[-1][0] - R[0][0]) / HZ < MIN_TRACK_S or max(r[5] for r in R) < MIN_PEAK or len(R) < 5:
            continue
        votes = [r[6] for r in R if r[6]]
        if not votes or not on_field(R, cal, fm, off) or is_person(R, people):
            continue
        a = max(set(votes), key=votes.count)
        if votes.count(a) < 0.8 * len(votes):
            continue
        boxes, look = {r[0]: r[1:5] for r in R}, {}
        for p, q in zip(R, R[1:]):
            gap = q[0] - p[0]
            if gap <= 1:
                continue
            same = iou(Det(*p[1:5], 1, a), Det(*q[1:5], 1, a)) >= MOVED
            if gap > SHORT_S * HZ and not same:
                continue
            for k in range(p[0] + 1, q[0]):
                f = (k - p[0]) / gap
                boxes[k] = tuple(np.array(p[1:5]) * (1 - f) + np.array(q[1:5]) * f)
                if gap > 2:
                    look[k] = (p[0], q[0])
        out.append((a, boxes, look))
    return out


def real(a):
    skip, by_event = held_out() | set(a.skip), {}
    for p in sorted((config.DATA_DIR / "results").glob("*.json")):
        r = json.loads(p.read_text())
        if not isinstance(r, dict) or not r.get("clock") or r.get("match_key") in skip:
            continue
        c = r.get("calibration") or {}
        if c.get("view") and len(c.get("points") or {}) >= 4 and video_of(r):
            by_event.setdefault(r["event_key"], []).append(r)
    det, veto, out = default_detector(conf=0.12), PersonVeto(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / "matches_done.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {}
    for ev, rs in sorted(by_event.items()):
        rs.sort(key=lambda r: r["match_number"])
        n = min(a.per_event, len(rs))
        for r in [rs[int(i * (len(rs) - 1) / max(n - 1, 1))] for i in range(n)]:
            key = r["match_key"]
            if key in done:
                continue
            if a.stop_after == 0:
                return
            a.stop_after -= 1
            v, c, clk, rng = Video(video_of(r)), r["calibration"], r["clock"], random.Random(key)
            if [v.width, v.height] != list(c.get("frame_size") or (1920, 1080)):
                print(key, "skipped: the video is not the size its result was made from", flush=True)
                continue
            cal, base = Calibration(event_key=ev, year=r["year"], view=tuple(c["view"]),
                                    points={k: tuple(q) for k, q in c["points"].items()}), Calibration.load(ev)
            if base is not None and _stale_calibration(c, base):  # the event's map was redone since
                cal = base
            x, y, w, h = cal.view
            t0, t1 = clk["auto_end_vt"] - clk["auto_len"], min(clk["teleop_end_vt"], v.duration)
            step = max(1, round(v.fps / HZ))
            frames, dets, raw, people = [], [], [], {}

            def flush(batch):
                for im, ds, ps in zip(batch, det(batch), veto.people_many(batch)):
                    people[len(dets)] = ps
                    raw.append(ds)
                    dets.append([d for d in ds if d.conf >= 0.25])

            batch, cache = [], out / "detections" / f"{key}.pkl"
            kept = pickle.loads(cache.read_bytes()) if cache.exists() else None
            for _t, f in v.iter_frames(t0, t1, step=step):
                f = np.ascontiguousarray(f[y: y + h, x: x + w])
                frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 96])[1])  # memory
                if kept is not None:
                    continue
                batch.append(f)
                if len(batch) == 8:
                    flush(batch)
                    batch = []
            if batch:
                flush(batch)
            v.close()
            if kept is not None:
                dets, raw, people = kept
            else:
                cache.parent.mkdir(exist_ok=True)
                cache.write_bytes(pickle.dumps((dets, raw, people)))
            pic = lambda k: cv2.imdecode(frames[k], 1)
            trs = tracks_of(dets, people, cal, games.get(r["year"]).field, (x, y))
            hard, lost = {}, {}
            for i, (_a, boxes, look) in enumerate(trs):
                for k, (p, q) in look.items():
                    now = pic(k)
                    s = max(still_seen(cut(now, boxes[k]), cut(pic(e), boxes[e])) for e in (p, q))
                    (hard if s >= SEEN else lost).setdefault(k, []).append(i)
            # robots accounted for on each side: labelled, or known to be there and painted out
            count = lambda k: tuple(len(one_label_per_robot([(al, *b[k]) for al, b, _l in trs if k in b and al == side]))  # noqa: E731
                                    for side in ("red", "blue"))
            six = {k for k in range(len(frames)) if count(k) == (3, 3)}
            hard = {k: i for k, i in hard.items() if k in six}
            pick = sorted(hard, key=lambda k: (k * 7919) % 10007)[: a.per_match]
            easy = [k for k in six if k not in hard and k not in lost]
            pick += rng.sample(easy, min(len(easy), max(a.per_match // 3, len(pick))))
            m = 0
            for k in sorted(set(pick)):
                gone = lost.get(k, [])
                labels = one_label_per_robot([(al, *b[k]) for i, (al, b, _l) in enumerate(trs) if k in b and i not in gone])
                unsure = [Det(*trs[i][1][k], 1.0, trs[i][0]) for i in gone]
                f = paint_out(pic(k), [*[d for d in raw[k] if not any(iou(d, q) > 0.6 for q in people[k])], *unsure], labels)
                write_label(f, labels, f"{key}_{k:05d}", out)
                m += 1
                g = cover(f, labels, rng)
                if g is not None:
                    write_label(g, labels, f"{key}_{k:05d}_cov", out)
            done[key] = dict(frames=len(frames), six=len(six), hard=len(hard), unsure=len(lost), written=m)
            done_file.write_text(json.dumps(done, indent=1))
            print(key, done[key], flush=True)


def sim(a):
    import importlib.util
    spec = importlib.util.spec_from_file_location("simset", Path(__file__).with_name("build_robot_dataset_sim.py"))
    simset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simset)
    for d in map(Path, a.sims):
        truth, rng = json.loads((d / "truth.json").read_text()), random.Random(d.name)
        key = truth["match"]
        name = f"{key[:4]}sim{key[4:].split('_')[0]}_{key.split('_')[1]}"
        cap, n = cv2.VideoCapture(str(d / "frames.mp4")), 0
        for k, fr in enumerate(truth["frames"]):
            if not cap.grab():
                break
            if k % a.every:
                continue
            ok, img = cap.retrieve()
            H, W = img.shape[:2]
            labels, hidden = [], []
            for r in fr["robots"]:
                b, full = r.get("box_visible"), r.get("box_amodal")
                if not b or not full:
                    continue
                area = max(1.0, (full[2] - full[0]) * (full[3] - full[1]))
                share = (b[2] - b[0]) * (b[3] - b[1]) / area
                fill = r.get("visible_px", 0) / area  # a robot fills about 0.6 of its box
                if min(b[2] - b[0], b[3] - b[1]) >= 12 and share >= MIN_VISIBLE and fill >= 0.6 * MIN_VISIBLE:
                    labels.append((r["alliance"], *b))
                elif b[2] > b[0] and b[3] > b[1]:
                    hidden.append(Det(*b, 1.0, r["alliance"]))
            g = simset.broadcast(paint_out(img, hidden, labels), rng)
            write_label(g, labels, f"{name}_{k:05d}", Path(a.out))
            c = cover(g, labels, rng) if rng.random() < 0.4 else None
            if c is not None:
                write_label(c, labels, f"{name}_{k:05d}_cov", Path(a.out))
            n += 1
        print(key, n, "frames", flush=True)


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="kind", required=True)
p = sub.add_parser("real")
p.add_argument("--per-event", type=int, default=14)
p.add_argument("--per-match", type=int, default=45, help="at most this many hard frames of a match")
p.add_argument("--stop-after", type=int, default=-1, help="do this many matches, then stop (run again for the rest)")
p.add_argument("--skip", nargs="*", default=[])
p.add_argument("--out", default=str(config.DATA_DIR / "datasets" / "robots_hidden"))
p = sub.add_parser("sim")
p.add_argument("sims", nargs="+")
p.add_argument("--every", type=int, default=45)
p.add_argument("--out", default=str(config.DATA_DIR / "datasets" / "robots_hidden_sim"))
if __name__ == "__main__":
    args = ap.parse_args()
    (real if args.kind == "real" else sim)(args)
