"""Calibrate a sim broadcast (scripts/sim/broadcastcap.mjs) as a new real 2025 event is calibrated, from the
picture alone: the AprilTags that decode, plus the centres of tags too small to decode clicked by hand (as
for 2025casj, whose wide shot decoded two tags and needed four clicks). Nothing the sim knows about its
cameras is used; labels.jsonl (the studio's true tag corners) only grades the result afterwards.

usage: python scripts/sim/calibrate2025.py SIM_DIR EVENT [--click VIEW:ID:X,Y ...] [--split 648] [--write]
  VIEW is wide, blue or red; X,Y full-frame px of the tag's centre. Without --write it only reports.
Writes configs/events/EVENT.yaml (field view, landmarks, close-up panels and REEF regions), EVENT_ref.jpg,
EVENT_cam3d.json (wide shot and close-ups) and EVENT_reef_cams.json (the REEF close-ups as
vision/reef3d.py reads them). After the event's matches are processed, the real flow continues with
`autoscout calibrate-cams EVENT` and scripts/fit_reef_model.py (scripts/sim/event2025.sh runs all of it)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from autoscout import config
from autoscout.field import FieldModel
from autoscout.vision import camera3d as c3

ap = argparse.ArgumentParser()
ap.add_argument("sim")
ap.add_argument("event")
ap.add_argument("--click", action="append", default=[])
ap.add_argument("--split", type=int, default=648, help="first row of the close-up band (the divider)")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--tag-flip", action="store_true", help="the sim draws its tags upside down (corners decode 180 degrees "
                "round from the real field's); undo that. Never needed on real footage.")
ap.add_argument("--write", action="store_true")
a = ap.parse_args()
d = Path(a.sim)
YEAR = 2025
fm = FieldModel.load(YEAR)
tags, _ = c3.tag_layout(YEAR)

cap = cv2.VideoCapture(str(d / "match.mp4"))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
for i in np.linspace(n * 0.05, n * 0.95, a.frames).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    if ok:
        frames.append(f)
H, W = frames[0].shape[:2]
S = a.split
panels = {"wide": (0, 0, W, S - 4), "blue": (0, S, W // 2, H), "red": (W // 2, S, W, H)}
clicks = {}
for c in a.click:
    v, i, xy = c.split(":")
    clicks.setdefault(v, []).append((tags[int(i)][:3], [float(q) for q in xy.split(",")], int(i)))

cams = {}
for v, reg in panels.items():
    obs = c3.observe_tags(frames, reg)
    if a.tag_flip:
        obs = {i: np.roll(np.asarray(c), 2, axis=0) for i, c in obs.items()}
    extra = [(e[0], e[1]) for e in clicks.get(v, [])]
    x0, y0, x1, y1 = reg
    centre = ((x0 + x1) / 2, (y0 + y1) / 2) if v != "wide" else (W / 2, H / 2)
    # the wide shot is a crop of a 16:9 camera (its lens centre is the frame's centre row band); close-ups are
    # their own pictures, centred in their panels. REEF close-ups are read as pinhole cameras (reef3d.views).
    if v == "wide":
        cam = c3.solve_best(obs, (W, H), YEAR, extra=extra, centre=(W / 2, (y1) / 2))
    else:
        cam = c3.solve_from_tags(obs, (x1 - x0, y1 - y0), YEAR, extra=extra, fit_k1=False, centre=centre) if obs or extra else None
        if cam is None and len(extra) + 4 * len(obs) >= 6:  # one decoded tag plus clicks: solve directly
            ids = sorted(obs)
            obj = np.vstack([c3.tag_corners(YEAR, i) for i in ids] + [np.array([e[0] for e in extra])])
            img = np.vstack([np.asarray(obs[i], float) for i in ids] + [np.array([e[1] for e in extra])])
            cam = c3.solve(obj, img, (x1 - x0, y1 - y0), fit_k1=False, centre=centre)
            if cam is not None:
                cam.tags = ids
    print(f"{v}: decoded {sorted(obs)}, clicked {[e[2] for e in clicks.get(v, [])]}", end="")
    if cam is None:
        print(" -> not solved")
        continue
    print(f" -> rms {cam.rms:.2f} px over {cam.n_points} points, f {cam.f:.0f}, k1 {cam.k1:.3f}, at {np.round(cam.centre, 2).tolist()}")
    cams[v] = (cam, reg, obs)

# ---- grade against the studio's true tag corners (never used above) ----------------------------------------
lab = d / "labels.jsonl"
if lab.exists():
    rows = [json.loads(line) for line in lab.open()][:: max(1, n // 40)]
    vid = {"main": "wide", "blue": "blue", "red": "red"}
    for v, (cam, reg, _) in cams.items():
        errs = []
        for r in rows:
            for t in r["tags"]:
                if vid.get(t["view"]) != v or t["id"] not in tags:
                    continue
                truth = np.array(t["corners"], float)
                if not ((truth[:, 0] >= reg[0]) & (truth[:, 0] < reg[2]) & (truth[:, 1] >= reg[1]) & (truth[:, 1] < reg[3])).all():
                    continue
                # centres: the sim's tag squares are drawn at a different size and turn than the real field's
                errs.append(float(np.linalg.norm(cam.project([tags[t["id"]][:3]])[0] - truth.mean(0))))
        if errs:
            print(f"  {v}: true tag centres reproject {np.median(errs):.1f} px median, {np.percentile(errs, 90):.1f} px 90th pct ({len(errs)} tag sightings)")

if not a.write:
    sys.exit(0)
ev = a.event
wide = cams["wide"][0]
# field view: the rows of the wide shot the field spans
corners = np.array([[x, y, 0.0] for x in (0, fm.length) for y in (0, fm.width)])
pc = wide.project(corners)
top = int(max(0, pc[:, 1].min() - 60))
cal = {"event_key": ev, "year": YEAR, "view": [0, top, W, S - 4 - top], "frame_size": [W, H],
       "points": {k: [round(float(q), 1) for q in wide.project([[*fm.landmarks[k], 0.0]])[0]]
                  for k in ("blue_reef_center", "red_reef_center", "center_line_yW", "center_line_y0")},
       "reference": f"configs/events/{ev}_ref.jpg",
       "aux_views": {"blue_reef": [0, S, W // 2, H - S], "red_reef": [W // 2, S, W // 2, H - S]}}
# where each REEF sits in its close-up: the box around its base and branches, padded
watch = {}
for side in ("blue", "red"):
    if side in cams:
        cam = cams[side][0]
        cx, cy = fm.elements[f"{side}_reef"]["center"]
        ring = [[cx + 1.0 * np.cos(t), cy + 1.0 * np.sin(t), z] for t in np.linspace(0, 2 * np.pi, 24) for z in (0.0, 2.0)]
        p = cam.project(ring)
        x0, y0 = p.min(0) - 20
        x1, y1 = p.max(0) + 20
        lo, hi = (0, W // 2) if side == "blue" else (W // 2, W)
        watch[f"{side}_reef"] = [int(max(lo, x0)), int(max(S, y0)), int(min(hi, x1)), int(min(H, y1))]
cal["aux_watch"] = watch
evdir = config.EVENTS_DIR
cv2.imwrite(str(evdir / f"{ev}_ref.jpg"), frames[len(frames) // 2])
(evdir / f"{ev}.yaml").write_text(yaml.safe_dump(cal, sort_keys=False))
spec = {"wide": {"camera": wide.to_dict(), "from_match": d.name, "region": list(cams["wide"][1]),
                 "ref_tags": {str(i): np.round(c, 2).tolist() for i, c in cams["wide"][2].items()},
                 "clicks": {str(e[2]): e[1] for e in clicks.get("wide", [])}}}
reef = {"note": "solved from the sim broadcast's AprilTags (scripts/sim/calibrate2025.py)"}
for side in ("blue", "red"):
    if side not in cams:
        continue
    cam, reg, obs = cams[side]
    spec[f"{side}_reef"] = {"camera": cam.to_dict(), "from_match": d.name, "region": list(reg),
                            "ref_tags": {str(i): np.round(c, 2).tolist() for i, c in obs.items()}}
    reef[side] = {"f": cam.f, "size": [reg[2] - reg[0], reg[3] - reg[1]], "origin": [reg[0], reg[1]],
                  "rvec": np.ravel(cam.rvec).tolist(), "tvec": np.ravel(cam.tvec).tolist()}
c3.event_camera_path(ev).write_text(json.dumps(spec, indent=1))
(evdir / f"{ev}_reef_cams.json").write_text(json.dumps(reef, indent=1))
print("wrote", ev, "calibration:", cal["view"], cal["points"], watch)
