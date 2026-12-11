"""Cameras of a real event's broadcast, in the form scripts/sim/simdata.mjs renders the sim through.

usage: python scripts/sim/cameras.py EVENT OUT.json [NEAR_M]
The wide shot's near plane starts just before the field, so the stands on the camera's side are not drawn
in front of it."""
import sys, json, numpy as np
from autoscout.field import Calibration
from autoscout.vision import camera3d as c3
event, out = sys.argv[1:3]
cal = Calibration.load(event); spec = json.loads(c3.event_camera_path(event).read_text())
def view(name, cam, region, near=None):
    v = {"name": name, "region": [int(q) for q in region], "f": float(cam.f), "cx": float(cam.cx), "cy": float(cam.cy),
         "R": np.asarray(cam.R, float).tolist(), "C": np.asarray(cam.centre, float).tolist()}
    if near: v["near"] = near
    return v
wide = c3.load_event_camera(event); x0, y0, x1, y1 = spec["wide"]["region"]
C = np.asarray(wide.centre, float)
L, W = 16.541, 8.069  # the field, metres
gap = float(np.hypot(max(0.0, -C[0], C[0] - L), max(0.0, -C[1], C[1] - W)))  # camera to the field's edge, in plan
near = float(sys.argv[3]) if len(sys.argv) > 3 else max(0.3, gap - 2.0)
views = [view("wide", wide, (x0, y0, x1, max(y1, 645)), near=near)]
if cal.year == 2025:
    from autoscout.vision import reef3d
    for a, reg in (("blue", (0, 645, 960, 1015)), ("red", (960, 645, 1920, 1015))):
        cam = reef3d.views(event, a).get("cam")
        if cam is not None: views.append(view(f"{a}_reef", cam, reg))
else:
    for n, (ax, ay, aw, ah) in cal.aux_views.items():
        if n in spec: views.append(view(n, c3.Camera.from_dict(spec[n]["camera"]), (ax, ay, ax + aw, ay + ah)))
json.dump({"event": event, "wide_view": [int(q) for q in cal.view], "views": views, "frame": list(cal.frame_size)}, open(out, "w"))
for v in views: print(v["name"], v["region"], "f", round(v["f"]), "at", np.round(v["C"], 2).tolist())
