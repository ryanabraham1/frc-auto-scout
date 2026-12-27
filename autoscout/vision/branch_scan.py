"""Read occupancy of calibrated REEF branches in both broadcast views.

Reading the patches needs only the video and the solved cameras. How much of each a robot covers needs the
finished tracks. So the two are separate steps: a match is read while its robots are still being labelled
(`scan`), and covers are added after (`with_cover`)."""
import numpy as np

from . import reef3d, spot_state as S

VIEWS = ("wide", "cam")
LEVELS = ("L2", "L3", "L4")
HZ = 4.0


def extra(view, level, alliance):
    e = np.zeros(7, np.float32)
    e[VIEWS.index(view)] = 1
    e[2 + LEVELS.index(level)] = 1
    e[5 + (alliance == "red")] = 1
    return e


class BranchPatches:
    """What it takes to cut a match's branch patches: video, normalised close-ups, solved cameras, robot boxes."""

    def __init__(self, key, result, video, norm, wide):
        self.key = key
        self.r = result
        self.event = self.r["event_key"]
        c = self.r["clock"]
        self.start, self.auto_end, self.end = c["auto_end_vt"] - c["auto_len"], c["auto_end_vt"], c["teleop_end_vt"]
        self.video, self.norm = video, norm
        self.spots = []  # (alliance, branch, level, view, box)
        for a in ("red", "blue"):
            cams = {"wide": wide, "cam": reef3d.views(self.event, a).get("cam")}
            for level in LEVELS:
                for b in reef3d.LETTERS:
                    ends = reef3d.coral_ends(a, b, level)
                    for v in VIEWS:
                        if cams[v] is None:
                            continue
                        box = S.spot_box(cams[v], ends, reef3d.CORAL_RADIUS)
                        if reef3d.in_view(v, a, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2):
                            self.spots.append((a, b, level, v, box))
        self.E = np.array([extra(v, lv, a) for a, b, lv, v, _ in self.spots])
        self.robots_from(self.r["raw_tracks"], self.r.get("aux_boxes", []))

    def robots_from(self, tracks: dict, aux_boxes: list) -> None:
        """Robot boxes: wide shot from the tracks, close-up from the close-up detections."""
        self.wide_rows = [(row[0], row[4]) for tr in tracks.values() for row in tr if row[3] and len(row) > 4 and row[4]]
        self.wide_t = np.array([w[0] for w in self.wide_rows])
        self.aux = [(x[0], x[1], x[2:6]) for x in aux_boxes]
        self.aux_t = np.array([x[0] for x in self.aux])

    def robots(self, t, view, alliance):
        if view == "wide":
            i = np.flatnonzero(np.abs(self.wide_t - t) < 0.12) if len(self.wide_t) else []
            return [self.wide_rows[k][1] for k in i]
        i = np.flatnonzero(np.abs(self.aux_t - t) < 0.25) if len(self.aux_t) else []
        return [self.aux[k][2] for k in i if self.aux[k][1] == f"{alliance}_reef"]

    def crops(self, frame):
        f = self.norm(frame)
        return np.stack([S.crop(f, box) for *_, box in self.spots])

    def cover(self, t):
        boxes = {(v, a): self.robots(t, v, a) for v in VIEWS for a in ("red", "blue")}
        return np.array([S.covered(box, boxes[v, a]) for a, b, lv, v, box in self.spots], np.float32)

    def patches(self, frame, t):
        return self.crops(frame), self.cover(t)


def read_patches(m, model, device):
    """(times, [each spot's chance of holding a coral] per time), 32 frames of patches in memory at most."""
    times, P = [], []
    buf, bt = [], []

    def flush():
        X = np.concatenate(buf)
        p = S.predict(model, X, np.concatenate([m.E] * len(buf)), device)
        P.extend(p.reshape(len(buf), -1))
        times.extend(bt)
        buf.clear(); bt.clear()

    for t, frame in m.video.iter_frames(m.start - 1.0, m.end + 4.0, step=max(1, round(m.video.fps / HZ))):
        buf.append(m.crops(frame))
        bt.append(t)
        if len(buf) == 32:
            flush()
    if buf:
        flush()
    return times, P


def with_cover(m, name, times, P):
    """The scan as it is saved. m must know the match's robots by now (`robots_from`)."""
    if not times:
        return None
    P, C = np.array(P), np.array([m.cover(t) for t in times])
    return {"model": name, "hz": HZ, "times": [round(t, 3) for t in times],
           "spots": [{"alliance": a, "branch": b, "level": lv, "view": v, "p": np.round(P[:, i], 3).tolist(),
                      "cover": np.round(C[:, i], 2).tolist()} for i, (a, b, lv, v, _) in enumerate(m.spots)]}


def scan_patches(m, model, name, device):
    return with_cover(m, name, *read_patches(m, model, device))


def scan(clock: dict, event_key: str, key: str, cam3d, video, normalize, path):
    """A match's patches read, for `finish` once its robots are known. None: no branch is in view."""
    import torch

    from .. import config

    model = S.net(7)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    device = config.device()
    m = BranchPatches(key, {"clock": clock, "event_key": event_key, "raw_tracks": {}}, video, normalize, cam3d)
    return (m, path.stem, *read_patches(m, model.to(device).eval(), device)) if m.spots else None


def finish(scanned, tracks: dict, aux_boxes: list):
    if scanned is None:
        return None
    scanned[0].robots_from(tracks, aux_boxes)
    return with_cover(*scanned)


def scan_match(ctx, video, normalize, path):
    """Run only on a fresh, calibrated match with an installed branch model."""
    scanned = scan(ctx.clock.to_dict(), ctx.match.event_key, ctx.match.key, ctx.cam3d, video, normalize, path)
    return finish(scanned, ctx.tracks, ctx.aux_boxes)
