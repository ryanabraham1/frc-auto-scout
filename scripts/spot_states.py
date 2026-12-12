"""2025 REEF branch states, learnt from the official node maps (autoscout/vision/spot_state.py).

Every branch (A-L x L2-L4) of both REEFs is cut out of the wide shot and the alliance's REEF close-up where
a coral sitting on it would show. The official breakdown labels those patches at three moments of every
match: before AUTO (all empty), just after AUTO (autoReef) and just after the match (teleopReef). A small
CNN learns full/empty from them; `scan` runs it through every match so reef3d can time each official
branch by its own patches.

  python scripts/spot_states.py samples EVENT [MATCH ...]      labelled patches -> DATA_DIR/spot_states/EVENT/
  python scripts/spot_states.py train EVENT [--folds 3]        one model per fold of matches, and one on all
  python scripts/spot_states.py train EVENT --first N          learning curve: train on the first N matches only
  python scripts/spot_states.py scan EVENT [MATCH ...] [--all] full-probability of every branch through each match
                                                               -> RESULTS_DIR/<match>_spots.json (fold models
                                                               score the matches they did not train on)
"""
import argparse
import json
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, ".")
from autoscout import config  # noqa: E402
from autoscout.field import Calibration  # noqa: E402
from autoscout.pipeline import RESULTS_DIR, _scaled_views  # noqa: E402
from autoscout.tba import TBA  # noqa: E402
from autoscout.video import VIDEO_DIR, Video  # noqa: E402
from autoscout.vision import camera3d, reef3d  # noqa: E402
from autoscout.vision import spot_state as S  # noqa: E402
from autoscout.vision.aux_views import AuxViewNormalizer  # noqa: E402

VIEWS = ("wide", "cam")
LEVELS = ("L2", "L3", "L4")
HZ = 4.0
LABEL_DT = {"pre": (0.5, 1.5, 2.5), "auto": (0.8, 1.6, 2.4), "end": (1.5, 2.5, 3.5)}
MAX_COVER = 0.35  # training patches a robot covers more than this are left out


def out_dir(event):
    d = config.DATA_DIR / "spot_states" / event
    d.mkdir(parents=True, exist_ok=True)
    return d


def extra(view, level, alliance):
    e = np.zeros(7, np.float32)
    e[VIEWS.index(view)] = 1
    e[2 + LEVELS.index(level)] = 1
    e[5 + (alliance == "red")] = 1
    return e


class Match:
    """What it takes to cut a match's branch patches: video, normalised close-ups, solved cameras, robot boxes."""

    def __init__(self, key):
        self.key = key
        self.r = json.loads((RESULTS_DIR / f"{key}.json").read_text())
        self.event = self.r["event_key"]
        c = self.r["clock"]
        self.start, self.auto_end, self.end = c["auto_end_vt"] - c["auto_len"], c["auto_end_vt"], c["teleop_end_vt"]
        self.video = Video(str(VIDEO_DIR / f"{self.r['video']}.mp4"))
        base = Calibration.load(self.event)
        self.norm = AuxViewNormalizer(self.video.frame_at(c["teleop_end_vt"] - c["teleop_len"] + 20),
                                      _scaled_views(base, self.video) if base else None)
        wide = camera3d.load_event_camera(self.event)
        sp = config.DATA_DIR / "cam3d_shift" / f"{key}.json"
        shift = self.r.get("cam3d_shift") or (json.loads(sp.read_text()) if sp.exists() else None)
        if shift and shift[2]:
            wide = wide.shifted(shift[0], shift[1])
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
        self.E = np.stack([extra(v, lv, a) for a, b, lv, v, _ in self.spots])
        # robot boxes: wide shot from the tracks, close-up from the close-up detections
        self.wide_rows = [(row[0], row[4]) for tr in self.r["raw_tracks"].values() for row in tr if row[3] and len(row) > 4 and row[4]]
        self.wide_t = np.array([w[0] for w in self.wide_rows])
        self.aux = [(x[0], x[1], x[2:6]) for x in self.r.get("aux_boxes", [])]
        self.aux_t = np.array([x[0] for x in self.aux])

    def robots(self, t, view, alliance):
        if view == "wide":
            i = np.flatnonzero(np.abs(self.wide_t - t) < 0.12) if len(self.wide_t) else []
            return [self.wide_rows[k][1] for k in i]
        i = np.flatnonzero(np.abs(self.aux_t - t) < 0.25) if len(self.aux_t) else []
        return [self.aux[k][2] for k in i if self.aux[k][1] == f"{alliance}_reef"]

    def patches(self, frame, t):
        f = self.norm(frame)
        X = np.stack([S.crop(f, box) for *_, box in self.spots])
        cov = np.array([S.covered(box, self.robots(t, v, a)) for a, b, lv, v, box in self.spots], np.float32)
        return X, cov

    def labels(self):
        bd = TBA().match(self.key)["score_breakdown"]
        full = {}
        for a in ("red", "blue"):
            for lv in LEVELS:
                row = reef3d.ROWS[lv]
                for b in reef3d.LETTERS:
                    full[("auto", a, b, lv)] = bool(bd[a]["autoReef"][row].get(f"node{b}"))
                    full[("end", a, b, lv)] = bool(bd[a]["teleopReef"][row].get(f"node{b}"))
                    full[("pre", a, b, lv)] = False
        return full


def samples(keys, event):
    for key in keys:
        t0 = time.time()
        try:
            m = Match(key)
            full = m.labels()
        except Exception as e:  # one bad match must not stop the batch
            print(key, "skipped:", repr(e), flush=True)
            continue
        X, E, y, cov, info = [], [], [], [], []
        for moment, base in (("pre", m.start), ("auto", m.auto_end), ("end", m.end)):
            for dt in LABEL_DT[moment]:
                frame = m.video.frame_at(base + dt)
                if frame is None:
                    continue
                x, c = m.patches(frame, base + dt)
                X.append(x)
                E.append(m.E)
                cov.append(c)
                y.append([full[(moment, a, b, lv)] for a, b, lv, v, _ in m.spots])
                info += [(moment, a, b, lv, v) for a, b, lv, v, _ in m.spots]
        np.savez_compressed(out_dir(event) / f"{key}.npz", X=np.concatenate(X), E=np.concatenate(E),
                            y=np.concatenate(y).astype(np.uint8), cov=np.concatenate(cov), info=np.array(info))
        print(key, sum(len(x) for x in X), "patches", f"{time.time() - t0:.0f}s", flush=True)


def load(event, keys):
    X, E, y, cov, info, mk = [], [], [], [], [], []
    for k in keys:
        z = np.load(out_dir(event) / f"{k}.npz")
        X.append(z["X"]); E.append(z["E"]); y.append(z["y"]); cov.append(z["cov"]); info.append(z["info"]); mk += [k] * len(z["y"])
    return np.concatenate(X), np.concatenate(E), np.concatenate(y), np.concatenate(cov), np.concatenate(info), np.array(mk)


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def fit(X, E, y, cov):
    ok = cov <= MAX_COVER
    w = np.where(y == 1, 0.5 / max(y[ok].mean(), 1e-3), 0.5 / max(1 - y[ok].mean(), 1e-3)).astype(np.float32)
    return S.train(X[ok], E[ok], y[ok], w[ok], device=device())


def train(event, folds):
    import torch

    keys = sorted(p.stem for p in out_dir(event).glob(f"{event}_*.npz"))
    fold_of = {k: i % folds for i, k in enumerate(sorted(keys, key=lambda k: int(k.split("qm")[1])))}
    X, E, y, cov, info, mk = load(event, keys)
    print(len(keys), "matches,", len(y), "patches,", f"{y.mean():.1%} full,", f"{(cov > MAX_COVER).mean():.1%} covered by a robot")
    for f in range(folds):
        tr = np.array([fold_of[k] != f for k in mk])
        path = out_dir(event) / f"fold{f}.pt"
        if path.exists():  # trained already (a run cut short): only report it
            model = S.net(E.shape[1])
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model = model.to(device()).eval()
        else:
            model = fit(X[tr], E[tr], y[tr], cov[tr])
            torch.save(model.state_dict(), path)
        te = ~tr & (cov <= MAX_COVER)
        p = S.predict(model, X[te], E[te], device())
        print(f"fold {f}: held-out patch accuracy {((p > 0.5) == y[te]).mean():.1%} on {te.sum()} uncovered patches", flush=True)
        for v in VIEWS:
            for lv in LEVELS:
                s = (info[te][:, 4] == v) & (info[te][:, 3] == lv)
                if s.any():
                    print(f"    {v:4s} {lv}: {((p[s] > 0.5) == y[te][s]).mean():.1%} of {s.sum()}  (full {y[te][s].mean():.0%})")
    (out_dir(event) / "folds.json").write_text(json.dumps(fold_of))
    if not (out_dir(event) / "all.pt").exists():
        model = fit(X, E, y, cov)
        torch.save(model.state_dict(), out_dir(event) / "all.pt")


def train_first(event, n):
    """Learning curve: train on the event's first n matches only (what a new season has early on) and report
    held-out accuracy on every later match. Saved as first<n>.pt; scan it with --model first<n>."""
    import torch

    keys = sorted((p.stem for p in out_dir(event).glob(f"{event}_*.npz")), key=lambda k: int(k.split("qm")[1]))
    X, E, y, cov, info, mk = load(event, keys)
    tr = np.isin(mk, keys[:n])
    path = out_dir(event) / f"first{n}.pt"
    if path.exists():
        model = S.net(E.shape[1])
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model = model.to(device()).eval()
    else:
        model = fit(X[tr], E[tr], y[tr], cov[tr])
        torch.save(model.state_dict(), path)
    te = ~tr & (cov <= MAX_COVER)
    p = S.predict(model, X[te], E[te], device())
    print(f"first {n} matches ({tr.sum()} patches): held-out patch accuracy {((p > 0.5) == y[te]).mean():.1%} "
          f"on {te.sum()} patches of {len(keys) - n} later matches", flush=True)


def scan(event, keys, use_all=False, model_name=None, out_name="spots"):
    import torch

    d = out_dir(event)
    fold_of = json.loads((d / "folds.json").read_text())
    models = {}
    for key in keys:
        name = model_name or ("all" if use_all or key not in fold_of else f"fold{fold_of[key]}")
        if name not in models:
            m_ = S.net(7)
            m_.load_state_dict(torch.load(d / f"{name}.pt", map_location="cpu"))
            models[name] = m_.to(device()).eval()
        model = models[name]
        t0 = time.time()
        m = Match(key)
        times, P, C = [], [], []
        buf, bt = [], []

        def flush():
            X = np.concatenate([x for x, _ in buf])
            p = S.predict(model, X, np.concatenate([m.E] * len(buf)), device())
            P.extend(p.reshape(len(buf), -1))
            C.extend(c for _, c in buf)
            times.extend(bt)
            buf.clear(); bt.clear()

        for t, frame in m.video.iter_frames(m.start - 1.0, m.end + 4.0, step=max(1, round(m.video.fps / HZ))):
            buf.append(m.patches(frame, t))
            bt.append(t)
            if len(buf) == 32:
                flush()
        if buf:
            flush()
        P, C = np.array(P), np.array(C)
        out = {"model": name, "hz": HZ, "times": [round(t, 3) for t in times],
               "spots": [{"alliance": a, "branch": b, "level": lv, "view": v, "p": np.round(P[:, i], 3).tolist(),
                          "cover": np.round(C[:, i], 2).tolist()} for i, (a, b, lv, v, _) in enumerate(m.spots)]}
        (RESULTS_DIR / f"{key}_{out_name}.json").write_text(json.dumps(out))
        print(key, name, len(times), "frames", f"{time.time() - t0:.0f}s", flush=True)


def processed(event):
    return sorted((p.stem for p in RESULTS_DIR.glob(f"{event}_qm*.json") if p.stem.split("qm")[1].isdigit()),
                  key=lambda k: int(k.split("qm")[1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("samples", "train", "scan"))
    ap.add_argument("event")
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--all", action="store_true", help="scan: use the model trained on every match")
    ap.add_argument("--first", type=int, help="train: only the first N matches (learning curve), saved as firstN.pt")
    ap.add_argument("--model", help="scan: this model (e.g. first10) for every match")
    ap.add_argument("--out", default="spots", help="scan: write <match>_<OUT>.json (the pipeline reads _spots.json)")
    a = ap.parse_args()
    keys = a.matches or processed(a.event)
    if a.cmd == "samples":
        samples(keys, a.event)
    elif a.cmd == "train" and a.first:
        train_first(a.event, a.first)
    elif a.cmd == "train":
        train(a.event, a.folds)
    else:
        scan(a.event, keys, a.all, a.model, a.out)
