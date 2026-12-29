"""Score FUEL flights against a simulated match whose every ball is known.

A found flight and a true launch are the same one when the found picture path runs along the true ball: its points lie
within NEAR px of where that ball was in the same frames, on average, over most of their length, while the ball was on
its way from the robot to the HUB or the carpet. One found flight pairs with one true launch.

    truth folder: <match>.json + <match>.npz  (see `prepare`; made from a published simulated match's truth.json)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

NEAR = 9.0  # px on a 1920 wide picture (a ball is 10-20 px across): balls of a stream fly 15-40 px apart
SLOTS = ["R1", "R2", "R3", "B1", "B2", "B3"]
STATES = ["flight", "in_hub", "outside", "chute", "hand", "lift", "floor"]
OURS = {s: ("red" if s[0] == "R" else "blue") + str(int(s[1]) - 1) for s in SLOTS}  # our slot names


def prepare(match: str, source: Path, folder: Path) -> None:
    """truth.json (150 MB) -> what is needed here."""
    d = json.loads(Path(source).read_text())
    F = d["frames"]
    n = len(F)
    rob, box = np.full((n, 6, 4), np.nan, np.float32), np.full((n, 6, 4), np.nan, np.float32)
    amo, vis, B = box.copy(), np.zeros((n, 6), np.float32), []
    for i, f in enumerate(F):
        for r in f["robots"]:
            s = SLOTS.index(r["slot"])
            rob[i, s] = r["x"], r["y"], r["yaw"], r.get("z", 0)
            if r.get("box_visible"):
                box[i, s] = r["box_visible"]
            if r.get("box_amodal"):
                amo[i, s] = r["box_amodal"]
            vis[i, s] = r.get("visible_box_ratio") or 0
        for b in f["flight_balls"]:
            B.append((i, b["flight"], STATES.index(b["state"]), *b["xyz"], *(b.get("uv") or [np.nan] * 2)))
    c = d["camera"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{match}.json").write_text(json.dumps(dict(
        match=match, fps=d["fps"], n=n, camera={k: c[k] for k in ("fx", "fy", "cx", "cy", "k", "rvec", "tvec")},
        teams=d["teams"], source_first=F[0]["source_frame"], launches=d["launches"], score_events=d["score_events"],
        scoring={k: d["scoring"][k] for k in ("robots", "alliances", "human_players") if k in d["scoring"]})))
    np.savez_compressed(folder / f"{match}.npz", robots=rob, box=box, amodal=amo, vis=vis, balls=np.array(B, np.float32))


class Truth:
    def __init__(self, match: str, folder: Path):
        d = json.loads((Path(folder) / f"{match}.json").read_text())
        z = np.load(Path(folder) / f"{match}.npz")
        self.match, self.fps, self.n, self.teams, self.scoring = match, d["fps"], d["n"], d["teams"], d["scoring"]
        self.camera, self.first = d["camera"], d["source_first"]
        self.robots, self.box, self.amodal, self.vis, self.balls = (z[k] for k in ("robots", "box", "amodal", "vis", "balls"))
        self.launches = []
        at = defaultdict(list)
        for i, f in enumerate(self.balls[:, 1].astype(int)):
            at[f].append(i)
        for q in d["launches"]:
            k = q["launch_frame"] - self.first
            if not 0 <= k < self.n - 3:
                continue
            p = self.balls[at.get(q["flight"], [])]
            # the arc itself: from the launch to where it comes down (a little past, for a flight judged a bit long)
            p = p[(p[:, 0] >= k) & (p[:, 0] <= k + q["flight_time_s"] * self.fps + 2) & (p[:, 2] < 2)]
            if len(p) < 4:
                continue
            hub = None
            if q["outcome"] == "scored":
                hub = q["alliance"]
            self.launches.append(dict(frame=k, slot=q["slot"], human=bool(q["human_player"]), kind=q["kind"], outcome=q["outcome"], hub=hub,
                                      xyz=np.array(q["release_xyz"], float), v=np.array(q["velocity_xyz_mps"], float),
                                      f=p[:, 0].astype(int), xyzs=p[:, 3:6].astype(float), uv=p[:, 6:8].astype(float),
                                      land=p[-1, 3:5].astype(float), flight=q["flight"]))

    def cam(self, size=(1920, 1080)):
        from autoscout.vision.camera3d import Camera

        c = self.camera
        return Camera(f=c["fx"], cx=c["cx"], cy=c["cy"], k1=0.0, rvec=np.array(c["rvec"], float), tvec=np.array(c["tvec"], float),
                      size=size, fish=tuple(c["k"]), aspect=c["fy"] / c["fx"], n_points=999)


def pair(truth: Truth, found: list[dict], near: float = NEAR) -> list[tuple[int, int]]:
    """found: [{f: frames, uv: (n, 2) px, ...}] -> [(index in found, index in truth.launches)]"""
    by = defaultdict(list)  # frame -> [(launch, x, y)]
    for j, q in enumerate(truth.launches):
        for f, (x, y) in zip(q["f"], q["uv"]):
            by[f].append((j, x, y))
    by = {f: np.array(v) for f, v in by.items()}
    cost = {}
    for i, q in enumerate(found):
        d, n = defaultdict(float), Counter()
        for f, (x, y) in zip(q["f"], q["uv"]):
            T = by.get(int(f))
            if T is None:
                continue
            e = np.hypot(T[:, 1] - x, T[:, 2] - y)
            for j in np.nonzero(e < 4 * near)[0]:
                d[int(T[j, 0])] += min(e[j], 2 * near)
                n[int(T[j, 0])] += 1
        for j in n:
            if n[j] >= max(3, 0.6 * len(q["f"])) and d[j] / n[j] < near:
                cost[i, j] = d[j] / n[j] - 0.02 * n[j]
    if not cost:
        return []
    I, J = sorted({i for i, _ in cost}), sorted({j for _, j in cost})
    C = np.full((len(I), len(J)), 1e4)
    ii, jj = {v: k for k, v in enumerate(I)}, {v: k for k, v in enumerate(J)}
    for (i, j), c in cost.items():
        C[ii[i], jj[j]] = c
    return [(I[a], J[b]) for a, b in zip(*linear_sum_assignment(C)) if C[a, b] < 1e3]


def score(truth: Truth, found: list[dict], near: float = NEAR) -> dict:
    """found: [{f, uv, slot ('R1' / None), xy (launch point, m, or None), hub ('red' / 'blue' / None), n (balls), human}]"""
    pairs = pair(truth, found, near)
    of = {j: i for i, j in pairs}
    robots = [j for j, q in enumerate(truth.launches) if not q["human"]]
    got = [(truth.launches[j], found[of[j]]) for j in robots if j in of]
    right = [(q, r) for q, r in got if r["slot"] == q["slot"]]
    start = [float(np.hypot(*(np.asarray(r["xy"][:2], float) - q["xyz"][:2]))) for q, r in got if r.get("xy") is not None]
    hub = [(q, r) for q, r in got]
    used = {i for i, _ in pairs}
    false = [r for i, r in enumerate(found) if i not in used]
    err_s, err_g, tot_t, tot_f = {}, {}, 0, 0
    for s in SLOTS:
        t = sum(1 for j in robots if truth.launches[j]["slot"] == s)
        f = sum(r.get("n", 1) for r in found if r["slot"] == s)
        tg = sum(1 for j in robots if truth.launches[j]["slot"] == s and truth.launches[j]["hub"])
        fg = sum(r.get("n", 1) for r in found if r["slot"] == s and r.get("hub"))
        err_s[s], err_g[s] = f - t, fg - tg
        tot_t, tot_f = tot_t + t, tot_f + f
    nr = max(len(robots), 1)
    return dict(match=truth.match, launches=len(robots), found=len(got) / nr, right=len(right) / nr,
                wrong=sum(1 for q, r in got if r["slot"] and r["slot"] != q["slot"]) / nr,
                nobody=sum(1 for q, r in got if not r["slot"]) / nr,
                start=float(np.median(start)) if start else float("nan"), start90=float(np.percentile(start, 90)) if start else float("nan"),
                started=len(start) / nr, hub=float(np.mean([q["hub"] == r.get("hub") for q, r in hub])) if hub else float("nan"),
                false=len(false), false_given=sum(1 for r in false if r["slot"]), total=tot_f / max(tot_t, 1) - 1,
                shots_off=float(np.mean(np.abs(list(err_s.values())))), goals_off=float(np.mean(np.abs(list(err_g.values())))),
                err_s=err_s, err_g=err_g, pairs=pairs)


HEAD = f"{'match':16s} launch  found right wrong  none | start m 50% 90%  has | hub ok | false (given) total | off per robot: shots goals"


def line(r: dict) -> str:
    return (f"{r['match']:16s} {r['launches']:5d}  {r['found']:5.1%} {r['right']:5.1%} {r['wrong']:5.1%} {r['nobody']:5.1%} | {r['start']:6.2f} {r['start90']:6.2f} {r['started']:5.0%}"
            f" | {r['hub']:5.1%} | {r['false']:5d} {r['false_given']:5d} {r['total']:+6.1%} | {r['shots_off']:6.1f} {r['goals_off']:6.1f}")


def mean(rs: list[dict]) -> str:
    q = {k: float(np.nanmean([r[k] for r in rs])) for k in rs[0] if isinstance(rs[0][k], (int, float))}
    return line({**q, "match": "mean", "launches": int(q["launches"]), "false": int(q["false"]), "false_given": int(q["false_given"])})
