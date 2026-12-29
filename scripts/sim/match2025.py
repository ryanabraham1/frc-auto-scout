"""Run the whole 2025 scouter on a sim match rendered like the 2025casj broadcast (scripts/sim/simcap.mjs) and grade it
against what the sim itself recorded: where every robot was, and which robot placed each CORAL.
usage (cwd = a checkout, AUTOSCOUT_DATA and TBA_API_KEY set): python scripts/sim/match2025.py SIM_DIR OUT_DIR [--grade-only | --reanalyze | --relabel]
SIM_DIR comes from scripts/sim/simcap.mjs; its name must end in two digits (they become the fake match number qm9NN).
SIM_EVENT=<event> grades a broadcast-studio render (scripts/sim/broadcastcap.mjs) under that event's own calibration,
made from the picture by scripts/sim/calibrate2025.py; by default the sim was drawn through 2025casj's solved cameras."""
import os, sys, json, dataclasses, collections, numpy as np
from pathlib import Path
d, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
truth = json.loads((d / "truth.json").read_text()); fps = truth["fps"]; frames = truth["frames"]; final = truth["final"]
EVENT = os.environ.get("SIM_EVENT", "2025casj")
KEY = f"{EVENT}_qm9{d.name[-2:]}"  # a match number the event never had
DRAWN_THROUGH_EVENT = EVENT == "2025casj"  # simcap.mjs drew the sim through this event's solved cameras
from autoscout import pipeline, progress, overlay, games
from autoscout.field import Calibration
from autoscout.paths import match_paths
from autoscout.vision import appearance, camera3d as c3, reef3d
appearance.BANK_DIR = out / "appearance"  # an empty bank: nothing learnt from the sim reaches the real one
pipeline.RESULTS_DIR = out / "results"; progress.DIR = out / "progress"
pipeline.RESULTS_DIR.mkdir(exist_ok=True)
plugin = games.get(2025); fm = plugin.field

# ---- what the sim recorded --------------------------------------------------------------------
r0 = frames[0]["robots"]; team_of = {r["id"]: r["team"] for r in r0}
teams = {a: [r["team"] for r in sorted((r for r in r0 if r["alliance"] == a), key=lambda r: r["station"])] for a in ("red", "blue")}
live = [f for f in frames if f["clock"]["started"] and not f["clock"]["finished"]]
auto = [f["t"] for f in live if f["clock"]["mode"] == "auto"]; tele = [f["t"] for f in live if f["clock"]["mode"] == "teleop"]
clock = overlay.MatchClock(auto_len=int(round(auto[-1] - auto[0])), teleop_len=int(round(tele[-1] - tele[0])), auto_end_vt=auto[-1], teleop_end_vt=tele[-1])
print("teams", teams, "| auto", clock.auto_len, "s to", round(clock.auto_end_vt, 1), "| teleop", clock.teleop_len, "s to", round(clock.teleop_end_vt, 1))
last, at_auto, first_seen = [], [], {}
for f in frames:
    if "placements" in f:
        last = f["placements"]
        for p in last: first_seen.setdefault(p["i"], f["t"])
    if f["t"] <= clock.auto_end_vt + 1e-6: at_auto = last
def letter(a, p):
    q = np.array([p["x"], p["y"], p["z"]])
    ds = {b: float(np.linalg.norm(np.mean(reef3d.coral_ends(a, b, f"L{p['level']}"), axis=0) - q)) for b in reef3d.LETTERS}
    b = min(ds, key=ds.get); return b, ds[b]
def reef_of(a, ps):
    rows = {row: {} for row in reef3d.ROWS.values()}; off = []
    for p in ps:
        if p["alliance"] == a and p["level"] > 1:
            b, dist = letter(a, p); off.append(dist); rows[reef3d.ROWS[f"L{p['level']}"]][f"node{b}"] = True
    return rows, off
def pts(rid, cat): return final["robots"].get(str(rid), {}).get("points", {}).get(cat, 0)
bd = {}; branch_off = []
for a in ("red", "blue"):
    ar, o1 = reef_of(a, at_auto); tr, o2 = reef_of(a, last); branch_off += o2
    l1_auto = sum(p["alliance"] == a and p["level"] == 1 for p in at_auto); l1 = sum(p["alliance"] == a and p["level"] == 1 for p in last)
    for rows, trough in ((ar, min(l1, l1_auto)), (tr, l1 - min(l1, l1_auto))):
        rows["trough"] = trough
        for lv, row in reef3d.ROWS.items(): rows[f"tba_{row}Count"] = len(rows[row])
    b = {"autoReef": ar, "teleopReef": tr, "netAlgaeCount": final["counters"][a].get("net", 0), "wallAlgaeCount": final["counters"][a].get("processor", 0)}
    for st, tm in enumerate(teams[a], 1):
        rid = next(i for i, t in team_of.items() if t == tm)
        P = np.array([[r["x"], r["y"]] for f in live if f["clock"]["mode"] == "auto" for r in f["robots"] if r["id"] == rid])
        b[f"autoLineRobot{st}"] = "Yes" if np.linalg.norm(P[-1] - P[0]) > 1.0 else "No"
        b[f"endGameRobot{st}"] = {12: "DeepCage", 6: "ShallowCage", 2: "Parked"}.get(pts(rid, "barge"), "None")
    bd[a] = b
print("coral the sim placed sits %.2f m (median) from the branch we name it; worst %.2f m" % (np.median(branch_off), max(branch_off)))
M = {"key": KEY, "event_key": EVENT, "comp_level": "qm", "match_number": int(KEY.split("qm")[1]), "set_number": 1, "videos": [], "score_breakdown": bd,
     "alliances": {a: {"team_keys": [f"frc{t}" for t in teams[a]], "score": frames[-1]["score"][a]} for a in ("red", "blue")}}
class SimTBA:  # the official record of a match that only happened in the sim; fictional teams have no other matches
    def match(self, key): return M
    def event_matches(self, event): return []

# the scoreboard a broadcast overlay would show, sampled as the overlay reader samples it
def state(t): return frames[min(len(frames) - 1, int(round(t * fps)))]
ts = np.arange(0.0, frames[-1]["t"], 0.5)
def timer(f):
    c = f["clock"]
    if not c["started"] or c["finished"]: return None
    return int(round((clock.auto_end_vt if c["mode"] == "auto" else clock.teleop_end_vt) - f["t"]))
samples = [overlay.ScoreSample(float(t), timer(state(t)), state(t)["score"]["blue"], state(t)["score"]["red"]) for t in ts]
algae = lambda f, a: round(f["points"][a].get("net", 0) / 4 + f["points"][a].get("processor", 0) / 6)
tl = overlay.ScoreTimeline(samples=samples, clock=clock, blue=np.array([s.blue for s in samples], float), red=np.array([s.red for s in samples], float),
                           counters={f"{a}_algae": np.array([algae(state(t), a) for t in ts], float) for a in ("red", "blue")})
overlay.read_timeline = lambda *a, **k: tl
overlay.shown_qual = lambda *a, **k: None
if DRAWN_THROUGH_EVENT:
    pipeline.reference_frame = lambda cal: None  # the sim is drawn through the event's solved camera: nothing to align
    _load = Calibration.load
    def sim_cal(event):
        cal = _load(event); cam = c3.load_event_camera(event)
        px = {n: tuple(float(v) for v in cam.project(np.array([(*fm.landmarks[n], 0.0)]))[0]) for n in cal.points if n in fm.landmarks}
        return dataclasses.replace(cal, points={**cal.points, **px}, reference=None)
    Calibration.load = staticmethod(sim_cal)

res_path = pipeline.RESULTS_DIR / f"{KEY}.json"
if "--relabel" in sys.argv:  # re-label the saved tracklets (labeller changes), then reanalyze: no video work
    pipeline.relabel(KEY, tba=SimTBA())
elif "--reanalyze" in sys.argv:  # after calibrate-cams / fit_reef_model: the event's second pass, no video work
    pipeline.reanalyze(KEY, tba=SimTBA())
elif "--grade-only" not in sys.argv:
    pipeline.process_match(KEY, pipeline.Options(log=True), tba=SimTBA(), video_path=str(d / "match.mp4"))
r = json.loads(res_path.read_text())

# ---- grade: tracking ---------------------------------------------------------------------------
NEAR = 1.2
tlid = r.get("identity_timeline") or {}
rows = collections.defaultdict(dict)
for slot, track in r["raw_tracks"].items():
    for row in track:
        if not row[3]: continue
        tm = next((tm for s, e, tm in tlid.get(slot, []) if s <= row[0] < e), r["identity"].get(slot))
        if tm is not None: rows[int(tm)][int(round(row[0] * 10))] = row
paths = match_paths(r) or {"robots": {}}
grid = [f["t"] for f in live[::max(1, round(fps / 10))]]
tot = collections.Counter(); errs = []
for a in ("red", "blue"):
    for tm in teams[a]:
        c = collections.Counter()
        for t in grid:
            robots = state(t)["robots"]; me = next(q for q in robots if q["team"] == tm)
            row = rows[tm].get(int(round(t * 10)))
            if row is None: c["missing"] += 1; continue
            dme = np.hypot(row[1] - me["x"], row[2] - me["y"])
            if dme <= NEAR: c["right"] += 1; errs.append(dme)
            elif any(np.hypot(row[1] - o["x"], row[2] - o["y"]) <= NEAR for o in robots if o is not me): c["other"] += 1
            else: c["off"] += 1
        n = len(grid); tot.update(c)
        print(f"{a} {tm}: right robot {c['right'] / n:.0%} | on another robot {c['other'] / n:.0%} | off {c['off'] / n:.0%} | not tracked {c['missing'] / n:.0%} | path seen {paths['robots'].get(f'frc{tm}', {}).get('seen')}")
n = 6 * len(grid)
print("TRACKING: right robot %.0f%% | on another robot %.0f%% | off %.0f%% | not tracked %.0f%% | position error median %.2f m, 90th pct %.2f m" % (
    100 * tot["right"] / n, 100 * tot["other"] / n, 100 * tot["off"] / n, 100 * tot["missing"] / n, np.median(errs) if errs else -1, np.percentile(errs, 90) if errs else -1))

# ---- grade: who scored what -----------------------------------------------------------------------
want = collections.defaultdict(collections.Counter)
for p in last:
    if p["by"] is not None: want[team_of[p["by"]]][f"L{p['level']}"] += 1
right = total = eq = 0
for a in ("red", "blue"):
    for lv in ("L1", "L2", "L3", "L4"):
        n_a = sum(want[tm][lv] for tm in teams[a]); total += n_a
        right += sum(min(want[tm][lv], r["teams"][str(tm)][f"coral_{lv}"]) for tm in teams[a])
        eq += sum(min(want[tm][lv], n_a / 3) for tm in teams[a])
    for tm in teams[a]:
        g = r["teams"][str(tm)]
        print(f"{a} {tm}: coral L1-L4 sim {[want[tm][l] for l in ('L1', 'L2', 'L3', 'L4')]} scouter {[g[f'coral_{l}'] for l in ('L1', 'L2', 'L3', 'L4')]}"
              f" | algae sim {final['robots'].get(str(next(i for i, t in team_of.items() if t == tm)), {}).get('counters', {}).get('algaeScored', 0)} scouter {g['algae_net'] + g['algae_processor']}")
# ALGAE: per robot and goal; None = nobody of that alliance (its human player threw it, or a robot of the other one)
algae_n = collections.Counter(); algae_right = collections.Counter(); id_alliance = {q["id"]: q["alliance"] for q in r0}
for a in ("red", "blue"):
    for goal in ("net", "processor"):
        real = collections.Counter(team_of[e["by"]] if e["by"] is not None and id_alliance[e["by"]] == a else None
                                   for e in final.get("scored", []) if (e["alliance"], e["category"]) == (a, goal))
        ours = collections.Counter({tm: r["teams"][str(tm)][f"algae_{goal}"] for tm in teams[a]})
        ours[None] = max(0, sum(real.values()) - sum(ours.values()))
        algae_n[goal] += sum(real.values()); algae_right[goal] += sum((real & ours).values())
        if real: print(f"{a} ALGAE {goal}: sim {dict(real)} scouter { {k: v for k, v in ours.items() if v} }")
for goal, n_g in algae_n.items(): print("ALGAE %s: %d of %d credited to who scored them" % (goal, algae_right[goal], n_g))
(out / f"grade_{d.name}.json").write_text(json.dumps({"match": KEY, "coral": total, "algae": {g: [algae_right[g], algae_n[g]] for g in algae_n}, "right": right / max(total, 1), "equal": eq / max(total, 1), "tracking": {k: tot[k] / n for k in ("right", "other", "off", "missing")}, "robots": [{"team": tm, "sim": [want[tm][l] for l in ("L1", "L2", "L3", "L4")], "ours": [r["teams"][str(tm)][f"coral_{l}"] for l in ("L1", "L2", "L3", "L4")]} for a in ("red", "blue") for tm in teams[a]]}, indent=1))
print("CREDIT: %d coral, %.0f%% credited to the robot that placed it (an equal three-way split would get %.0f%%)" % (total, 100 * right / max(total, 1), 100 * eq / max(total, 1)))

# ---- grade: the REEF read from the picture alone ---------------------------------------------------
side = pipeline.RESULTS_DIR / f"{KEY}_coral.json"
if side.exists():
    obs = json.loads(side.read_text()); hit = got_n = want_n = 0
    scan = pipeline.RESULTS_DIR / f"{KEY}_spots.json"; spots = json.loads(scan.read_text()) if scan.exists() else None
    for a in ("red", "blue"):
        cams = reef3d.views(EVENT, a)
        got = {(x["branch"], x["level"]) for x in reef3d.read_reef(obs, cams, a, spots, r["clock"]) if x["level"] != "L1"}
        real = {(k[4:], lv) for lv, row in reef3d.ROWS.items() for k in bd[a]["teleopReef"][row]}
        hit += len(got & real); got_n += len(got); want_n += len(real)
    print("REEF read from the picture alone: %d branches read, %d of the sim's %d filled branches found (recall %.0f%%, precision %.0f%%); coral boxes in %d frames" % (
        got_n, hit, want_n, 100 * hit / max(want_n, 1), 100 * hit / max(got_n, 1), sum(bool(b) for _, b in obs)))
