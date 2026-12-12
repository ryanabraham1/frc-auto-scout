"""Run the whole 2026 scouter on a sim REBUILT match rendered through 2026cc's cameras (scripts/sim/simcap.mjs) and grade
it against what the sim itself recorded: where every robot was and how much FUEL each robot scored.
usage (cwd = a checkout, AUTOSCOUT_DATA and TBA_API_KEY set): python scripts/sim/match2026.py SIM_DIR OUT_DIR [--grade-only]
SIM_DIR comes from scripts/sim/simcap.mjs; its name must end in two digits (they become the fake match number qm9NN)."""
import sys, json, dataclasses, collections, numpy as np
from pathlib import Path
d, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
truth = json.loads((d / "truth.json").read_text()); fps = truth["fps"]; frames = truth["frames"]; final = truth["final"]
EVENT = "2026cc"; KEY = f"2026cc_qm9{d.name[-2:]}"  # a match number the event never had
from autoscout import pipeline, progress, overlay, games
from autoscout.field import Calibration
from autoscout.paths import match_paths
from autoscout.vision import appearance, camera3d as c3
appearance.BANK_DIR = out / "appearance"  # an empty bank: nothing learnt from the sim reaches the real one
pipeline.RESULTS_DIR = out / "results"; progress.DIR = out / "progress"
pipeline.RESULTS_DIR.mkdir(exist_ok=True)
plugin = games.get(2026); fm = plugin.field

# ---- what the sim recorded --------------------------------------------------------------------
r0 = frames[0]["robots"]; team_of = {r["id"]: r["team"] for r in r0}; id_of = {t: i for i, t in team_of.items()}
teams = {a: [r["team"] for r in sorted((r for r in r0 if r["alliance"] == a), key=lambda r: r["station"])] for a in ("red", "blue")}
live = [f for f in frames if f["clock"]["started"] and not f["clock"]["finished"]]
auto = [f["t"] for f in live if f["clock"]["mode"] == "auto"]; tele = [f["t"] for f in live if f["clock"]["mode"] == "teleop"]
clock = overlay.MatchClock(auto_len=int(round(auto[-1] - auto[0])), teleop_len=int(round(tele[-1] - tele[0])), auto_end_vt=auto[-1], teleop_end_vt=tele[-1])
print("teams", teams, "| auto", clock.auto_len, "s to", round(clock.auto_end_vt, 1), "| teleop", clock.teleop_len, "s to", round(clock.teleop_end_vt, 1))

PER = ("auto", "transition", "shift1", "shift2", "shift3", "shift4", "endgame")
fuel = lambda f, a: f["points"][a].get("fuelAuto", 0) + f["points"][a].get("fuelTeleop", 0)
hub = {a: collections.Counter() for a in ("red", "blue")}
prev = {a: 0 for a in hub}
for f in frames:
    p = f.get("period") or "auto"
    for a in hub:
        n = fuel(f, a); hub[a][p if p in PER else ("endgame" if f["clock"]["mode"] == "teleop" else "auto")] += n - prev[a]; prev[a] = n
def pts(tm, cat): return final["robots"].get(str(id_of[tm]), {}).get("points", {}).get(cat, 0)
bd = {}
for a in ("red", "blue"):
    hs = {f"{p}Count": int(hub[a][p]) for p in PER}
    hs["teleopCount"] = sum(hs[f"{p}Count"] for p in PER[1:]); hs["totalCount"] = hs["teleopCount"] + hs["autoCount"]
    b = {"hubScore": hs}
    for st, tm in enumerate(teams[a], 1):
        b[f"autoTowerRobot{st}"] = "Level1" if pts(tm, "towerAuto") else "None"
        b[f"endGameTowerRobot{st}"] = {10: "Level1", 20: "Level2", 30: "Level3"}.get(pts(tm, "towerTeleop"), "None")
    bd[a] = b
    print(a, "FMS-style hub counts", hs, "| sim per-robot fuel sum", sum(pts(t, "fuelAuto") + pts(t, "fuelTeleop") for t in teams[a]))
M = {"key": KEY, "event_key": EVENT, "comp_level": "qm", "match_number": int(KEY.split("qm")[1]), "set_number": 1, "videos": [], "score_breakdown": bd,
     "alliances": {a: {"team_keys": [f"frc{t}" for t in teams[a]], "score": frames[-1]["score"][a]} for a in ("red", "blue")}}
class SimTBA:  # the official record of a match that only happened in the sim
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
tl = overlay.ScoreTimeline(samples=samples, clock=clock, blue=np.array([s.blue for s in samples], float), red=np.array([s.red for s in samples], float))
overlay.read_timeline = lambda *a, **k: tl
overlay.shown_qual = lambda *a, **k: None
pipeline.reference_frame = lambda cal: None  # the sim is drawn through the event's solved camera: nothing to align
_load = Calibration.load
def sim_cal(event):
    cal = _load(event); cam = c3.load_event_camera(event)
    px = {n: tuple(float(v) for v in cam.project(np.array([(*fm.landmarks[n], 0.0)]))[0]) for n in cal.points if n in fm.landmarks}
    return dataclasses.replace(cal, points={**cal.points, **px}, reference=None)
Calibration.load = staticmethod(sim_cal)

res_path = pipeline.RESULTS_DIR / f"{KEY}.json"
if "--grade-only" not in sys.argv:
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
grid = [f["t"] for f in live[::max(1, round(fps / 10))]]
tot = collections.Counter()
for a in ("red", "blue"):
    for tm in teams[a]:
        for t in grid:
            robots = state(t)["robots"]; me = next(q for q in robots if q["team"] == tm)
            row = rows[tm].get(int(round(t * 10)))
            if row is None: tot["missing"] += 1; continue
            if np.hypot(row[1] - me["x"], row[2] - me["y"]) <= NEAR: tot["right"] += 1
            elif any(np.hypot(row[1] - o["x"], row[2] - o["y"]) <= NEAR for o in robots if o is not me): tot["other"] += 1
            else: tot["off"] += 1
n = 6 * len(grid)
print("TRACKING: right robot %.0f%% | on another robot %.0f%% | off %.0f%% | not tracked %.0f%%" % tuple(100 * tot[k] / n for k in ("right", "other", "off", "missing")))

# ---- grade: who scored what -----------------------------------------------------------------------
G = {"match": KEY, "sim": d.name, "tracking": {k: tot[k] / n for k in ("right", "other", "off", "missing")}, "robots": [], "phases": {}}
for ph, cat in (("auto", "fuelAuto"), ("teleop", "fuelTeleop")):
    err = eq = off = 0.0
    for a in ("red", "blue"):
        want = {tm: pts(tm, cat) for tm in teams[a]}; n_a = sum(want.values()); off += n_a
        for tm in teams[a]:
            got = r["teams"][str(tm)][f"fuel_scored_{ph}"]
            err += abs(got - want[tm]); eq += abs(n_a / 3 - want[tm])
            G["robots"].append({"alliance": a, "team": tm, "phase": ph, "sim": want[tm], "ours": got})
    G["phases"][ph] = {"official": off, "right": 1 - err / (2 * max(off, 1)), "equal_right": 1 - eq / (2 * max(off, 1)), "mae": err / 6, "equal_mae": eq / 6}
for a in ("red", "blue"):
    for tm in teams[a]:
        g = r["teams"][str(tm)]
        print(f"{a} {tm}: FUEL auto sim {pts(tm, 'fuelAuto'):3d} ours {g['fuel_scored_auto']:3d} | teleop sim {pts(tm, 'fuelTeleop'):3d} ours {g['fuel_scored_teleop']:3d}"
              f" | tower sim {pts(tm, 'towerAuto') + pts(tm, 'towerTeleop')} ours {g.get('tower_points')}")
for ph, x in G["phases"].items():
    print(f"CREDIT {ph}: {x['official']:.0f} FUEL, {x['right']:.1%} to the robot that scored it (equal split {x['equal_right']:.1%}) | robot MAE {x['mae']:.1f} (equal {x['equal_mae']:.1f})")
(out / f"grade_{d.name}.json").write_text(json.dumps(G, indent=1))
