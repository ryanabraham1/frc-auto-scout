"""2025 REEFSCAPE.

The live overlay score says what was scored and when; the video says who. An alliance's score jumps
are decoded together so the actions add up to the official breakdown's counts per category
(decode_jumps): equal point values (teleop L3 = NET = 4, teleop L2 = LEAVE = 3) are told apart by
what the official counts still need and where the robots were. Each robot action is then credited
from coral seen appearing on the reef (which robot was at that spot), elevator lift, time at the
element and algae launches, one piece per robot at a time (assign_actions). The exact official
counts are split among robots by these credits. LEAVE and BARGE results are reported per station
in the breakdown, so they are exact per team.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .base import GamePlugin, MatchContext, add_station_evidence, slot_positions_between

AUTO_VALUES = {"L1": 3, "L2": 4, "L3": 6, "L4": 7, "net": 4, "processor": 6}
TELE_VALUES = {"L1": 2, "L2": 3, "L3": 4, "L4": 5, "net": 4, "processor": 6}
ENDGAME_PTS = {"DeepCage": 12, "ShallowCage": 6, "Parked": 2, "None": 0}
CATS = ["L1", "L2", "L3", "L4", "net", "processor"]
NON_ROBOT = {"foul_minor": 2, "foul_major": 6, "hp_net": 4}  # jumps no robot action explains
NEAR = {"reef": 1.1, "net": 1.0, "processor": 1.3}  # meters from element edge
LOOKBACK = 5.0  # s: scoring is often posted a few seconds after it happens
CREDIT_PRE, CREDIT_POST = 3.0, 1.5  # s around a post in which time at the element counts as credit
CAM_BOOST_AUTO = 3.0  # the same during AUTO
CAM_BOOST = 0.0  # per unit of reef close-up read confidence (off: hurt coral vs OPR; the close-up still feeds identity and decoding)
JOINT_CREDIT = True  # credit all of an alliance's actions together (one piece per robot at a time)
REFRACTORY = 2.0  # seconds, used as a soft preference for ambiguous assignments
REFRACTORY_COST = 1.0  # independent branch evidence and strong fast-cycle reads take priority below
AUTO_SHRINK = 0.0  # pseudo-share each robot gets in splitting AUTO coral before the video's shares
ELEM_TIME_W = 0.0  # weight of each robot's share of match time at the NET / PROCESSOR in algae credit
UNSEEN_W = 0.5  # NET credit for a robot not detected around the post (the NET side is a detection blind spot)
ALGAE_COUNTER = True  # use the overlay's per-alliance algae counter when the event has one
ALGAE_MISMATCH = 5.0  # decoding cost per algae action more/fewer than the counter moved at that jump
UNMATCHED_W = 0.0  # weight of a coral seen placed that no score jump explains (off: hurt vs OPR, 15 matches)
LEVEL_HEIGHTS = [("L4", 0.75), ("L3", 0.55), ("L2", 0.38), ("L1", -1.0)]  # placement height (0-1 of reef) -> level
REACH_PRE, REACH_POST = 3.0, 0.7  # s around a post in which a robot's reach counts
VISIT_MAX, VISIT_GAP = 4.0, 0.75  # s: how far a close-up lift is followed back along one visit, and the gap that ends it
REACH_MIN = 0.2  # box heights of lift (over the robot's usual reach) that start to count
REACH_BOOST = 1.0  # conservative weight: stronger reach weighting hurt on the pinned 35-match comparison
REACH_ADD = 0.3  # credit (seconds-at-the-reef equivalent) for a robot at the reef that lifted
LIFT_BOOST = 3.0  # coral credit multiplier per unit of elevator lift (box taller than usual) near the post
CONF_WEIGHT = True  # weigh each action's credit by how much the video says about it
CONF_REF = {"reef": 1.5, "net": 1.0, "processor": 1.0}  # evidence (s at the element / closeness) = full confidence
ALGAE_CREDIT = "near"  # "near": closeness + seen launches | "dwell": time at the element like coral
ALGAE_HOLD = True  # NET shooters from who was seen holding an algae up and let go of it beside the BARGE
HOLD_NET_NEAR = 3.0  # m from the BARGE's centre line, on the shooter's own side, a NET shot is released within
HOLD_NET_AT = 1.5  # m: shots are taken right at the BARGE; a release farther out costs this much more to pair...
HOLD_FAR_COST = 1.0  # ...per m (pairing costs are seconds off the usual post delay)
NET_LAUNCH_W = 0.5  # NET credit for an algae seen launched beside the BARGE...
NET_LAUNCH = "unpaired"  # ...unless its shot already decided a NET post | "all": counts such a shot twice
NET_LAUNCH_NEAR = (-0.5, 1.5)  # s from letting go of an algae to the first sighting of its flight
# Algae scored in an alliance's PROCESSOR goes to the other alliance's human player, who throws it into
# their own NET: those NET points are no robot's. On 20 casj matches the NET points scouts gave to no
# robot (37 of 70) matched the opponent's PROCESSOR count (35) almost alliance by alliance.
HP_NET = "all"  # "off" | "unreleased": only NET posts no robot was seen shooting | "all": any, weakest evidence first
HP_DELAY = 1.0  # s: a thrown algae posts at least this long after the PROCESSOR post that supplied it
RELEASE_NEAR = 1.5  # s from a robot letting go of an algae to that algae going into a goal
ALGAE_RADIUS = 0.205  # m (16 in ball)
NET_BOX = ((8.774 - .35, 0.2, 1.9), (8.774 + .35, 7.85, 2.8))  # where scored algae rest: a piece there is not held
# Each algae followed into its goal (vision/piece_paths.py). Boxes in field metres: where scored algae rest in
# each NET, the PROCESSOR openings, and where each human player stands (beside the PROCESSOR they are fed from).
ALGAE_PATHS = True
ALGAE_GOALS = {("red", "net"): ((8.55, 0.25, 1.95), (9.0, 3.9, 2.45)),
               ("blue", "net"): ((8.55, 4.15, 1.95), (9.0, 7.8, 2.45)),
               ("red", "processor"): ((11.3, 7.95, 0.25), (11.8, 8.7, 0.75)),
               ("blue", "processor"): ((5.75, -0.65, 0.25), (6.25, 0.1, 0.75))}
# ...and the floor in front of each, where a robot sends them from ((x0, y0), (x1, y1)). A NET: from either side
ALGAE_SPOTS = {("red", "net"): ((7.0, 0.15), (10.55, 4.0)), ("blue", "net"): ((7.0, 4.05), (10.55, 7.9)),
               ("red", "processor"): ((10.75, 7.2), (12.35, 8.2)), ("blue", "processor"): ((5.2, -0.15), (6.8, 0.85))}
ALGAE_STATIONS = {"red": ((6.6, -1.8, 0.2), (8.5, -0.4, 2.4)), "blue": ((9.05, 8.45, 0.2), (10.95, 9.9, 2.4))}
FED_WINDOW = (1.5, 2.5)  # s before / after (while it is still there) an algae shows up in the PROCESSOR in which
# the robot that brought it is closest
FED_LOST = 0.2  # closeness of a robot of the PROCESSOR's alliance that nobody sees just then
FED_OTHER = 0.5  # closeness of a robot of the other alliance counts this much: they rarely bring one
SENT_FIT = 3.0  # sightings with a robot / human player that one more piece radius off the goal outweighs
SENT_FULL = 8.0  # sightings that make sure whose algae it was
SENT_SHARPEN = 4.0  # power on the shares of robots that could each have sent it
SENT_LAG, SENT_LAG_COST = 2.5, 0.1  # s a score usually trails its algae, and the cost per s off that (a little
# more the farther off, so scores keep the order of their algae)
SENT_SURE = 2.0  # what being sure who sent an algae is worth
SENT_LATE = 25.0  # s a score may trail its algae (people tap them in)
COAST_MIN_SEEN = 3  # sightings in the seconds before a coast needed for it to count
STALE_S = 3.0  # s a coasting (unseen) position stays usable after a sighting (a robot lost behind a REEF is usually still there)
PLACE_MIN = 0.3  # a placement only credits robots near its spot (best robot's weight at least this)
CORAL_PLACED = True  # a detected coral on a branch, when one pairs with the action, decides the placement
CORAL_LEVEL_COST = 0.5  # pairing cost per level between a detected coral and its action (L2/L3 tips are close)
CAM_PLACE_W = 1.0  # weight of a reef close-up placement next to a wide-shot one
CAM_LIFT_FLOOR = 0.4  # close-up placement weight of a robot under the spot with its mechanism down
CAM_LIFT_FULL = 0.6  # close-up reach (box heights above the chassis) that counts as fully raised
CAM_AWAY_MAX = 0.05  # close-up placement weight below which a boxed robot was clearly elsewhere in that view
CAM_AWAY_FIT = 0.5  # how far "not the robot shown elsewhere" overrides other evidence for that coral
CAM_PLACE_PX = 40.0  # px: falloff of close-up placement credit with distance from a robot's box
PLACE_MIX = 0.7  # weight of "whose robot was over the spot where the coral appeared" in coral credit
PLACE_WINDOW = (-1.0, 4.5)  # s: a post comes this long after the coral was seen placed
PLACE_LAG = 1.0  # s: typical delay from placement to post
PLACE_PX = 25.0  # px: falloff of placement credit with horizontal distance from the robot's box
# Face credit (vision/reef_model.py): a wide-shot placement at a decoded level maps to the REEF face it went
# on, and the robot that placed it is the one in front of that face, by its angle around the REEF.
FACE_MODE = "mix"  # "off": robot box over the spot (_placement_credit) | "face": face only | "mix": average both
FACE_SIGMA = 30.0  # deg: spread of a scoring robot's angle around the REEF from its face's
FACE_REACH = 2.0  # m from the REEF edge within which a robot can be scoring
FACE_UNSEEN = 0.5  # weight of a coasting (not detected) position next to a seen one
LEVEL_PX_MAX = 4.0  # FACE_PX_REFs from every tip of a level beyond which a placement can't be that level
FACE_LEVEL_COST = 0.5  # pairing cost per FACE_PX of a placement's distance from its action's level tips
FACE_MIN = 0.2  # the best robot's weight below which the face says nothing (no robot in front of it)
DECODE = "joint"  # "joint": all jumps decoded together against official counts | "each": one at a time
# Node credit (vision/reef3d.py): the official breakdown names the branches an alliance filled; the CORAL
# detector and the 3D cameras say when each one got its coral; the robot whose centre is at that branch's
# scoring spot then placed it. Sharp where a robot is seen at the spot, silent where none is.
NODE_CREDIT = True
NODE_SIGMA = 0.45  # m: spread of a placing robot's centre (from its box) around the branch's scoring spot
NODE_PRE, NODE_POST = 2.0, 0.5  # s around the coral coming to rest in which the placing robot is at the spot
NODE_MIX = 0.95  # how far a robot seen right at the spot overrides the softer evidence
NODE_MIN_FIT = 0.02  # a resting coral must sit this well on a branch to count as that branch filling
NODE_GAP = (-1.5, 6.0)  # s from a coral coming to rest to its score posting, when the scorer keeps up
NODE_LAG_MAX, NODE_LAG_COST = 60.0, 0.03  # s a post may trail its coral at all, and the pairing cost per s beyond NODE_GAP
NODE_SCORE_LAG = 1.5  # s before a score at which its coral went on, when the coral itself wasn't timed
NODE_SPOT_GAIN = 4.0  # how much a robot at a branch's spot argues that this score filled that branch
NODE_UNSEEN_COST, NODE_LATE_COST, NODE_EARLY_COST = 4.0, 3.0, 6.0  # pairing a score with a branch not seen filling then
NODE_LOOKBACK = 4.0  # s further back to look for the robot at a branch when nobody stood there as its coral was seen (0: off)
NODE_SCORE_TRUST = 0.5  # weight of a pairing timed by the score rather than by the coral (a box cut off at the bottom maps too far back)
# A coral seen landing on a branch with no robot seen at its spot was placed by a robot out of sight
# (behind the REEF). Partners seen more than NODE_AWAY_M from the spot at that moment did not place it.
NODE_HIDDEN_MIX, NODE_AWAY_M, NODE_AWAY_W = 0.6, 1.5, 0.05
NET_LAG_MAX = 10.0  # s beyond PLACE_WINDOW a NET score may trail the shot seen flying
# L1: coral coming to rest in the trough of a REEF face, credited to the robot in front of that face.
TROUGH_CREDIT = True
TROUGH_TRUST = 0.8  # weight of a trough arrival next to a branch's (the trough has no single spot)
TROUGH_UNPAIRED = 0.0  # pairing cost of leaving an L1 score without a trough arrival
# A coral going onto a low branch is often also boxed as "came to rest in the trough" of that face. A trough
# arrival within this many s (before, after) of an official branch of the same face filling is that branch's
# coral, not an L1 (2025casj: L1 75.9% -> 77.6%; windows of 3-8 s measure the same).
TROUGH_NODE_S = (3.0, 3.0)
# A trough coral is often first boxed only once the robot that dropped it backs away, so nobody stands at the face
# "when the coral came to rest". Look back in these steps (s) for the last robot that stood there (2025casj: L1
# 77.6% -> 80.2%, held-out matches 74.2% -> 80.6%; looking back 9 s starts crediting the robot before).
TROUGH_PRE = (2.0, 4.0, 6.0)
# Before that, look at the faces on either side over this many s: a coral let go at a corner slides along the trough.
TROUGH_BESIDE = 2.0
# Which L1 score a trough arrival belongs to is only bookkeeping: people tap L1 in late and in bursts, so how late
# costs (per s: up to NODE_GAP, beyond it) next to nothing. The arrival itself says when and who.
# In AUTO leaving the line is worth 3 points like an L1, so an AUTO L1 is often read off the live score when robots
# left: a landing in AUTO takes one of AUTO's official L1 whenever that was read, for at most TROUGH_AUTO_COST. In
# TELEOP the same freedom let late false landings take scores that were read right (known scorers 69 -> 65 of 87).
TROUGH_LAG_COST = (0.5, NODE_LAG_COST)
TROUGH_AUTO_COST = 2.0
TROUGH_HABIT = 1.0  # L1 without a landing: landings a robot is taken to have before its own are counted (None: off)
TROUGH_UNSURE = 0.05  # least share such an L1 leaves a robot, whatever was seen when it was entered
# Robots the wide shot can't see at a branch (far side of the REEF) are placed from the REEF close-up
# instead: direction from where the box is in the picture, distance from how wide it is.
# Branch fill times from the branch-state classifier (vision/spot_state.py, scripts/spot_states.py): each official
# branch is timed by its own patches, not by detector boxes. "off": not used; "fill": only branches the
# boxes did not time; "replace": wherever the classifier saw it fill. Matches with no <match>_spots.json are not affected.
# On 2025casj (62 matches, each scanned by a fold model that never saw it): coral 89.0% -> 93.2%, L2-L4
# 91.2% -> 95.9%; on the 19 never-tuned matches 88.4% -> 94.6% (docs/2025_BENCHMARK.md).
SPOT_MODE = "replace"
# The two views of a branch time it differently on one branch in five (a coral behind it, a REEF light, an ALGAE
# taken away): the moment is chosen among every one either view or the detector's boxes saw, by how surely it was
# seen, whether a robot stood at the branch then, and (weakly, scores are tapped in late) when a score followed.
SPOT_ROBOT = 2.0  # a robot at the branch multiplies a moment's odds by up to e^SPOT_ROBOT
SPOT_ROBOT_T = (1.5, 0.75)  # s before and after the moment the robot may be there
SPOT_POST = 0.15  # per second a moment's score is late beyond NODE_GAP or early
SPOT_POST_MAX = 1.0  # and at most this
SPOT_BOX = (0.75, 0.6)  # s and trust of a resting coral box on the branch
SPOT_ANY_GAP = True  # a classifier-timed branch keeps its own time whichever score it pairs with
SPOT_EARLY_COST = 0.5  # pairing cost per s that a score posts before the classifier saw its branch fill

NODE_CAM = True
# A robot scoring on the far side of its REEF is hidden from the wide shot, so it has no box there; the
# tracker holds it where it vanished (behind the REEF) until it reappears. Those held rows say where it
# stood. Off, a coral placed on a far-side branch found nobody at its spot and went to a robot in view.
NODE_HIDDEN = True
NODE_SIGMA_HIDDEN = 0.6  # m: a held position is where the robot's foot was last seen, rougher than a box
NODE_HIDDEN_NEAR = 2.2  # m from the REEF's centre a held robot must be to count as behind it
NODE_SIGMA_CAM = 0.6  # m: a close-up position is rougher than a wide-shot one
NODE_ROBOT_WIDTH = 0.9  # m across a robot with bumpers, for distance from box width
NODE_CAM_MIN_PX = 60.0  # px: narrower close-up boxes are robots far behind the REEF or cut off by it
# Per-score credit comes out too timid: where a robot is seen at the branch the top-credited robot is
# right far more often than its share says (scripts/bench2025.py, plays with a known scorer), and every
# timid share leaks a fraction of a coral to partners who scored none. Shares are raised to this power
# and renormalized before the official counts are split (1 = as computed). Coral only: algae credit has
# no branch to stand at, and sharpening it measured no better.
CREDIT_SHARPEN = {"coral": 3.0, "algae": 1.0}
SHARE_MODE = "hybrid"  # "nearest" | "soft" | "dwell" | "hybrid" (dwell for coral, soft for algae): see _shares
SOFT_SCALE = 1.0  # m
DWELL_SLACK = 0.5  # m added to an element's reach when timing how long a robot stayed there
# Who an alliance's coral most likely came from also depends on how much each robot scores: video credit
# for one coral is soft, and a fast cycler's short REEF visits lose to a partner lingering there, so top
# scorers were credited well under their OPR every match (1323: 15.6 vs 25.3). Each team's coral OPR from
# the event's OTHER matches' official totals ((OPR + PRIOR_K) ** PRIOR_ALPHA, never this match) weighs
# the per-coral video likelihoods (assign_actions' prior).
# Off (0): attribution is vision only, so a team that gains a mechanism mid-event isn't argued out of it.
# The per-level official numbers are a tuning check instead (scripts/eval2025.py capability report).
PRIOR_ALPHA, PRIOR_K = 0.0, 3.0
# Per level, not total coral: a team's L4 weight comes from the L4s it scores (8793 at 2025casj: L1 OPR 9.3,
# L2-L4 ~0; a total-coral weight made it a likely L4 scorer). PRIOR_K is then scaled by the level's mean.
PRIOR_PER_LEVEL = True
PRIOR_MIN_MATCHES = 12  # other matches with official breakdowns needed before the prior is used


CORAL = ("L1", "L2", "L3", "L4")
LEVEL_Z_KEYS = CORAL
FACE_PX_REF = 22.0  # px (vision/reef_model.FACE_PX)
BARGE_TOKENS = {"park": 2, "shallow": 6, "deep": 12}
COUNT_SLACK = 2.0  # objective cost of each action the decoded jumps leave over/under an official count
FOUL_SLACK = 0.3  # per point of foul points not matched by decoded foul jumps (fouls often post late)
NOTHING = -4.0  # a jump explained by nothing (overlay misread)


def _normalized(w: dict, floor: float, strength: bool):
    """Shares from raw per-team fits; nothing if even the best fit is below `floor`. With `strength`,
    (shares, best fit clipped to 0..1)."""
    best = max(w.values(), default=0.0)
    tot = sum(w.values())
    shares = {tm: v / tot for tm, v in w.items() if v > 0} if best >= floor and tot > 0 else {}
    return (shares, float(min(best, 1.0)) if shares else 0.0) if strength else shares


def _decompose(points: int, allowed: dict[str, int]) -> list[list[str]]:
    """All multisets of actions (up to 3) whose values sum to `points`."""
    out = []
    names = list(allowed)
    for a in names:
        if allowed[a] == points:
            out.append([a])
        for b in names:
            if names.index(b) < names.index(a):
                continue
            if allowed[a] + allowed[b] == points:
                out.append([a, b])
            for c in names:
                if names.index(c) < names.index(b):
                    continue
                if allowed[a] + allowed[b] + allowed[c] == points:
                    out.append([a, b, c])
    return out


class Reefscape2025(GamePlugin):
    year = 2025
    prior: dict | None = None  # alliance -> {team: {cat: weight}}, set by an event-level pass
    # Spy Glass used to be ensembled for recall at the REEF; on 12 hand-marked 2025 frames (48 robots) our
    # own model with the field filters scores recall 75% / precision 90% vs the ensemble's 77% / 82%
    # (61% unfiltered), and every false box becomes a junk track
    detector_ensemble = False
    static_frac = 0.5
    launch_pieces = {"algae": ((78, 60, 80), (100, 255, 255))}
    hold_pieces = {"algae": ((78, 60, 80), (100, 255, 255), ALGAE_RADIUS)}  # vision/held_pieces.py
    measure_reach = True  # L2-L4 coral means lifting a mechanism: who reached up before a score
    aux_every = 0.25  # the reef close-ups see robots the wide shot loses behind the REEF: read and track them often
    watch_elements = ("blue_reef", "red_reef")  # coral placed on the reefs (vision/element_changes.py)
    metric_defs = [
        {"key": "coral_total", "label": "Coral", "group": "Coral"},
        {"key": "coral_L4", "label": "L4", "group": "Coral"},
        {"key": "coral_L3", "label": "L3", "group": "Coral"},
        {"key": "coral_L2", "label": "L2", "group": "Coral"},
        {"key": "coral_L1", "label": "L1", "group": "Coral"},
        {"key": "auto_coral", "label": "Auto coral", "group": "Auto"},
        {"key": "auto_leave", "label": "Leave", "group": "Auto"},
        {"key": "algae_net", "label": "Net algae", "group": "Algae"},
        {"key": "algae_processor", "label": "Processor algae", "group": "Algae"},
        {"key": "endgame", "label": "Barge", "group": "Endgame"},
        {"key": "pct_defense", "label": "% time on opp. side", "group": "Positioning"},
        {"key": "points_contributed", "label": "Points contributed", "group": "Summary"},
    ]

    def event_prior(self, match_key: str, matches: list) -> dict | None:
        """assign_actions' prior for one match: {alliance: {team: {coral level: weight}}} from coral OPR over
        the other `matches` (MatchInfo with official breakdowns); None if too few of them."""
        rows = [m for m in matches if m.key != match_key and m.breakdown]
        teams = sorted({t for m in rows for t in m.red + m.blue})
        mine = next((m for m in matches if m.key == match_key), None)
        if PRIOR_ALPHA <= 0 or len(rows) < PRIOR_MIN_MATCHES or mine is None:
            return None
        idx = {t: i for i, t in enumerate(teams)}
        groups = [(L,) for L in CORAL] if PRIOR_PER_LEVEL else [CORAL]
        A, b = np.zeros((2 * len(rows), len(teams))), np.zeros((2 * len(rows), len(groups)))
        for i, m in enumerate(rows):
            for j, a in enumerate(("red", "blue")):
                for t in m.teams(a):
                    A[2 * i + j, idx[t]] = 1
                c = self.official_counts(m.breakdown[a])
                b[2 * i + j] = [sum(c[ph][k] for ph in c for k in g) for g in groups]
        sol = np.linalg.lstsq(A, b, rcond=None)[0]  # (team, group)
        out = {a: {t: {} for t in mine.teams(a)} for a in ("red", "blue")}
        for gi, g in enumerate(groups):
            opr = dict(zip(teams, sol[:, gi]))
            mean = float(np.mean(list(opr.values())))
            k = PRIOR_K * (mean / float(np.mean(sol.sum(1))) if PRIOR_PER_LEVEL else 1.0)
            for a in out:
                for t in out[a]:
                    w = ((max(opr.get(t, mean), 0.0) + k) / (mean + k)) ** PRIOR_ALPHA
                    out[a][t].update({c: w for c in g})
        return out

    @staticmethod
    def _fresh(ctx: MatchContext, slot: str) -> list:
        """A slot's track rows whose position is worth something: seen, or coasted from a sighting less than
        STALE_S ago. A robot the camera hasn't seen for a while keeps its last position in the tracker,
        and that guess (often right next to a REEF where it was lost) must not earn it credit."""
        cache = ctx.__dict__.setdefault("_fresh_rows", {})
        tr = ctx.tracks.get(slot, [])
        if slot not in cache or cache[slot][0] != len(tr):
            out, seen = [], []  # seen: times of recent sightings
            for r in tr:
                if r[3]:
                    seen.append(r[0])
                    out.append(r)
                    continue
                while seen and r[0] - seen[0] > STALE_S + 2.0:
                    seen.pop(0)
                # coast only from a real stretch of sightings, not a one-frame blip (often a false box)
                if seen and r[0] - seen[-1] <= STALE_S and len(seen) >= COAST_MIN_SEEN:
                    out.append(r)
            cache[slot] = (len(tr), out)
        return cache[slot][1]

    def _elem_dists(self, ctx: MatchContext, slot: str, t0: float, t1: float, alliance: str, team=None):
        """Min distance of a slot to each of its alliance's scoring elements during [t0, t1]."""
        best = {"reef": 9e9, "net": 9e9, "processor": 9e9}
        tr = self._fresh(ctx, slot)
        for r in tr:
            if t0 <= r[0] <= t1 and (team is None or ctx.team_at(slot, r[0]) == team):
                p = (r[1], r[2])
                best["reef"] = min(best["reef"], self.field.dist_to_element(p, f"{alliance}_reef"))
                best["net"] = min(best["net"], self.field.dist_to_element(p, f"{alliance}_net_zone"))
                best["processor"] = min(best["processor"], self.field.dist_to_element(p, f"{alliance}_processor"))
        return best

    def _dwell(self, ctx: MatchContext, slot: str, t0: float, t1: float, alliance: str, team=None) -> dict[str, float]:
        """Seconds a slot spent within reach of each of its alliance's scoring elements in [t0, t1]."""
        out = {"reef": 0.0, "net": 0.0, "processor": 0.0}
        tr = self._fresh(ctx, slot)
        prev = None
        for r in tr:
            if not t0 <= r[0] <= t1:
                continue
            if team is not None and ctx.team_at(slot, r[0]) != team:
                prev = None
                continue
            dt = min(r[0] - prev, 0.5) if prev is not None else 0.1
            prev = r[0]
            p = (r[1], r[2])
            if self.field.dist_to_element(p, f"{alliance}_reef") < NEAR["reef"] + DWELL_SLACK:
                out["reef"] += dt
            # The reach around the NET zone must not cross the BARGE: nobody shoots from the far side of it.
            own_side = (p[0] < self.field.length / 2) == (self.field.elements[f"{alliance}_net_zone"]["center"][0] < self.field.length / 2)
            if own_side and self.field.dist_to_element(p, f"{alliance}_net_zone") < NEAR["net"] + DWELL_SLACK:
                out["net"] += dt
            if self.field.dist_to_element(p, f"{alliance}_processor") < NEAR["processor"] + DWELL_SLACK:
                out["processor"] += dt
        return out

    def official_counts(self, bd_a: dict) -> dict[str, dict[str, int]]:
        """Official per-category counts for one alliance, split auto/teleop."""
        ar, tr = bd_a["autoReef"], bd_a["teleopReef"]
        auto = {"L4": ar["tba_topRowCount"], "L3": ar["tba_midRowCount"], "L2": ar["tba_botRowCount"],
                "L1": ar["trough"], "net": 0, "processor": 0}
        tele = {"L4": max(tr["tba_topRowCount"] - ar["tba_topRowCount"], 0),
                "L3": max(tr["tba_midRowCount"] - ar["tba_midRowCount"], 0),
                "L2": max(tr["tba_botRowCount"] - ar["tba_botRowCount"], 0),
                "L1": tr["trough"],
                "net": bd_a.get("netAlgaeCount", 0), "processor": bd_a.get("wallAlgaeCount", 0)}
        return {"auto": auto, "teleop": tele}

    def analyze(self, ctx: MatchContext) -> dict:
        m = ctx.match
        bd = m.breakdown or {}
        teams = {a: m.teams(a) for a in ("red", "blue")}
        team_slot = {v: k for k, v in ctx.identity.items()}
        weights = {ph: defaultdict(lambda: defaultdict(float)) for ph in ("auto", "teleop")}
        events = []
        hp_net = {"red": 0, "blue": 0}
        if ctx.timeline is not None and ctx.clock is not None:
            for a in ("red", "blue"):
                if DECODE == "joint":
                    self._decode_alliance(ctx, a, teams[a], weights, events)
                    if a == "blue":
                        hp_net = self._human_player_net(ctx, events, weights)
                    continue
                for t, d in ctx.timeline.deltas(a):
                    phase, _ = ctx.match_time(t)
                    if phase == "pause":
                        phase = "auto"
                    if phase not in ("auto", "teleop"):
                        continue
                    vals = AUTO_VALUES if phase == "auto" else TELE_VALUES
                    extra = dict(NON_ROBOT)
                    if phase == "auto" or t - ctx.clock.auto_end_vt < 4:
                        extra["leave"] = 3
                    near, dwell = {}, {}
                    for team in teams[a]:
                        slot = ctx.slot_of(team, t)
                        if slot:
                            near[team] = self._elem_dists(ctx, slot, t - LOOKBACK, t, a)
                            dwell[team] = self._dwell(ctx, slot, t - LOOKBACK, t, a)
                        else:
                            near[team] = {"reef": 9e9, "net": 9e9, "processor": 9e9}
                            dwell[team] = {"reef": 0.0, "net": 0.0, "processor": 0.0}
                    # The reef close-up camera shows who is actually at the reef (the wide shot often
                    # has them hidden behind it): those teams are at the reef, others are not.
                    # Seen there = at the reef. Not seen proves nothing (bumper may face away from
                    # that camera), so unseen teams keep their wide-shot evidence.
                    seen = ctx.seen_in_view(f"{a}_reef", t - 3.5, t + 0.5)
                    for team, c in seen.items():
                        if team in near and c >= 0.5:
                            near[team]["reef"] = min(near[team]["reef"], 0.3)
                    ev = self._explain(d, vals, near, extra)
                    if ev is None:
                        events.append({"t": round(t, 2), "alliance": a, "phase": phase, "points": d, "kind": "unexplained"})
                        continue
                    for team, cat in ev:
                        for who, share in self._shares(near, team, cat, dwell).items():
                            weights[phase][who][cat] += share
                        events.append({"t": round(t, 2), "alliance": a, "phase": phase, "points": vals[cat],
                                       "team": team, "kind": cat})
        # Algae launches near the barge are direct evidence of NET shots.
        paired = [e["released"] for e in events if e["kind"] == "net" and "released" in e]
        for L in ctx.launches.get("algae", []):
            if not getattr(L, "rising", True):
                continue
            slot, _ = self.attribute_launch(ctx, L)
            if not slot:
                continue
            a, team = slot[:-1], ctx.team_at(slot, L.t0)
            r = ctx.robot_at(slot, L.t0)
            if r and self.field.dist_to_element(r[:2], f"{a}_net_zone") < NEAR["net"]:
                phase, _ = ctx.match_time(L.t0)
                phase = "auto" if phase in ("auto", "pause") else "teleop"
                if not self._shot_counted(L, team, paired):
                    weights[phase][team]["net"] += NET_LAUNCH_W
                events.append({"t": round(L.t0, 2), "alliance": a, "phase": phase, "team": team, "kind": "net_shot_seen"})

        # Time near each element (fallback weights) + defense time.
        near_time = defaultdict(lambda: defaultdict(float))
        opp_time = defaultdict(float)
        tot_time = defaultdict(float)
        for slot in ctx.tracks:
            tr = self._fresh(ctx, slot)
            a = slot[:-1]
            for i in range(1, len(tr)):
                team = ctx.team_at(slot, tr[i][0])
                dt = min(tr[i][0] - tr[i - 1][0], 0.5)
                phase, _ = ctx.match_time(tr[i][0])
                if phase not in ("auto", "teleop"):
                    continue
                p = (tr[i][1], tr[i][2])
                tot_time[team] += dt
                if self.field.dist_to_element(p, f"{a}_reef") < NEAR["reef"]:
                    near_time[team]["reef"] += dt
                if self.field.dist_to_element(p, f"{a}_net_zone") < NEAR["net"]:
                    near_time[team]["net"] += dt
                if self.field.dist_to_element(p, f"{a}_processor") < NEAR["processor"]:
                    near_time[team]["processor"] += dt
                own_side = p[0] < self.field.length / 2 if a == "blue" else p[0] > self.field.length / 2
                if not own_side:
                    opp_time[team] += dt

        out_teams, alliances = {}, {}
        # algae robots of the other alliance put in this PROCESSOR
        fed = {a: sum("opponent" in e and e["alliance"] == a for e in events) for a in ("red", "blue")}
        for a in ("red", "blue"):
            counts = self.official_counts(bd[a]) if bd else None
            split = {ph: {} for ph in ("auto", "teleop")}
            for ph in ("auto", "teleop"):
                for cat in CATS:
                    official = counts[ph][cat] if counts else sum(weights[ph][t][cat] for t in teams[a])
                    if counts and cat == "net" and ph == "teleop":
                        official = max(0, official - hp_net[a])  # the human player's throws are no robot's
                    if counts and cat == "processor" and ph == "teleop":
                        official = max(0, official - fed[a])
                    w = {t: weights[ph][t][cat] for t in teams[a]}
                    if ph == "auto" and AUTO_SHRINK > 0 and sum(w.values()) > 0:
                        # in AUTO nearly every robot scores its preloaded coral: the video only tilts the split
                        tot = sum(w.values())
                        w = {t: v / tot + AUTO_SHRINK for t, v in w.items()}
                    elem = "reef" if cat.startswith("L") else cat
                    fb = {t: near_time[t][elem] for t in teams[a]}
                    if elem != "reef" and ELEM_TIME_W > 0 and sum(fb.values()) > 0 and sum(w.values()) > 0:
                        # who hangs around the NET / PROCESSOR all match is who scores there: steadier than
                        # positions at each post (the NET side is where robots go undetected)
                        tw, tf = sum(w.values()), sum(fb.values())
                        w = {t: w[t] / tw + ELEM_TIME_W * fb[t] / tf for t in w}
                    split[ph][cat] = self.proportional_split(official, w, fb)
            explained = sum(sum(weights[ph][t][c] for t in teams[a] for c in CATS) for ph in ("auto", "teleop"))
            off_total = sum(sum(counts[ph].values()) for ph in counts) if counts else None
            alliances[a] = {"official_actions": off_total, "explained_score_events": int(explained),
                            "coverage": round(explained / off_total, 2) if off_total else None,
                            "human_player_net": hp_net[a], "opponent_processor": fed[a]}
            for i, team in enumerate(teams[a]):
                st = i + 1
                leave = bd[a].get(f"autoLineRobot{st}") == "Yes" if bd else None
                eg = bd[a].get(f"endGameRobot{st}", "None") if bd else "Unknown"
                c = {cat: split["auto"][cat][team] + split["teleop"][cat][team] for cat in CATS}
                auto_coral = sum(split["auto"][k][team] for k in ("L1", "L2", "L3", "L4"))
                pts = (sum(split["auto"][k][team] * AUTO_VALUES[k] for k in CATS)
                       + sum(split["teleop"][k][team] * TELE_VALUES[k] for k in CATS)
                       + (3 if leave else 0) + ENDGAME_PTS.get(eg, 0))
                out_teams[team] = {
                    "alliance": a, "station": st,
                    "coral_total": sum(c[k] for k in ("L1", "L2", "L3", "L4")),
                    "coral_L4": c["L4"], "coral_L3": c["L3"], "coral_L2": c["L2"], "coral_L1": c["L1"],
                    "auto_coral": auto_coral,
                    "auto_coral_by_level": {k: split["auto"][k][team] for k in ("L1", "L2", "L3", "L4")},
                    "auto_leave": leave, "algae_net": c["net"], "algae_processor": c["processor"],
                    "endgame": eg,
                    "pct_defense": round(100 * opp_time[team] / tot_time[team]) if tot_time[team] else 0,
                    "points_contributed": int(pts),
                }
        return {"teams": out_teams, "alliances": alliances, "events": events}

    def identity_evidence(self, ctx: MatchContext, evidence) -> None:
        """BARGE results and LEAVE per station vs. observed slot behaviour."""
        bd = ctx.match.breakdown
        if not bd or ctx.clock is None:
            return
        end = ctx.clock.teleop_end_vt
        cage, barge = {}, {}
        for slot in ctx.tracks:
            P = slot_positions_between(ctx, slot, end - 4, end + 1)
            if len(P):
                dx = np.abs(P[:, 0] - self.field.length / 2).min()
                cage[slot] = dx < 0.9
                barge[slot] = dx < 1.6
        eg = {a: [bd[a].get(f"endGameRobot{i}", "None") for i in (1, 2, 3)] for a in ("red", "blue")}
        add_station_evidence(ctx, evidence, {a: [v in ("DeepCage", "ShallowCage") for v in eg[a]] for a in eg},
                             cage, 1.5, "cage climb")
        add_station_evidence(ctx, evidence, {a: [v != "None" for v in eg[a]] for a in eg}, barge, 0.7, "barge")
        moved = {}
        for slot in ctx.tracks:
            P = slot_positions_between(ctx, slot, ctx.clock.start_vt, ctx.clock.auto_end_vt)
            if len(P) > 3:
                moved[slot] = float(np.linalg.norm(P[-1] - P[0])) > 0.6
        add_station_evidence(ctx, evidence, {a: [bd[a].get(f"autoLineRobot{i}") == "Yes" for i in (1, 2, 3)]
                                             for a in ("red", "blue")}, moved, 1.0, "leave")

    def _evidence(self, ctx: MatchContext, a: str, teams: list[int], t: float, pre: float = LOOKBACK, post: float = 0.0):
        """Per team: closest approach to, and time spent at, each scoring element in [t - pre, t + post]
        around a score posted at t (the reef close-up camera puts the teams it reads at the reef)."""
        near, dwell = {}, {}
        for team in teams:
            near[team] = {"reef": 9e9, "net": 9e9, "processor": 9e9}
            dwell[team] = {"reef": 0.0, "net": 0.0, "processor": 0.0}
            # A robot may change tracker slots between placement and score post.
            # Attribute each observation to its owner then, not the slot's owner now.
            for slot in ctx.tracks:
                if slot[:-1] != a:
                    continue
                distances = self._elem_dists(ctx, slot, t - pre, t + post, a, team)
                seconds = self._dwell(ctx, slot, t - pre, t + post, a, team)
                for elem in near[team]:
                    near[team][elem] = min(near[team][elem], distances[elem])
                    dwell[team][elem] += seconds[elem]
        # Seen there = at the reef. Not seen proves nothing (bumper may face away from that camera),
        # so unseen teams keep their wide-shot evidence.
        for team, c in ctx.seen_in_view(f"{a}_reef", t - 3.5, t + 0.5).items():
            if team in near and c >= 0.5:
                near[team]["reef"] = min(near[team]["reef"], 0.3)
        # Repeated bumper reads are direct observations even when the floor mapping is
        # unreliable (a hidden bumper puts the detected box bottom above the carpet).
        # Count only intervals bracketed by reads, never extrapolate an isolated read,
        # and take the better view's dwell rather than counting the same time twice.
        sightings = defaultdict(set)
        named = self._aux_teams(ctx)
        for i, (bt, view, *box) in enumerate(ctx.aux_boxes):
            team = named[i]
            if view == f"{a}_reef" and team in near:
                region = (getattr(ctx.cal, "aux_watch", None) or {}).get(view)
                if region and (box[2] < region[0] or box[0] > region[2]):
                    continue  # a readable robot at the loading wall is not reef dwell
                sightings[team].add(bt)
        for team, times in sightings.items():
            times = sorted(times)
            seconds = sum(max(0.0, min(right, t + post) - max(left, t - pre))
                          for left, right in zip(times, times[1:]) if 0 < right - left <= 0.75)
            dwell[team]["reef"] = max(dwell[team]["reef"], seconds)
        return near, dwell

    def _credit(self, ctx: MatchContext, a: str, teams: list[int], t: float, cat: str) -> tuple[dict[int, float], float]:
        """How likely each team made one decoded action posted at t (sums to 1; empty = no idea), and
        how much the video says at all (0..1: nobody near the element = little).

        The live score posts about a second after a piece is placed and the robot usually is still at
        the element then, so time at the element is counted in a short window around the post. Teams
        the reef close-up camera reads in that window are at the reef: their share is boosted."""
        elem = "reef" if cat in CORAL else cat
        if elem != "reef" and ALGAE_CREDIT == "near":
            # algae is shot / thrown from a little way off: closeness over the lookback, as before, plus
            # algae seen flying from a robot just before the post
            near, _ = self._evidence(ctx, a, teams, t)
            w = {tm: np.exp(-d[elem] / SOFT_SCALE) for tm, d in near.items() if d[elem] <= NEAR[elem] + 1.0}
            conf = min(1.0, sum(w.values()) / CONF_REF[elem])
            if cat == "net":
                # Closeness saturates inside the NET zone, so a robot driving through ties the shooter. The
                # shooter stays until the shot and raises its mechanism to reach the NET.
                _, dwell = self._evidence(ctx, a, teams, t, CREDIT_PRE, 0.0)
                reaches = {tm: self._reach(ctx, tm, t - CREDIT_PRE, t + REACH_POST) for tm in w}
                comparable = all(v is not None for v in reaches.values())
                if any(d["net"] > 0 for d in dwell.values()):
                    for tm in w:
                        ev = min(max(reaches[tm] - REACH_MIN, 0.0), 1.0) if comparable else 0.0
                        w[tm] *= dwell[tm]["net"] / CREDIT_PRE * (1 + REACH_BOOST * ev)
            # The NET is on the far side, where robots often go undetected: a robot the tracker can't see
            # right now is a real candidate, one clearly seen elsewhere is not.
            for tm in teams:
                if UNSEEN_W > 0 and not self._seen(ctx, tm, t - 3.0, t + 0.5):
                    w[tm] = max(w.get(tm, 0.0), UNSEEN_W)
            tot = sum(w.values())
            return ({tm: v / tot for tm, v in w.items() if v > 0} if tot > 0 else {}), max(conf, min(1.0, tot / CONF_REF[elem]))
        near, dwell = self._evidence(ctx, a, teams, t, CREDIT_PRE, CREDIT_POST)
        w = {tm: d[elem] for tm, d in dwell.items()}
        # The reef close-up names the robots at that reef. In AUTO the robots there are the ones scoring; in
        # TELEOP it also sees robots waiting or driving past, so it helps only in AUTO (measured vs OPR).
        boost = CAM_BOOST_AUTO if ctx.clock and t <= ctx.clock.auto_end_vt + 1.0 else CAM_BOOST
        if elem == "reef" and boost > 0:
            for tm, c in ctx.seen_in_view(f"{a}_reef", t - CREDIT_PRE, t + CREDIT_POST).items():
                if tm in w:
                    w[tm] = (w[tm] + 0.3) * (1 + boost * min(c, 2.0))
        if cat in ("L2", "L3", "L4") and getattr(ctx, "lift_obs", None) and REACH_BOOST > 0:
            # who actually reached up (elevator / arm raised out of the chassis, vision/lift.py) right before
            # the score: a robot at the reef that lifted beats one that only stood there
            reaches = {tm: self._reach(ctx, tm, t - REACH_PRE, t + REACH_POST) for tm in w}
            # No pixels for a plausible scorer means unknown reach, not a lowered
            # mechanism. Comparing only the visible robots rewards detection gaps.
            comparable = all(reaches[tm] is not None for tm in w if w[tm] > 0)
            for tm in w:
                reach = reaches[tm] if comparable else None
                if reach is None:
                    continue
                ev = min(max(reach - REACH_MIN, 0.0), 1.0)
                at_reef = near[tm]["reef"] <= NEAR["reef"] + DWELL_SLACK
                w[tm] = (w[tm] + (REACH_ADD * ev if at_reef else 0.0)) * (1 + REACH_BOOST * ev)
        elif cat in ("L2", "L3", "L4") and LIFT_BOOST > 0:
            for tm in w:
                lift = self._lift(ctx, tm, t - CREDIT_PRE, t + CREDIT_POST)
                w[tm] *= 1 + LIFT_BOOST * min(max(lift - 1.15, 0.0), 1.0)
        conf = min(1.0, sum(w.values()) / CONF_REF[elem])
        if sum(w.values()) <= 0:  # nobody stayed there: closeness instead
            w = {tm: np.exp(-d[elem] / SOFT_SCALE) for tm, d in near.items() if d[elem] <= NEAR[elem] + 1.0}
            conf = 0.3 * min(1.0, sum(w.values()))
        tot = sum(w.values())
        return ({tm: v / tot for tm, v in w.items() if v > 0} if tot > 0 else {}), conf

    def _seen(self, ctx: MatchContext, team: int, t0: float, t1: float) -> bool:
        """Was this team's robot actually detected (not just coasted) in [t0, t1]?"""
        return any(t0 <= r[0] <= t1 and r[3] and ctx.team_at(slot, r[0]) == team
                   for slot, rows in ctx.tracks.items() for r in rows)

    @staticmethod
    def _reach(ctx: MatchContext, team: int, t0: float, t1: float) -> float | None:
        """How much a robot lifted its mechanism in [t0, t1], over its own usual reach this match, from the
        wide shot and the reef close-ups (vision/lift.py; the larger of the two); None if never measured."""
        from ..vision.lift import lift_score

        cache = ctx.__dict__.setdefault("_reach_cache", {})
        if "cam" not in cache:  # close-up samples per team: read bumper, or the track fusion matched it to
            named = Reefscape2025._aux_teams(ctx)
            cam: dict = {}
            for i, rv in enumerate(getattr(ctx, "aux_reach", []) or []):
                if rv is None:
                    continue
                b = ctx.aux_boxes[i]
                tm = named[i]
                if tm is not None:
                    cam.setdefault(tm, []).append((b[0], rv))
            cache["cam"] = {k: sorted(v) for k, v in cam.items()}
        scores = []
        wide = sorted((t, reach) for slot, samples in ctx.lift_obs.items() for t, reach in samples
                      if ctx.team_at(slot, t) == team)
        for key, samples in ((("wide", team), wide),
                             (("cam", team), cache["cam"].get(team, []))):
            if key not in cache:
                cache[key] = float(np.median([r for _, r in samples])) if len(samples) >= 10 else 0.0
            # Motion behind a parked robot can persist for an entire reef visit.
            # A lift must exceed that recent background as well as its match norm.
            # A robot that raises its elevator and parks fades into the background model, so its reach falls
            # to nothing while it is still placing. Measure from the start of the sighting run that reaches
            # this window: that is the visit in which the lift happened.
            start = Reefscape2025._visit_start(samples, t0) if key[0] == "cam" else t0
            before = [r for t, r in samples if start - 3.0 <= t < start]
            base = max(cache[key], float(np.median(before))) if len(before) >= 3 else cache[key]
            v = lift_score(samples, start, t1, base)
            if v is not None:
                scores.append(v)
        return max(scores) if scores else None

    @staticmethod
    def _visit_start(samples: list, t0: float) -> float:
        """Start of the unbroken run of close-up samples that reaches t0, at most VISIT_MAX before it."""
        times = sorted(t for t, _ in samples if t0 - VISIT_MAX <= t <= t0 + VISIT_GAP)
        start = t0
        for t in reversed([t for t in times if t <= t0]):
            if start - t > VISIT_GAP:
                break
            start = t
        return start

    @staticmethod
    def _aux_teams(ctx: MatchContext) -> list:
        """Team of every close-up box: its own bumper read, else the nearest read on its close-up track,
        else the wide-shot robot it was fused with (vision/closeup_tracks.py)."""
        cache = ctx.__dict__.setdefault("_aux_teams", {})
        if len(cache.get("boxes", ())) != len(ctx.aux_boxes) or cache.get("ref") is not ctx.aux_boxes:
            from ..vision.closeup_tracks import label

            slots = getattr(ctx, "aux_slot", {})
            boxes = ctx.aux_boxes
            cache.update(ref=boxes, boxes=boxes, teams=label(
                boxes, lambda i: ctx.team_at(slots[i], boxes[i][0]) if i in slots else None))
        return cache["teams"]

    def _lift(self, ctx: MatchContext, team: int, t0: float, t1: float) -> float:
        """How far a robot raised its elevator in [t0, t1]: its tallest box (height / width) then over
        its usual shape this match. Scoring L2-L4 means lifting the mechanism; driving doesn't."""
        cache = ctx.__dict__.setdefault("_lift_base", {})
        slot = ctx.slot_of(team, (t0 + t1) / 2)
        if not slot:
            return 1.0
        rows = [r for r in ctx.tracks.get(slot, []) if r[3] and r[4] is not None]
        if slot not in cache:
            ar = [(b[3] - b[1]) / max(b[2] - b[0], 1) for *_, b in rows]
            cache[slot] = float(np.median(ar)) if len(ar) > 20 else None
        base = cache[slot]
        win = [(b[3] - b[1]) / max(b[2] - b[0], 1) for r in rows if t0 <= r[0] <= t1 for b in [r[4]]]
        if not base or len(win) < 3:
            return 1.0
        return float(np.percentile(win, 90)) / base

    def _placement_credit(self, ctx: MatchContext, a: str, teams: list[int], pl: dict, strength: bool = False):
        """Which robot put a coral seen appearing on the reef there: the alliance robot whose image box
        is over that spot (horizontally) when it appeared, and that is at the reef. With `strength`, also
        how well the best robot fits (0..1), so a weak fit is not read as a confident answer."""
        w = {}
        for team in teams:
            slot = ctx.slot_of(team, pl["t"])
            best = 0.0
            for dt in (-1.0, -0.5, 0.0, 0.5):
                slot = ctx.slot_of(team, pl["t"] + dt)
                rb = self.robot_box(ctx, slot, pl["t"] + dt) if slot else None
                if rb is None:
                    continue
                (x0, _y0, x1, _y1), obs = rb
                dx = max(x0 - pl["x"], 0, pl["x"] - x1)
                r = ctx.robot_at(slot, pl["t"] + dt)
                at = r is not None and self.field.dist_to_element(r[:2], f"{a}_reef") < NEAR["reef"] + DWELL_SLACK
                # a coasting (guessed) position must not claim a placement only a seen robot could have made
                best = max(best, np.exp(-dx / PLACE_PX) * (1.0 if at else 0.25) * (1.0 if obs else 0.15))
            w[team] = best
        return _normalized(w, PLACE_MIN, strength)  # below PLACE_MIN nobody we can see is at that spot

    def _reef_model(self, ctx: MatchContext) -> dict:
        cache = ctx.__dict__.setdefault("_reef_model", {})
        if "m" not in cache:
            from ..vision.reef_model import load_reef_model

            ev = getattr(ctx.cal, "event_key", None)
            cache["m"] = (load_reef_model(ev) or {}) if ev and FACE_MODE != "off" else {}
        return cache["m"]

    def _level_px(self, ctx: MatchContext, pl: dict, level: str) -> float | None:
        """px from a wide-shot placement to the nearest tip of `level` on its REEF (None: no model)."""
        from ..vision.reef_model import face_probs

        m = self._reef_model(ctx).get(pl["elem"])
        if not m or level not in LEVEL_Z_KEYS:
            return None
        return face_probs(ctx.cal, self.field.elements[pl["elem"]]["center"], m["params"], pl["x"], pl["y"], level)[1]

    def _face_credit(self, ctx: MatchContext, a: str, teams: list[int], pl: dict, level: str, strength: bool = False):
        """Which robot put a coral seen on the REEF at that level there: the one in front of the face it went
        on (vision/reef_model.py) when it appeared."""
        from ..vision.reef_model import face_normals, face_probs

        m = self._reef_model(ctx).get(pl["elem"])
        if not m or level not in LEVEL_Z_KEYS:
            return ({}, 0.0) if strength else {}
        centre = np.array(self.field.elements[pl["elem"]]["center"], float)
        faces, _ = face_probs(ctx.cal, centre, m["params"], pl["x"], pl["y"], level)
        normals = face_normals()
        w = {}
        for team in teams:
            slot = ctx.slot_of(team, pl["t"])
            best = 0.0
            for dt in (-1.0, -0.5, 0.0):
                slot = ctx.slot_of(team, pl["t"] + dt)
                r = ctx.robot_at(slot, pl["t"] + dt) if slot else None
                if r is None:
                    continue
                v = np.array(r[:2], float) - centre
                if self.field.dist_to_element(r[:2], pl["elem"]) > FACE_REACH:
                    continue
                ang = np.arctan2(v[1], v[0])
                fit = sum(pk * np.exp(-0.5 * (np.degrees(np.angle(np.exp(1j * (ang - np.arctan2(normals[k][1], normals[k][0]))))) / FACE_SIGMA) ** 2)
                          for k, pk in faces.items())
                best = max(best, fit * (1.0 if r[2] else FACE_UNSEEN))
            w[team] = best
        return _normalized(w, FACE_MIN, strength)

    def _cam_placement_credit(self, ctx: MatchContext, a: str, teams: list[int], pl: dict, strength: bool = False):
        """Which robot put a coral seen appearing on the reef in the close-up camera there: the robot box
        in the same close-up under that spot around that moment, named by its bumper read or by the
        wide-shot track it was fused with (vision/fusion.py)."""
        w = self._cam_under_spot(ctx, a, teams, pl)
        if max(w.values(), default=0.0) < PLACE_MIN:
            # Nobody boxed under the spot: the placer is cut off at the close-up's edge or hidden. Robots this
            # close-up does show clearly elsewhere at that moment did not place it.
            away = {tm for tm, v in w.items() if v < CAM_AWAY_MAX}
            rest = [tm for tm in teams if tm not in w]
            if away and rest:
                shares = {tm: 1 / len(rest) for tm in rest}
                return (shares, CAM_AWAY_FIT) if strength else shares
        return _normalized(w, PLACE_MIN, strength)

    def _cam_under_spot(self, ctx: MatchContext, a: str, teams: list[int], pl: dict) -> dict[int, float]:
        """{team: how much the close-up shows it under a placement's spot}, for robots boxed around then."""
        view = pl["elem"].split("@")[0]
        named = self._aux_teams(ctx)
        reach = getattr(ctx, "aux_reach", None) or []
        w: dict[int, float] = {}
        for i, (bt, v, x0, y0, x1, y1, al, team, conf) in enumerate(ctx.aux_boxes):
            if v != view or abs(bt - pl["t"]) > 1.0 or (al and al != a):
                continue
            tm = named[i]
            if tm not in teams:
                continue
            dx = max(x0 - pl["x"], 0, pl["x"] - x1)
            # The robot under the new coral with its elevator up placed it; one standing there with its
            # mechanism down did not. Unmeasured reach is neutral.
            rv = reach[i] if i < len(reach) else None
            lift = 1.0 if rv is None else CAM_LIFT_FLOOR + (1 - CAM_LIFT_FLOOR) * min(max(rv, 0.0) / CAM_LIFT_FULL, 1.0)
            w[tm] = w.get(tm, 0.0) + float(np.exp(-dx / CAM_PLACE_PX)) * (1.0 - abs(bt - pl["t"]) / 1.5) * lift
        return w

    def _coral_credit(self, ctx: MatchContext, a: str, teams: list[int], pl: dict, level: str):
        """Which robot put a coral detected on a branch there: the one in front of that branch's REEF face
        when it appeared. Robots on other faces are at the REEF too, so distance alone says nothing."""
        from ..vision.field3d import REEF_CENTRE, face_normal_deg

        centre = np.array(REEF_CENTRE[a])
        faces = pl.get("faces", {}).get(level) or {str(pl["face"]): 1.0}
        w = {}
        for team in teams:
            best = 0.0
            for dt in (-1.5, -1.0, -0.5, 0.0):
                slot = ctx.slot_of(team, pl["t"] + dt)
                r = ctx.robot_at(slot, pl["t"] + dt) if slot else None
                if r is None or self.field.dist_to_element(r[:2], f"{a}_reef") > FACE_REACH:
                    continue
                off = np.array(r[:2], float) - centre
                ang = np.degrees(np.arctan2(off[1], off[0]))
                fit = sum(pk * np.exp(-0.5 * (((ang - face_normal_deg(a, int(k)) + 180) % 360 - 180) / FACE_SIGMA) ** 2)
                          for k, pk in faces.items())
                best = max(best, float(fit) * (1.0 if r[2] else FACE_UNSEEN))
            w[team] = best
        # A robot the close-up shows clearly elsewhere didn't place it, whatever its wide-shot angle suggests.
        cam = self._cam_under_spot(ctx, a, teams, {**pl, "elem": f"{a}_reef"})
        if max(cam.values(), default=0.0) < PLACE_MIN:
            w.update({tm: w.get(tm, 0.0) * (1 - CAM_AWAY_FIT) for tm, v in cam.items() if v < CAM_AWAY_MAX})
        return _normalized(w, FACE_MIN, True)

    def _pair(self, actions: list[dict], idx: list[int], pls: list[dict], level_px=None,
              late: float = 0.0) -> list[tuple[int, dict]]:
        """One-to-one pairs (action index, placement) with the placement up to PLACE_WINDOW before the post
        (level_px(placement, level): how far it sits from that level's tips, preferring matching heights).
        late: s beyond PLACE_WINDOW a post may still trail (scores are tapped in by people), at NODE_LAG_COST."""
        from scipy.optimize import linear_sum_assignment

        if not pls or not idx:
            return []
        big = 1e6
        cost = np.full((len(idx), len(pls)), big)
        for r, i in enumerate(idx):
            for c, p in enumerate(pls):
                lag = actions[i]["t"] - p["t"]
                if PLACE_WINDOW[0] <= lag <= PLACE_WINDOW[1] + late:
                    cost[r, c] = (abs(min(lag, PLACE_WINDOW[1]) - PLACE_LAG) + NODE_LAG_COST * max(lag - PLACE_WINDOW[1], 0.0)
                                  + p.get("cost", 0.0))
                    d = level_px(p, actions[i]["cat"]) if level_px else None
                    if d is not None and d > LEVEL_PX_MAX * FACE_PX_REF:
                        # Nowhere near that level's branch tips (often a robot moving at the REEF's base,
                        # not a coral): pairing it would credit whoever stood over that spot.
                        cost[r, c] = big
                    elif d is not None:
                        cost[r, c] += FACE_LEVEL_COST * min(d / FACE_PX_REF, 4.0)
        rows, cols = linear_sum_assignment(cost)
        return [(idx[r], pls[c]) for r, c in zip(rows, cols) if cost[r, c] < big]

    @staticmethod
    def _cam_level_px(ctx: MatchContext, pl: dict, level: str) -> float | None:
        """Distance outside a level's height band in the calibrated reef crop.

        Close-up matches need the same level plausibility check as the wide
        shot. Otherwise a white change near the trough can consume an L4 post.
        Bands are deliberately broad; geometry only rules out poor matches.
        """
        region = (getattr(ctx.cal, "aux_watch", None) or {}).get(pl["elem"].split("@")[0])
        if region is None or "h" not in pl:
            return None
        levels = [name for name, _ in LEVEL_HEIGHTS]
        i = levels.index(level)
        lo = max(0., LEVEL_HEIGHTS[i][1])
        hi = 1. if i == 0 else LEVEL_HEIGHTS[i - 1][1]
        return (region[3] - region[1]) * max(lo - pl["h"], 0., pl["h"] - hi)

    def _match_placements(self, ctx: MatchContext, a: str, actions: list[dict]) -> None:
        """Pair decoded coral actions with coral seen placed on the alliance's reef, in the wide shot and in
        the reef close-up (each placement used once), and fold in who placed it: both views' answers are
        averaged when both saw it."""
        if PLACE_MIX <= 0:
            return
        idx = [i for i, A in enumerate(actions) if A["piece"] == "coral"]
        teams = list(ctx.match.teams(a))
        found: dict[int, list] = {}
        # A detected coral is the better measure of the same event, so it goes first and the white-pixel
        # changes are left for the actions it doesn't explain. It can only be a level with a tip near it.
        if CORAL_PLACED:
            coral = [p for p in getattr(ctx, "coral_changes", []) if p["elem"] == f"{a}_reef@coral"]
            order = list(CORAL)

            def coral_px(p, level):
                if level not in p.get("faces", {}):
                    return 1e6
                return abs(order.index(p["level"]) - order.index(level)) * CORAL_LEVEL_COST * FACE_PX_REF / FACE_LEVEL_COST

            for i, pl in self._pair(actions, idx, coral, coral_px):
                pc, cs = self._coral_credit(ctx, a, teams, pl, actions[i]["cat"])
                if pc:
                    found[i] = [(pl, pc, 1.0, cs)]
            idx = [i for i in idx if i not in found]
        wide = [p for p in ctx.element_changes if p["elem"] == f"{a}_reef"]
        level_px = (lambda p, L: self._level_px(ctx, p, L)) if self._reef_model(ctx) else None
        for i, pl in self._pair(actions, idx, wide, level_px):
            pc, ps = self._placement_credit(ctx, a, teams, pl, True) if FACE_MODE != "face" else ({}, 0.0)
            fc, fs = self._face_credit(ctx, a, teams, pl, actions[i]["cat"], True) if FACE_MODE != "off" else ({}, 0.0)
            if pc and fc:
                pc, ps = {tm: (pc.get(tm, 0) + fc.get(tm, 0)) / 2 for tm in teams}, (ps + fs) / 2
            elif fc:
                pc, ps = fc, fs
            if pc:
                found.setdefault(i, []).append((pl, pc, 1.0, ps))
        if CAM_PLACE_W > 0:
            for i, pl in self._pair(actions, idx, [p for p in ctx.element_changes if p["elem"] == f"{a}_reef@cam"],
                                    lambda p, level: self._cam_level_px(ctx, p, level)):
                pc, cs = self._cam_placement_credit(ctx, a, teams, pl, True)
                if pc:
                    found.setdefault(i, []).append((pl, pc, CAM_PLACE_W, cs))
        for i, got in found.items():
            A = actions[i]
            wsum = sum(k for _, _, k, _ in got)
            pc = {tm: sum(k * c.get(tm, 0) for _, c, k, _ in got) / wsum for tm in teams}
            # A placement only overrides the other evidence as far as its geometry is clear. When the robots
            # that could have placed it are hidden (behind the REEF, off the close-up's edge), the one robot
            # still in view near the REEF would otherwise get a weak fit normalized into a confident share.
            fit = sum(k * s for _, _, k, s in got) / wsum
            A["placed"] = got[0][0]
            A["placed_views"] = [p["elem"] for p, _, _, _ in got]
            A["conf"] = max(A["conf"], fit)
            A["t_place"] = min(p["t"] for p, _, _, _ in got)
            base = A["p"] or {tm: 1 / 3 for tm in teams}
            mix = PLACE_MIX * fit
            A["p"] = {tm: (1 - mix) * base.get(tm, 0) + mix * pc.get(tm, 0) for tm in teams}

    def _match_nodes(self, ctx: MatchContext, a: str, actions: list[dict]) -> None:
        """Pair each decoded L2-L4 coral score with the official branch it filled and credit the robot at
        that branch (vision/reef3d.py). Needs the CORAL detector's boxes for the match and the event's
        3D cameras; without them, or where no robot is seen at the branch, the other evidence stands.

        Which score filled which branch is decided by two things together: when the branch's coral was
        seen coming to rest (the score posts a second or two later), and whether a robot stood at that
        branch's scoring spot just before the score. The detector often first sees a coral only after
        the robot that placed it backs away, so the second often settles what the first leaves open."""
        obs, wide = getattr(ctx, "coral_obs", None), getattr(ctx, "cam3d", None)
        bd = (ctx.match.breakdown or {}).get(a)
        if not NODE_CREDIT or not obs or wide is None or not bd:
            return
        from scipy.optimize import linear_sum_assignment

        from ..vision import reef3d

        cams = reef3d.views(ctx.match.event_key, a)
        cams["wide"] = wide
        idx = [i for i, A in enumerate(actions) if A["cat"] in reef3d.LEVELS]
        nodes = reef3d.node_fills(obs, cams, a, reef3d.official_nodes(bd),
                                  ctx.clock.auto_end_vt if ctx.clock is not None else None)
        at = self._spot_evidence(ctx, a, cams)
        nodes = self._spot_times(ctx, a, nodes, at, [actions[i] for i in idx])
        for n in nodes:
            if "t" in n and n["fit"] < NODE_MIN_FIT:
                n.pop("t")
        # Trough deduplication compares visual arrival times, before correcting for occlusion.
        ctx.__dict__.setdefault("_node_fills", {})[a] = [dict(n) for n in nodes]
        teams = list(ctx.match.teams(a))

        def at_spot(node, t0, t1):
            """The branch, or any other official branch one view alone could not tell it from."""
            return at([reef3d.node_pose(a, b) for b in [node["branch"]] + node.get("alts", [])], t0, t1)

        from ..vision import branch_visit

        seen_at: dict = {}
        tracks = branch_visit.trajectories(ctx, a, teams)
        for node in nodes:
            if "t" not in node or ctx.clock is None:
                continue
            branch, level = node["branch"], node["level"]
            auto = node["phase"] == "auto"
            start = ctx.clock.start_vt if auto else ctx.clock.auto_end_vt
            end = ctx.clock.auto_end_vt if auto else ctx.clock.teleop_end_vt
            posts = [actions[i]["t"] for i in idx if actions[i]["cat"] == level
                     and actions[i]["phase"] == node["phase"]]
            observed = node["t"]
            pose = reef3d.node_pose(a, branch)
            visit = branch_visit.visit(tracks, pose, observed, start, end, posts)
            w, where = at_spot(node, observed - NODE_PRE, observed + NODE_POST)
            if max(w.values(), default=0.) < .5:
                nearby = branch_visit.isolated_robot(tracks, pose, observed)
                if nearby is not None:
                    w[nearby], where[nearby] = .6, "at"
                    seen_at[branch, level] = w, where
                    continue
            if not visit:
                continue
            team, moment, support, interpolated = visit
            # Do not trade a direct sighting for an extrapolation or a much earlier passer-by.
            best = max(w.values(), default=0.)
            if support < .4 or (best >= .5 and (w[team] < best or observed - moment > NODE_PRE)):
                continue
            if observed - moment > NODE_PRE:
                w, where = at_spot(node, moment - .45, moment + .35)
            w[team] = max(w[team], support)
            where[team] = "at"
            delayed = observed - moment > NODE_PRE
            node.update(observed_t=observed, t=moment if delayed else observed,
                        interpolated=bool(interpolated))
            seen_at[branch, level] = w, where

        def at_fill(node):
            """Robots at the branch when its coral was seen there. A coral is often first seen only once the
            robot that placed it has backed away, so when nobody stood there then, the last robot that did,
            up to NODE_LOOKBACK earlier, placed it: a coral does not appear on a branch by itself."""
            t = node["t"]
            got = at_spot(node, t - NODE_PRE, t + NODE_POST)
            back = 0.0
            while max(got[0].values(), default=0.0) < 0.5 and back < NODE_LOOKBACK:
                back = min(back + 0.5, NODE_LOOKBACK)
                prev = at_spot(node, t - NODE_PRE - back, t - NODE_PRE - back + 1.0)
                if max(prev[0].values(), default=0.0) >= 0.5:
                    got = prev
            return got

        def option(i, node):
            """(cost, time the coral went on, robot fits, timed by the coral itself?) of score i filling node."""
            tj = actions[i]["t"]
            gap = tj - node["t"] if "t" in node else None
            if gap is not None and "spot_sharp" in node and SPOT_ANY_GAP:
                # The branch-state classifier saw this branch fill: that is when its coral went on, whichever
                # score claims it (scores post late, in bursts, and are sometimes decoded at the wrong level
                # or phase). Prefer pairings in time order, but credit by the branch's own moment.
                key = (node["branch"], node["level"])
                if key not in seen_at:
                    seen_at[key] = at_fill(node)
                w = seen_at[key][0]
                cost = (0.5 * abs(min(gap, NODE_GAP[1]) - 1.0) + NODE_LAG_COST * max(gap - NODE_GAP[1], 0.0)
                        + SPOT_EARLY_COST * max(NODE_GAP[0] - gap, 0.0))
                return cost - NODE_SPOT_GAIN * max(w.values()), node["t"], seen_at[key], True
            if gap is not None and NODE_GAP[0] <= gap <= NODE_LAG_MAX:
                key = (node["branch"], node["level"])
                if key not in seen_at:
                    seen_at[key] = at_fill(node)
                w = seen_at[key][0]
                # REEF scores are tapped in by people: most post within a second or two, some many seconds
                # late, a few in a burst at the end. A late post is still that coral's score.
                cost = 0.5 * abs(min(gap, NODE_GAP[1]) - 1.0) + NODE_LAG_COST * max(gap - NODE_GAP[1], 0.0)
                return cost - NODE_SPOT_GAIN * max(w.values()), node["t"], seen_at[key], True
            # the coral was first seen at another time (late: hidden behind the robot that placed it;
            # early: a neighbour's coral), or never: the score's own time says when, less surely
            tp = tj - NODE_SCORE_LAG
            ev = at_spot(node, tp - NODE_PRE, tp + NODE_POST + 0.5)
            base = NODE_UNSEEN_COST if gap is None else NODE_LATE_COST if gap < NODE_GAP[0] else NODE_EARLY_COST
            return base - NODE_SPOT_GAIN * max(ev[0].values()), tp, ev, False

        for level in reef3d.LEVELS:
            for phase in ("auto", "teleop"):
                J = [i for i in idx if actions[i]["cat"] == level and actions[i]["phase"] == phase]
                N = [n for n in nodes if n["level"] == level and n["phase"] == phase]
                if not N:
                    continue
                opts = [[option(i, n) for n in N] for i in J]
                costs = np.array([[o[0] for o in row] for row in opts]).reshape(len(J), len(N))
                rows_, cols_ = linear_sum_assignment(costs)
                paired = dict(zip(cols_, rows_))
                for c_, node in enumerate(N):
                    if c_ in paired:
                        r_ = paired[c_]
                        A = actions[J[r_]]
                        _cost, tp, (w, where), timed = opts[r_][c_]
                    else:
                        # An overlay read can miss an entire score. An official occupied node
                        # with an observed fill still represents one physical placement.
                        if "t" not in node:
                            continue
                        tp, timed = node["t"], True
                        key = (node["branch"], level)
                        w, where = seen_at.get(key) or at_spot(node, tp - NODE_PRE, tp + NODE_POST)
                        p, conf = self._credit(ctx, a, teams, tp + PLACE_LAG, level)
                        A = {"cat": level, "piece": "coral", "phase": phase, "t": tp,
                             "p": p, "conf": conf, "jump": 0, "t_place": tp}
                        actions.append(A)
                    tip, base = reef3d.coral_ends(a, node["branch"], level)
                    A["node"] = {"branch": node["branch"], "level": node["level"], "t": round(tp, 2),
                                 "tip_m": tip.round(4).tolist(), "center_m": ((tip + base) / 2).round(4).tolist(),
                                 "observed_t": node.get("observed_t", node.get("t")),
                                 "posted_t": round(A["t"], 2) if A["jump"] else None,
                                 "interpolated": timed and node.get("interpolated", False),
                                 "views": node.get("views", []) if timed else [], "or": node.get("alts", []),
                                 "timed": "coral" if timed else "score",
                                 "at_spot": {str(tm): round(v, 2) for tm, v in w.items()}}
                    self._credit_spot(ctx, a, teams, A, tp, w, where, timed, 1.0 if timed else NODE_SCORE_TRUST)
        # The decoder allows count slack to tolerate faulty overlay reads. An excess
        # decoded action cannot fill a second copy of an already occupied branch.
        actions[:] = [action for action in actions if action["cat"] not in reef3d.LEVELS or "node" in action]

    @staticmethod
    def _spot_times(ctx: MatchContext, a: str, nodes: list[dict], at=None, scores: list[dict] = ()) -> list[dict]:
        """Nodes timed by the branch-state classifier where SPOT_MODE says so (see SPOT_MODE)."""
        spots = getattr(ctx, "spot_states", None)
        if SPOT_MODE == "off" or not spots or ctx.clock is None:
            return nodes
        from ..vision import reef3d, spot_state

        series = {}
        for sp in spots["spots"]:
            if sp["alliance"] == a:
                series.setdefault((sp["branch"], sp["level"]), []).append((sp["p"], sp["cover"]))
        start, auto_end = ctx.clock.auto_end_vt - ctx.clock.auto_len, ctx.clock.auto_end_vt
        out = []
        for n in nodes:
            got = series.get((n["branch"], n["level"]))
            if got and (SPOT_MODE == "replace" or "t" not in n):
                lo, hi = ((start - 1.0, auto_end + reef3d.AUTO_SLACK[1]) if n["phase"] == "auto"
                          else (auto_end - reef3d.AUTO_SLACK[0], ctx.clock.teleop_end_vt + 3.0))
                pose = [reef3d.node_pose(a, n["branch"])]
                posts = np.array([s["t"] for s in scores if s["cat"] == n["level"] and s["phase"] == n["phase"]])
                best = None
                for t, seen in spot_state.fill_candidates(spots["times"], got, lo, hi,
                                                          [(s, SPOT_BOX[0], SPOT_BOX[1] * f) for s, f in n.get("seen", [])]):
                    there = max(at(pose, t - SPOT_ROBOT_T[0], t + SPOT_ROBOT_T[1])[0].values(), default=0.0) if at else 0.0
                    off = min([max(NODE_GAP[0] - g, g - NODE_GAP[1], 0.0) for g in posts - t], default=0.0)
                    value = seen + SPOT_ROBOT * there - min(SPOT_POST * off, SPOT_POST_MAX)
                    if best is None or value > best[0]:
                        best = (value, t, seen)
                if best is not None and best[2] > 0:
                    n = dict(n, t=best[1], views=["spots"], fit=1.0, alts=[], spot_sharp=round(best[2], 2))
            out.append(n)
        return out

    def _credit_spot(self, ctx: MatchContext, a: str, teams: list[int], A: dict, tp: float, w: dict, where: dict,
                     timed: bool, trust: float) -> None:
        """Fold "which robot stood at the scoring spot at tp" into one action's likelihoods."""
        if timed and not NODE_GAP[0] <= A["t"] - tp <= NODE_GAP[1]:
            # posted late: who stood at the REEF around the post says nothing about this piece
            A["p"], A["conf"] = self._credit(ctx, a, teams, tp + PLACE_LAG, A["cat"])
            A["t_place"] = tp
        best = max(w.values(), default=0.0)
        base = A["p"] or {tm: 1 / len(teams) for tm in teams}
        if best < 0.1:
            # Nobody seen at the spot: the robot that placed it is out of sight (behind the REEF). A partner
            # seen somewhere else at that moment did not place it; a partner not seen at all may have.
            away = [tm for tm in teams if where.get(tm) == "away"]
            unseen = [tm for tm in teams if where.get(tm) is None]
            if timed and NODE_HIDDEN_MIX > 0 and away and unseen:
                pn = {tm: (1.0 if tm in unseen else NODE_AWAY_W if tm in away else 0.5) for tm in teams}
                tot = sum(pn.values())
                A["p"] = {tm: (1 - NODE_HIDDEN_MIX) * base.get(tm, 0.0) + NODE_HIDDEN_MIX * pn[tm] / tot for tm in teams}
                A["node"]["hidden"] = [int(tm) for tm in unseen]
            return
        tot = sum(w.values()) + 0.02 * len(teams)
        pn = {tm: (v + 0.02) / tot for tm, v in w.items()}
        mix = NODE_MIX * min(best, 1.0) * trust
        A["p"] = {tm: (1 - mix) * base.get(tm, 0.0) + mix * pn[tm] for tm in teams}
        A["conf"] = max(A["conf"], trust * best)
        A["t_place"] = tp

    def _spot_evidence(self, ctx: MatchContext, a: str, cams: dict):
        """f(poses, t0, t1) -> ({team: 0..1 how well its centre sat on one of the scoring spots in [t0, t1]},
        {team: "at" | "away" | None (not seen at all then)}). Robot centres come from wide-shot boxes through
        the 3D camera and, for robots named in the REEF close-up, from its boxes."""
        cache = ctx.__dict__.setdefault("_spot_evidence", {})
        if a in cache:
            return cache[a]
        from ..vision import reef3d
        from ..vision.shooters import robot_centre

        teams = list(ctx.match.teams(a))
        wide = cams["wide"]
        rows: dict = {tm: [] for tm in teams}
        for slot, tr in ctx.tracks.items():
            if slot[:-1] != a:
                continue
            for r in tr:
                if r[3] and len(r) > 4 and r[4] is not None:
                    tm = ctx.team_at(slot, r[0])
                    if tm in rows:
                        c = robot_centre(wide, r[4])
                        rows[tm].append((r[0], float(c[0]), float(c[1])))
        centres = {tm: np.array(sorted(v)).reshape(-1, 3) for tm, v in rows.items()}
        rows = {tm: [] for tm in teams}
        cam = cams.get("cam")
        if NODE_CAM and cam is not None:
            bottom = reef3d.PANEL_Y + 370 - 4
            named = self._aux_teams(ctx)
            for (bt, view, x0, y0, x1, y1, *_r), tm in zip(ctx.aux_boxes, named):
                if view != f"{a}_reef" or tm not in rows or x1 - x0 < NODE_CAM_MIN_PX:
                    continue
                if y1 < bottom:  # feet in the picture: where the box meets the carpet
                    c = robot_centre(cam, (x0, y0, x1, y1))
                else:  # cut off by the bottom of the close-up: along its line of sight, as far as its width says
                    _, d = cam.rays([((x0 + x1) / 2, (y0 + y1) / 2)])
                    slant = cam.f * NODE_ROBOT_WIDTH / (x1 - x0)
                    drop = cam.centre[2] - 0.4
                    flat = float(np.sqrt(max(slant ** 2 - drop ** 2, 0.25)))
                    h = d[0, :2] / max(np.linalg.norm(d[0, :2]), 1e-9)
                    c = cam.centre[:2] + flat * h
                if np.isfinite(c).all():
                    rows[tm].append((bt, float(c[0]), float(c[1])))
        near = {tm: np.array(sorted(v)).reshape(-1, 3) for tm, v in rows.items()}

        rows = {tm: [] for tm in teams}
        if NODE_HIDDEN:
            rc = np.asarray(self.field.elements[f"{a}_reef"]["center"], float)
            for slot, tr in ctx.tracks.items():
                if slot[:-1] != a:
                    continue
                for r in tr:
                    if not r[3] and np.hypot(r[1] - rc[0], r[2] - rc[1]) <= NODE_HIDDEN_NEAR:
                        tm = ctx.team_at(slot, r[0])
                        if tm in rows:
                            rows[tm].append((r[0], float(r[1]), float(r[2])))
        held = {tm: np.array(sorted(v)).reshape(-1, 3) for tm, v in rows.items()}

        def score(sources, poses, t0, t1):
            w, where = {}, {}
            for tm in teams:
                best, dmin = 0.0, None
                for P, sigma in sources(tm):
                    if not len(P):
                        continue
                    m = (P[:, 0] >= t0) & (P[:, 0] <= t1)
                    if m.any():
                        d = min(float(np.min(np.hypot(P[m, 1] - q[0], P[m, 2] - q[1]))) for q in poses)
                        best = max(best, float(np.exp(-0.5 * (d / sigma) ** 2)))
                        dmin = d if dmin is None else min(dmin, d)
                w[tm] = best
                where[tm] = None if dmin is None else "away" if dmin > NODE_AWAY_M else "at"
            return w, where

        def at(poses, t0, t1):
            w, where = score(lambda tm: ((centres[tm], NODE_SIGMA), (near[tm], NODE_SIGMA_CAM)), poses, t0, t1)
            if max(w.values(), default=0.0) < 0.5 and any(len(h) for h in held.values()):
                # nobody seen at the branch: a robot the tracker holds behind the REEF may be (a robot seen
                # there always outranks one only assumed there)
                hw, hwhere = score(lambda tm: ((held[tm], NODE_SIGMA_HIDDEN),), poses, t0, t1)
                for tm in teams:
                    if hw[tm] > w[tm]:
                        w[tm] = hw[tm]
                        where[tm] = hwhere[tm] if where[tm] != "at" else "at"
            return w, where

        cache[a] = at
        return at

    def _match_trough(self, ctx: MatchContext, a: str, actions: list[dict]) -> None:
        """Credit L1 scores from coral seen coming to rest in the trough: the robot in front of that REEF
        face at that moment put it there. The official breakdown only counts trough coral, so each L1
        score takes the trough arrival it best follows (scores are tapped in by people and can trail by
        many seconds); arrivals nobody stood at, and scores with no arrival, are left as they were."""
        obs, wide = getattr(ctx, "coral_obs", None), getattr(ctx, "cam3d", None)
        idx = [i for i, A in enumerate(actions) if A["cat"] == "L1"]
        if not TROUGH_CREDIT or not NODE_CREDIT or not obs or wide is None or not idx:
            return
        from scipy.optimize import linear_sum_assignment

        from ..vision import reef3d

        cams = reef3d.views(ctx.match.event_key, a)
        cams["wide"] = wide
        teams = list(ctx.match.teams(a))
        at = self._spot_evidence(ctx, a, cams)
        fills = reef3d.trough_fills(obs, cams, a)
        branch = [(reef3d.LETTERS.index(n["branch"]) // 2, n["t"]) for n in ctx.__dict__.get("_node_fills", {}).get(a, [])
                  if "t" in n]
        fills = [f for f in fills if not any(face == f["face"] and -TROUGH_NODE_S[0] <= f["t"] - t <= TROUGH_NODE_S[1]
                                             for face, t in branch)]
        if not fills:
            return

        def last_at(f):
            pose = lambda *turn: [reef3d.face_pose(a, (f["face"] + k) % 6) for k in turn]  # noqa: E731
            got = None
            looks = [(TROUGH_PRE[0], 0)] + ([(TROUGH_BESIDE, 1, -1)] if TROUGH_BESIDE else []) + [(s, 0) for s in TROUGH_PRE[1:]]
            for pre, *turn in looks:
                w, where = at(pose(*turn), f["t"] - pre, f["t"] + NODE_POST)
                if got is None:
                    got = dict(w), where
                else:
                    got = {tm: max(got[0][tm], w[tm]) for tm in w}, where
                if max(got[0].values(), default=0.0) >= 0.5:
                    break
            return got

        ev = [last_at(f) for f in fills]
        big = 1e6
        auto_end = ctx.clock.auto_end_vt if ctx.clock is not None else None
        cost = np.full((len(idx), len(fills) + len(idx)), TROUGH_UNPAIRED)  # the extra columns: left unpaired
        for r, i in enumerate(idx):
            for c, f in enumerate(fills):
                gap = actions[i]["t"] - f["t"]
                best = max(ev[c][0].values(), default=0.0)
                in_phase = auto_end is None or (f["t"] <= auto_end + reef3d.AUTO_SLACK[1] if actions[i]["phase"] == "auto"
                                                else f["t"] >= auto_end - reef3d.AUTO_SLACK[0])
                auto = actions[i]["phase"] == "auto"
                if best < 0.1 or not in_phase or not (auto or NODE_GAP[0] <= gap <= NODE_LAG_MAX):
                    cost[r, c] = big
                else:
                    near, far = TROUGH_LAG_COST
                    late = near * abs(min(gap, NODE_GAP[1]) - 1.0) + far * max(gap - NODE_GAP[1], 0.0)
                    cost[r, c] = (min(late, TROUGH_AUTO_COST) if auto else late) - NODE_SPOT_GAIN * best
        rows_, cols_ = linear_sum_assignment(cost)
        for r, c in zip(rows_, cols_):
            if c >= len(fills) or cost[r, c] >= big:
                continue
            A, f = actions[idx[r]], fills[c]
            w, where = ev[c]
            A["node"] = {"branch": f["branch"], "level": "L1", "t": round(f["t"], 2), "views": f["views"], "or": [],
                         "timed": "coral", "at_spot": {str(tm): round(v, 2) for tm, v in w.items()}}
            self._credit_spot(ctx, a, teams, A, f["t"], w, where, True, TROUGH_TRUST)
        # An L1 nobody saw land is credited by who was about when it was entered, which says little: a robot
        # seen putting others in this match is the likelier one.
        if TROUGH_HABIT is not None:
            paired = {idx[r] for r, c in zip(rows_, cols_) if c < len(fills) and cost[r, c] < big}
            habit = {tm: TROUGH_HABIT for tm in teams}
            for i in paired:
                w = {tm: actions[i]["node"]["at_spot"].get(str(tm), 0.0) for tm in teams}
                if sum(w.values()) > 0:
                    for tm in teams:
                        habit[tm] += w[tm] / sum(w.values())
            for i in set(idx) - paired:
                p = actions[i]["p"]
                p = {tm: max(p.get(tm, 0.0), TROUGH_UNSURE * sum(p.values())) * habit[tm] for tm in teams}
                if sum(p.values()) > 0:
                    actions[i]["p"] = {tm: v / sum(p.values()) for tm, v in p.items()}

    @staticmethod
    def assign_actions(actions: list[dict], teams: list[int], prior: dict | None = None) -> list[dict[int, float]]:
        """Credit robot actions of one alliance jointly.

        actions: [{"t", "piece" ("coral"/"algae"), "cat", "p": {team: likelihood}}, optional "t_place"].
        A robot carries one piece of a kind at a time, so it can't make two of them within REFRACTORY
        seconds: when two quick coral go on while two robots are at the reef, each robot most likely
        made one. The actions of each piece kind form a chain in time; crediting one robot with
        consecutive pieces closer than REFRACTORY costs a factor exp(-REFRACTORY_COST) (soft: the live
        score sometimes posts a batch), and forward-backward gives each action's credit. prior:
        {team: {cat: weight}} multiplies the likelihoods (event-wide tendencies). Returns per action
        {team: weight} summing to 1.
        """
        if not actions:
            return []
        from itertools import product

        teams = list(teams)
        nt = len(teams)
        if not nt:
            return [{} for _ in actions]
        lik = np.zeros((len(actions), nt))
        for i, A in enumerate(actions):
            p = np.array([A["p"].get(tm, 0.0) for tm in teams], float)
            p = p / p.sum() if p.sum() > 0 else np.full(nt, 1 / nt)
            if prior:
                # A visible placement supplies direct scorer evidence. Event OPR
                # may break weak ties, but cannot overturn a clear observed placement.
                strength = float(np.clip((p.max() - 1 / nt) / (1 - 1 / nt), 0, 1)) if nt > 1 else 1.0
                exponent = 1 - strength if "placed" in A or "launched" in A or "released" in A else 1.0
                p = p * np.array([prior.get(tm, {}).get(A["cat"], 1.0) for tm in teams]) ** exponent
                p = p / p.sum() if p.sum() > 0 else np.full(nt, 1 / nt)
            lik[i] = 0.98 * p + 0.02 / nt  # nothing is ever certain
        post = lik.copy()
        # Compare action times on the same clock. A score post is delayed; using
        # it beside a measured placement can falsely put two quick actions
        # outside the one-piece-at-a-time window.
        tm_of = lambda A: A.get("t_place", A["t"] - PLACE_LAG)  # noqa: E731
        for piece in ("coral", "algae"):
            idx = sorted((i for i, A in enumerate(actions) if A["piece"] == piece), key=lambda i: tm_of(actions[i]))
            if len(idx) < 2:
                continue
            # Scores posted together have no action order. Marginalize joint
            # assignments of each batch, penalizing repeated use of one robot
            # symmetrically. Bound states for unusually large overlay jumps.
            groups = []
            for i in idx:
                if groups and abs(tm_of(actions[i]) - tm_of(actions[groups[-1][0]])) < 0.05 and len(groups[-1]) < 5:
                    groups[-1].append(i)
                else:
                    groups.append([i])
            states, counts, emissions = [], [], []
            for group in groups:
                st = np.array(list(product(range(nt), repeat=len(group))))
                co = np.stack([(st == j).sum(axis=1) for j in range(nt)], axis=1)
                em = np.prod(lik[np.array(group)[None, :], st], axis=1)
                em *= np.exp(-REFRACTORY_COST * np.sum(co * (co - 1) / 2, axis=1))
                states.append(st)
                counts.append(co)
                emissions.append(em / em.sum())
            T = [np.exp(-REFRACTORY_COST * (counts[k] @ counts[k + 1].T))
                 if tm_of(actions[groups[k + 1][0]]) - tm_of(actions[groups[k][-1]]) < REFRACTORY
                 else np.ones((len(states[k]), len(states[k + 1]))) for k in range(len(groups) - 1)]
            fw = [emissions[0]]
            for k in range(1, len(groups)):
                f = (fw[-1] @ T[k - 1]) * emissions[k]
                fw.append(f / f.sum())
            bw = [np.ones(len(states[-1]))]
            for k in range(len(groups) - 2, -1, -1):
                b = T[k] @ (emissions[k + 1] * bw[0])
                bw.insert(0, b / b.sum())
            for k, group in enumerate(groups):
                m = fw[k] * bw[k]
                m /= m.sum()
                for j, i in enumerate(group):
                    post[i] = [m[states[k][:, j] == who].sum() for who in range(nt)]
        # Rapid cycles cannot transfer a clearly witnessed branch score to another robot.
        # Keep ambiguous actions in the joint model, including trough arrivals.
        for i, action in enumerate(actions):
            node = action.get("node", {})
            if not node and action["piece"] == "coral" and lik[i].max() >= .85:
                post[i] = lik[i]
            if node.get("level") not in ("L2", "L3", "L4"):
                continue
            fit = np.array([node["at_spot"].get(str(team), 0.) for team in teams])
            winner = int(fit.argmax())
            if fit[winner] >= .5 and np.count_nonzero(fit >= .35) == 1:
                direct = fit / fit.sum()
                post[i] = .85 * direct + .15 * lik[i]
        return [{tm: float(post[i, k]) for k, tm in enumerate(teams)} for i in range(len(actions))]

    def algae_releases(self, ctx: MatchContext) -> list[dict] | None:
        """Every time a robot was seen holding an algae up and then without it ([{t, slot, x, y}]), from
        the round pieces the wide shot saw and the robots' floor spots (vision/held_pieces.py). None: no
        piece sightings or no solved 3D camera for this match."""
        if getattr(ctx, "_algae_releases", None) is not None:
            return ctx._algae_releases
        from ..vision import held_pieces

        balls, cam = (getattr(ctx, "balls", None) or {}).get("algae"), getattr(ctx, "cam3d", None)
        if balls is None or cam is None or not len(balls):
            return None
        out = []
        for slot, samples in held_pieces.holding(cam, balls, ctx.tracks, ALGAE_RADIUS, exclude=[NET_BOX]).items():
            for t_first, t_last in held_pieces.releases(samples):
                r = ctx.robot_at(slot, t_last)
                if r is not None:
                    out.append({"t": t_last, "slot": slot, "x": float(r[0]), "y": float(r[1]), "held": t_last - t_first})
        ctx._algae_releases = sorted(out, key=lambda e: e["t"])
        return ctx._algae_releases

    def algae_sent(self, ctx: MatchContext) -> list[dict] | None:
        """Every algae seen going into a NET or PROCESSOR: [{t, alliance, cat, by, sure, p}] (alliance = whose goal).
        by: the team that sent it, "human_player", or None when that was not seen. sure: 0..1. p: {team: how
        likely it was each robot of that alliance}, when it was one of them. None: no piece sightings or no
        solved 3D camera for this match."""
        if getattr(ctx, "_algae_sent", None) is not None:
            return ctx._algae_sent
        from ..vision import piece_paths

        balls, cam = (getattr(ctx, "balls", None) or {}).get("algae"), getattr(ctx, "cam3d", None)
        if balls is None or cam is None or not len(balls):
            return None
        goals = piece_paths.Boxes(cam, ALGAE_GOALS, ALGAE_RADIUS)
        stations = piece_paths.Boxes(cam, ALGAE_STATIONS, ALGAE_RADIUS)
        spots = piece_paths.seen_at(ctx.tracks)

        def where(t):  # by team: robots change slots
            return {(slot[:-1], ctx.team_at(slot, t)): xy for slot, xy in spots(t).items()}

        # a human player only gets algae from the other alliance's PROCESSOR scores
        bd = ctx.match.breakdown or {}
        no_throws = {a for a, b in (("red", "blue"), ("blue", "red")) if bd.get(b) and bd[b].get("wallAlgaeCount") == 0}
        out = []
        for e in piece_paths.entries(piece_paths.link(balls, piece_paths.smallest(cam, self.field, ALGAE_RADIUS)), goals,
                                     through=[g for g in ALGAE_GOALS if g[1] == "processor"]):
            had = piece_paths.origins(cam, e["back"], where, stations, ALGAE_RADIUS)
            (a, cat), _ = min(e["goals"].items(), key=lambda g: g[1])
            by, sure, share = None, 0.0, {}
            if cat == "processor":  # any robot can put one in, of either alliance
                near = {}
                for slot in ctx.tracks:
                    who = (slot[:-1], ctx.team_at(slot, e["t"]))
                    d = self._closest(ctx, slot, e["t"] - FED_WINDOW[0], min(e["t_out"], e["t"] + FED_WINDOW[1]),
                                      ALGAE_SPOTS[a, cat])
                    w = np.exp(-d / SOFT_SCALE) if d <= NEAR[cat] + 1.0 else 0.0
                    if who[0] == a and not self._seen(ctx, who[1], e["t"] - 3.0, e["t"] + 0.5):
                        w = max(w, FED_LOST)
                    near[who] = w * (1 + min(had.get(who, 0.0) / SENT_FULL, 1.0)) * (1.0 if who[0] == a else FED_OTHER)
                if near and max(near.values()) > 0:
                    who = max(near, key=near.get)
                    by, sure = who[1], near[who] / sum(near.values())
                    share = {o[1]: w for o, w in near.items() if o[0] == a}
            else:  # a NET: the alliance's own robots, beside it, or its human player
                best = min(e["goals"].values())
                votes = {}
                for (g, _), miss in e["goals"].items():
                    for o, n in had.items():
                        if o == g and g in no_throws:
                            continue
                        if o != g:
                            if o[0] != g:
                                continue
                            slot = ctx.slot_of(o[1], e["t"])
                            n *= np.exp(-self._closest(ctx, slot, e["t"] - FED_WINDOW[0], e["t"], ALGAE_SPOTS[g, cat])
                                        / SOFT_SCALE)
                        votes[(g, "human_player" if o == g else o[1])] = n - SENT_FIT * (miss - best)
                if votes and max(votes.values()) > 0:
                    (a, by), n = max(votes.items(), key=lambda v: v[1])
                    sure = min(n / SENT_FULL, 1.0)
                    share = {o: max(w, 0.0) for (g, o), w in votes.items() if g == a and o != "human_player"}
            out.append({"t": e["t"], "alliance": a, "cat": cat, "by": by, "sure": float(sure),
                        "p": {tm: (w / max(share.values())) ** SENT_SHARPEN for tm, w in share.items()} if by in share else {}})
        ctx._algae_sent = out
        return out

    def _closest(self, ctx: MatchContext, slot: str, t0: float, t1: float, spot) -> float:
        """How near (m) a robot came to a piece of floor ((x0, y0), (x1, y1)) in [t0, t1]."""
        (x0, y0), (x1, y1) = spot
        return min((float(np.hypot(max(x0 - r[1], 0.0, r[1] - x1), max(y0 - r[2], 0.0, r[2] - y1)))
                    for r in self._between(ctx, slot, t0, t1)), default=9e9)

    @staticmethod
    def _between(ctx: MatchContext, slot: str, t0: float, t1: float) -> list:
        tr = ctx.tracks.get(slot, [])
        ts = ctx.__dict__.setdefault("_row_times", {}).setdefault(slot, np.array([r[0] for r in tr]))
        return tr[int(np.searchsorted(ts, t0)):int(np.searchsorted(ts, t1, "right"))]

    def _match_sent(self, ctx: MatchContext, alliance: str, actions: list[dict]) -> bool:
        """Give each decoded NET and PROCESSOR score the algae it was for, and with it who sent that algae."""
        from scipy.optimize import linear_sum_assignment

        sent = self.algae_sent(ctx) if ALGAE_PATHS else None
        if sent is None:
            return False
        teams = list(ctx.match.teams(alliance))
        bd = (ctx.match.breakdown or {}).get(alliance)
        for cat in ("net", "processor"):
            idx = [i for i, A in enumerate(actions) if A["cat"] == cat]
            S = [e for e in sent if (e["alliance"], e["cat"]) == (alliance, cat)]
            official = self.official_counts(bd)["teleop"][cat] if bd else len(idx)
            pairs = []
            if idx and S:
                lag = np.array([[actions[i]["t"] - e["t"] for e in S] for i in idx])
                off = np.abs(lag - SENT_LAG)
                fits = (lag >= PLACE_WINDOW[0]) & (lag <= SENT_LATE)
                cost = np.where(fits, SENT_LAG_COST * off * (1 + off / 100) - SENT_SURE * np.array([e["sure"] for e in S]), 1e3)
                pairs = [(idx[r], S[c]) for r, c in zip(*linear_sum_assignment(cost)) if fits[r, c]]
            alone = sorted(set(idx) - {i for i, _ in pairs}, key=lambda i: actions[i]["conf"])
            for i in alone[:max(0, len(idx) - official)]:
                actions[i]["extra"] = True  # more scores read than there were
            # and scores never read off the overlay, whose algae was seen
            rest = sorted((e for e in S if e["by"] is not None and not any(e is u for _, u in pairs)), key=lambda e: -e["sure"])
            for e in rest[:max(0, official - len(idx))]:
                actions.append({"t": e["t"] + SENT_LAG, "cat": cat, "phase": "teleop", "piece": "algae", "p": {}, "conf": 0.0,
                                "jump": None})
                pairs.append((len(actions) - 1, e))
            for i, e in pairs:
                A = actions[i]
                A["t_place"] = e["t"]
                if e["by"] is None:  # when it went in, but not who sent it
                    A["p"], A["conf"] = self._credit(ctx, alliance, teams, e["t"] + PLACE_LAG, cat)
                    continue
                A["sent"], A["conf"] = {"t": round(e["t"], 2), "by": e["by"]}, 1.0
                if e["by"] in teams:
                    base = A["p"] or {tm: 1 / len(teams) for tm in teams}
                    tot = sum(e["p"].values())
                    A["p"] = {tm: .15 * base.get(tm, 0) + .85 * e["p"].get(tm, 0) / tot for tm in teams}
                else:
                    A["p"], A["nobody"] = {}, e["by"]
        return True

    @staticmethod
    def _shot_counted(L, team: int, paired: list[dict]) -> bool:
        """Did this launch already decide a NET post, by its flight or as the algae its robot let go of?
        paired: the releases that did ({"t", "team"}); the one this launch is gets used up."""
        if NET_LAUNCH == "all":
            return False
        if getattr(L, "kind", None) == "net_shot":
            return True
        lo, hi = NET_LAUNCH_NEAR
        same = [shot for shot in paired if shot["team"] == team and lo <= L.t0 - shot["t"] <= hi]
        if same:
            paired.remove(min(same, key=lambda shot: abs(L.t0 - shot["t"])))
        return bool(same)

    def _match_algae(self, ctx: MatchContext, alliance: str, actions: list[dict]) -> None:
        """Use each observed net shot for one decoded net score, never a processor. A shot is a robot that
        let go of the algae it held up beside its side of the BARGE; without piece sightings, an algae
        seen flying from a robot."""
        sent = self._match_sent(ctx, alliance, actions)
        teams = list(ctx.match.teams(alliance))
        released = self.algae_releases(ctx) if ALGAE_HOLD else None
        if released is not None:
            mid = self.field.length / 2
            candidates = []
            for e in released:
                if not e["slot"].startswith(alliance) or (e["x"] < mid) != (alliance == "blue"):
                    continue
                if abs(e["x"] - mid) > HOLD_NET_NEAR:
                    continue
                team = ctx.team_at(e["slot"], e["t"])
                if team in teams:
                    if sent and any(A.get("sent", {}).get("by") == team and abs(A["t_place"] - e["t"]) <= RELEASE_NEAR
                                    for A in actions):
                        continue  # that algae was followed into a goal
                    far = max(0.0, abs(e["x"] - mid) - HOLD_NET_AT)
                    candidates.append({"t": e["t"], "team": team, "launch": None, "cost": HOLD_FAR_COST * far})
            idx = [i for i, A in enumerate(actions) if A["cat"] == "net" and "t_place" not in A and "extra" not in A]
            for i, shot in self._pair(actions, idx, candidates, late=NET_LAG_MAX):
                A, team = actions[i], shot["team"]
                base = A["p"] or {tm: 1 / len(teams) for tm in teams}
                A["p"] = {tm: .15 * base.get(tm, 0) + .85 * (tm == team) for tm in teams}
                A["conf"] = 1.0
                A["t_place"] = shot["t"]
                A["released"] = {"t": round(shot["t"], 2), "team": team}
            return
        candidates = []
        for L in ctx.launches.get("algae", []):
            slot, distance = self.attribute_launch(ctx, L, alliances=(alliance,))
            if not getattr(L, "rising", True) or distance >= .6:
                slot, _ = self.trace_back(ctx, L, alliances=(alliance,))
            if slot is None:
                continue
            release_t = self.release_time(ctx, L, slot)
            team = ctx.team_at(slot, release_t)
            robot = ctx.robot_at(slot, release_t)
            if team not in teams or robot is None:
                continue
            if self.field.dist_to_element(robot[:2], f"{alliance}_net_zone") > NEAR["net"] + 1:
                continue
            candidates.append({"t": release_t, "team": team, "launch": L})
        idx = [i for i, action in enumerate(actions) if action["cat"] == "net"]
        for i, shot in self._pair(actions, idx, candidates, late=NET_LAG_MAX):
            A, team, L = actions[i], shot["team"], shot["launch"]
            base = A["p"] or {tm: 1 / len(teams) for tm in teams}
            A["p"] = {tm: .15 * base.get(tm, 0) + .85 * (tm == team) for tm in teams}
            A["conf"] = 1.0
            A["t_place"] = shot["t"]
            A["launched"] = {"t": round(shot["t"], 3), "start": L.start, "end": L.end}
            L.robot, L.release_t, L.kind = team, shot["t"], "net_shot"

    def _decode_alliance(self, ctx: MatchContext, a: str, teams: list[int], weights, events) -> None:
        """Decode an alliance's score jumps jointly against the official counts, then credit each
        robot action to the robots at its element (see decode_jumps and assign_actions)."""
        clk = ctx.clock
        bd = (ctx.match.breakdown or {}).get(a)
        need, foul_pts = self.official_tokens(bd, self.official_counts(bd)) if bd else (None, 0)
        jumps, info = [], []
        for t, d in ctx.timeline.deltas(a):
            if not clk.start_vt - 1 < t < clk.teleop_end_vt + 3:
                continue
            allowed = {"net": 4, "processor": 6, "foul2": 2, "foul6": 6}
            if t < clk.auto_end_vt + 4:
                allowed.update({f"auto_{c}": AUTO_VALUES[c] for c in CORAL})
            if t > clk.auto_end_vt - 1:
                allowed.update({f"teleop_{c}": TELE_VALUES[c] for c in CORAL})
            if t < clk.auto_end_vt + 6:
                allowed["leave"] = 3
            if t > clk.teleop_end_vt - 3:
                allowed.update(BARGE_TOKENS)
            near, dwell = self._evidence(ctx, a, teams, t)
            score = {}
            for tok in allowed:
                cat = tok.split("_")[-1]
                if cat in CATS:
                    elem = "reef" if cat.startswith("L") else cat
                    best = min((nr[elem] for nr in near.values()), default=9e9)
                    score[tok] = 1.0 - best / (NEAR[elem] + 1.0) if best <= NEAR[elem] + 1.0 else -3.0
                else:
                    score[tok] = {"leave": 0.6, "foul2": -0.2, "foul6": -0.2}.get(tok, 0.3)
            jumps.append({"points": d, "allowed": allowed, "score": score, "t": t})
            info.append((t, d))
        # The broadcast's algae counter (NET + PROCESSOR) says how many of each jump's actions were algae.
        cdel = ctx.timeline.counter_deltas(f"{a}_algae") if ALGAE_COUNTER else []
        if f"{a}_algae" in getattr(ctx.timeline, "counters", {}) and ALGAE_COUNTER:
            for J in jumps:
                J["algae"] = 0
            for tc, n in cdel:
                near_j = [J for J in jumps if abs(J["t"] - tc) <= 1.0]
                if near_j:
                    min(near_j, key=lambda J: abs(J["t"] - tc))["algae"] += n
        actions = []
        for (t, d), combo in zip(info, self.decode_jumps(jumps, need, foul_pts)):
            phase = "auto" if t <= clk.auto_end_vt + 0.5 else "teleop"
            if combo is None:
                events.append({"t": round(t, 2), "alliance": a, "phase": phase, "points": d, "kind": "unexplained"})
                continue
            for tok in combo:
                cat = tok.split("_")[-1]
                if cat not in CATS:
                    events.append({"t": round(t, 2), "alliance": a, "phase": phase, "points": d, "kind": tok})
                    continue
                ph = tok.split("_")[0] if cat in CORAL else "teleop"
                p, conf = self._credit(ctx, a, teams, t, cat)
                actions.append({"t": t, "cat": cat, "phase": ph, "piece": "coral" if cat in CORAL else "algae",
                                "p": p, "conf": conf, "jump": d})
        self._match_placements(ctx, a, actions)
        self._match_nodes(ctx, a, actions)
        self._match_trough(ctx, a, actions)
        self._match_algae(ctx, a, actions)
        # Vision first: coral seen going onto the reef with no score jump to pair it with (missed overlay
        # read, batched post) still says which robot scored, and its height roughly which level.
        used = {(A["placed"]["elem"], A["placed"]["t"]) for A in actions if "placed" in A}
        for pl in ctx.element_changes:
            if pl["elem"] != f"{a}_reef" or (pl["elem"], pl["t"]) in used or UNMATCHED_W <= 0:
                continue
            if not clk.start_vt <= pl["t"] <= clk.teleop_end_vt:
                continue
            pc, fit = self._placement_credit(ctx, a, teams, pl, True)
            lvl = next(k for k, lo in LEVEL_HEIGHTS if pl["h"] >= lo)
            ph = "auto" if pl["t"] <= clk.auto_end_vt else "teleop"
            for who, share in pc.items():
                weights[ph][who][lvl] += UNMATCHED_W * fit * share
            if pc:
                events.append({"t": round(pl["t"], 2), "alliance": a, "phase": ph, "kind": "coral_seen",
                               "level_guess": lvl, "team": max(pc, key=pc.get),
                               "shares": {str(k): round(v, 2) for k, v in pc.items() if v >= 0.01}, "placed": pl})
        if JOINT_CREDIT:
            prior = self.prior if self.prior is not None else self.event_prior(ctx.match.key, getattr(ctx, "event_matches", []))
            credit = self.assign_actions(actions, teams, (prior or {}).get(a))
        else:
            credit = [A["p"] for A in actions]
        for A, cr in zip(actions, credit):
            if A.get("extra"):
                events.append({"t": round(A["t"], 2), "alliance": a, "phase": A["phase"], "points": A["jump"], "kind": "unexplained"})
                continue
            power = CREDIT_SHARPEN.get(A["piece"], 1.0)
            if power != 1.0 and cr:
                top = max(cr.values())
                tot = sum((v / top) ** power for v in cr.values())
                cr = {who: (v / top) ** power / tot for who, v in cr.items()}
            if "nobody" in A:  # a human player's throw, or a robot of the other alliance: no credit in this one
                cr = {}
            # actions the video says little about weigh little in splitting the official counts
            k = A["conf"] if CONF_WEIGHT else 1.0
            for who, share in cr.items():
                weights[A["phase"]][who][A["cat"]] += share * max(k, 0.05)
            # kept until the human player's NET throws are picked out (then dropped from the output)
            given = {"_w": {who: share * max(k, 0.05) for who, share in cr.items()}} if A["cat"] == "net" else {}
            vals = AUTO_VALUES if A["phase"] == "auto" else TELE_VALUES
            events.append({"t": round(A["t"], 2), "alliance": a, "phase": A["phase"], "points": vals[A["cat"]],
                           "jump": A["jump"], "team": max(cr, key=cr.get) if cr else None, "kind": A["cat"],
                           "shares": {str(k): round(v, 2) for k, v in cr.items() if v >= 0.01},
                           "likelihood": {str(k): round(v, 2) for k, v in A["p"].items() if v >= 0.01},
                           **({"launched": A["launched"]} if "launched" in A else {}),
                           **({"released": A["released"]} if "released" in A else {}),
                           **({"sent": A["sent"]} if "sent" in A else {}),
                           **({"human_player": True} if A.get("nobody") == "human_player" else {}),
                           **({"opponent": A["nobody"]} if A.get("nobody", "human_player") != "human_player" else {}),
                           **({"node": A["node"]} if "node" in A else {}),
                           **({"placed": A["placed"], "placed_views": A["placed_views"]} if "placed" in A else {}),
                           **given})

    def _human_player_net(self, ctx: MatchContext, events: list, weights) -> dict[str, int]:
        """Mark the NET posts each alliance's human player threw (no robot's), take their credit back from
        the robots, and say how many per alliance. The human player only gets algae the other alliance put
        in its PROCESSOR, so at most that many, each posting after a PROCESSOR post that supplied it;
        NET posts no robot was seen letting go of an algae for go first."""
        bd = ctx.match.breakdown or {}
        out = {}
        for a, b in (("red", "blue"), ("blue", "red")):
            out[a] = 0
            if HP_NET == "off":
                continue
            supply = sorted(e["t"] for e in events if e.get("alliance") == b and e.get("kind") == "processor")
            if bd.get(b):
                supply = supply[:bd[b].get("wallAlgaeCount", len(supply))]
            nets = [e for e in events if e.get("alliance") == a and e.get("kind") == "net"]
            seen = [e for e in nets if e.get("human_player")]  # throws followed into the NET
            out[a] = len(seen)
            nets = [e for e in nets if "sent" not in e]
            if not supply or not nets:
                continue
            order = sorted(nets, key=lambda e: ("released" in e or "launched" in e,
                                                max(e.get("shares", {}).values(), default=0.0), e["t"]))
            if HP_NET == "unreleased":
                order = [e for e in order if "released" not in e and "launched" not in e]
            chosen: list = list(seen)

            def feasible(posts):
                # each throw needs its own earlier PROCESSOR post: match in time order, earliest first
                free = list(supply)
                for t in sorted(e["t"] for e in posts):
                    ok = [x for x in free if x + HP_DELAY <= t]
                    if not ok:
                        return False
                    free.remove(ok[0])
                return True

            for e in order:
                if len(chosen) >= len(supply):
                    break
                if feasible(chosen + [e]):
                    chosen.append(e)
            for e in chosen[len(seen):]:
                for who, w in e.get("_w", {}).items():
                    weights[e["phase"]][int(who) if not isinstance(who, int) else who]["net"] -= w
                e.update({"team": None, "shares": {}, "human_player": True})
            out[a] = len(chosen)
        for e in events:
            e.pop("_w", None)
        return out

    @staticmethod
    def official_tokens(bd_a: dict, counts: dict) -> tuple[dict[str, int], int]:
        """Exact number of each decodable action an alliance's score jumps must add up to, and
        the foul points it was awarded (known as points only)."""
        need = {f"auto_{c}": counts["auto"][c] for c in CORAL}
        need.update({f"teleop_{c}": counts["teleop"][c] for c in CORAL})
        need["net"], need["processor"] = counts["teleop"]["net"], counts["teleop"]["processor"]
        need["leave"] = sum(bd_a.get(f"autoLineRobot{i}") == "Yes" for i in (1, 2, 3))
        eg = [bd_a.get(f"endGameRobot{i}", "None") for i in (1, 2, 3)]
        need["park"], need["shallow"], need["deep"] = (eg.count("Parked"), eg.count("ShallowCage"),
                                                       eg.count("DeepCage"))
        return need, int(bd_a.get("foulPoints", 0) or 0)

    @staticmethod
    def decode_jumps(jumps: list[dict], need: dict[str, int] | None, foul_pts: int) -> list[list[str] | None]:
        """Decode every score jump of one alliance into the actions behind it, jointly.

        jumps: [{"points", "allowed": {token: value}, "score": {token: evidence}}], where tokens are
        "auto_L4", "teleop_L2", "net", "processor", "leave", "foul2", "foul6", "park", "shallow",
        "deep" and evidence says how well the robots' positions fit that action. Decoding each
        jump alone confuses equal values (teleop L3 = NET = 4, teleop L2 = LEAVE = 3); here the
        decoded actions must also add up to the official per-category counts, so a +4 that a robot
        at the barge explains as well as one at the reef goes to whichever the official count
        still lacks. Returns per jump the chosen tokens (None = left unexplained).
        """
        from scipy.optimize import Bounds, LinearConstraint, milp

        opts, cols = [], []  # cols: (jump index, tokens, objective)
        for j, J in enumerate(jumps):
            for combo in _decompose(J["points"], J["allowed"]):
                s = sum(J["score"][k] for k in combo) - 1.2 * (len(combo) - 1)
                if J.get("algae") is not None:  # the overlay's algae counter moved by this much
                    s -= ALGAE_MISMATCH * abs(sum(k in ("net", "processor") for k in combo) - J["algae"])
                cols.append((j, combo, s))
            cols.append((j, None, NOTHING))
        if not cols:
            return []
        cats = sorted(need) if need else []
        n_x, n_c = len(cols), len(cats)
        # variables: x (one per option), then under/over slack per category, then foul under/over
        n = n_x + 2 * n_c + 2
        c = np.zeros(n)
        c[:n_x] = [-s for _, _, s in cols]
        c[n_x: n_x + 2 * n_c] = COUNT_SLACK
        c[n_x + 2 * n_c:] = FOUL_SLACK
        A, lo, hi = [], [], []
        for j in range(len(jumps)):
            row = np.zeros(n)
            row[[i for i, (jj, _, _) in enumerate(cols) if jj == j]] = 1
            A.append(row), lo.append(1), hi.append(1)
        for ci, cat in enumerate(cats):
            row = np.zeros(n)
            for i, (_, combo, _) in enumerate(cols):
                row[i] = combo.count(cat) if combo else 0
            row[n_x + 2 * ci], row[n_x + 2 * ci + 1] = 1, -1
            A.append(row), lo.append(need[cat]), hi.append(need[cat])
        if need is not None:
            row = np.zeros(n)
            for i, (_, combo, _) in enumerate(cols):
                row[i] = sum({"foul2": 2, "foul6": 6}.get(k, 0) for k in combo) if combo else 0
            row[n - 2], row[n - 1] = 1, -1
            A.append(row), lo.append(foul_pts), hi.append(foul_pts)
        integ = np.r_[np.ones(n_x), np.zeros(n - n_x)]
        res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=integ,
                   bounds=Bounds(np.zeros(n), np.r_[np.ones(n_x), np.full(n - n_x, np.inf)]),
                   options={"time_limit": 10})
        out: list[list[str] | None] = [None] * len(jumps)
        if res.x is None:
            return out
        for i, (j, combo, _) in enumerate(cols):
            if res.x[i] > 0.5:
                out[j] = combo
        return out

    @staticmethod
    def _shares(near: dict[int, dict[str, float]], team: int, cat: str, dwell=None) -> dict[int, float]:
        """How one explained action is credited. SHARE_MODE "nearest" gives it all to the robot
        nearest the element; "soft" shares it among the robots at the element by closeness,
        so a position error of a few tenths of a metre doesn't flip the whole action; "dwell"
        shares it by how long each robot stayed at the element before the score posted (scoring
        a piece takes a stop there; driving past doesn't)."""
        if SHARE_MODE == "nearest":
            return {team: 1.0}
        elem = "reef" if cat.startswith("L") else cat
        if (SHARE_MODE == "dwell" or (SHARE_MODE == "hybrid" and cat.startswith("L"))) and dwell:
            w = {t: d[elem] for t, d in dwell.items() if d[elem] > 0}
            tot = sum(w.values())
            if tot > 0:
                return {t: v / tot for t, v in w.items()}
        w = {t: np.exp(-d[elem] / SOFT_SCALE) for t, d in near.items() if d[elem] <= NEAR[elem] + 1.0}
        tot = sum(w.values())
        return {t: v / tot for t, v in w.items()} if tot > 0 else {team: 1.0}

    @staticmethod
    def _explain(points: int, vals: dict[str, int], near: dict[int, dict[str, float]], extra: dict[str, int] | None = None):
        """Pick the most plausible (team, category) actions behind a score increase.

        Score jumps also come from things no robot scoring action explains (LEAVE points posted
        at the end of AUTO, opponent fouls, human-player NET shots); those are allowed as
        explanations with a neutral score, so they absorb jumps no robot was positioned for.
        """
        allowed = dict(vals, **(extra or {}))
        best, best_s = None, -1e9
        for combo in _decompose(points, allowed):
            assigned, score = [], 0.0
            for cat in combo:
                if cat in (extra or {}):
                    score += 0.6 if cat == "leave" else -0.2
                    continue
                elem = "reef" if cat.startswith("L") else cat
                cands = sorted(((d[elem], t) for t, d in near.items()), key=lambda x: x[0])
                if not cands or cands[0][0] > NEAR[elem] + 1.0:
                    score -= 3.0  # nobody there: unlikely (or a foul / human player)
                    assigned.append((None, cat))
                    continue
                dist, team = cands[0]
                score += 1.0 - dist / (NEAR[elem] + 1.0)
                assigned.append((team, cat))
            score -= 1.2 * (len(combo) - 1)  # prefer simple explanations (> max per-action score)
            if score > best_s:
                best, best_s = assigned, score
        if best is None or best_s < -1.0:
            return None
        return [(t, c) for t, c in best if t is not None] or None
