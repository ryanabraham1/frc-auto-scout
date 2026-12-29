"""2026 REBUILT.

FUEL is scored into the alliance HUB (1 pt) only while that HUB is active. Hubs alternate
during the four 25 s ALLIANCE SHIFTS: the alliance that scored more FUEL in AUTO is inactive
in SHIFT 1 and 3. Robots may only score from their own ALLIANCE ZONE, so:

  * launch from own ALLIANCE ZONE           -> SHOT at the hub
  * launch from NEUTRAL ZONE / opponent zone -> FEED (passing FUEL back toward the own zone)
  * launch from outside the field at an OUTPOST -> HUMAN PLAYER throw

Exact per-period alliance FUEL counts come from the official score breakdown (hubScore);
per-robot scored FUEL = that count split by each robot's detected shots in the period.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .base import GamePlugin, MatchContext, add_station_evidence, slot_positions_between

PERIODS = ["auto", "transition", "shift1", "shift2", "shift3", "shift4", "endgame"]
TELEOP_BOUNDS = [  # (period, clock_hi, clock_lo) in TELEOP remaining seconds
    ("transition", 140, 130), ("shift1", 130, 105), ("shift2", 105, 80),
    ("shift3", 80, 55), ("shift4", 55, 30), ("endgame", 30, -4),
]
TOWER_PTS_AUTO = {"Level1": 15}
TOWER_PTS_END = {"Level1": 10, "Level2": 20, "Level3": 30}
COLUMN_WEIGHT = 0.3  # release blobs per detected shot (a ball is seen leaving its shooter for ~3 blob frames)
FEED_MIN_DEPTH = 0.5  # m past the zone line: closer launches are shots taken from the line
FEED_SPEED = 1.0  # m/s of image-horizontal speed toward the own zone at release
FEED_ACCURACY = 0.8  # share of own-zone shots that score, for converting release blobs to balls
HISTORY_S = 3.0  # s: a robot that fired with certainty this recently is preferred for nearby launches
HISTORY_BONUS = 0.25  # box widths
SURE_D, SURE_MARGIN = 0.15, 0.5  # a launch is certain when it starts at a detected robot and no other is near
MIN_EVIDENCE = 1.0  # evidence (~ one detected shot) below which the longer volley window is added
VOLLEY_WINDOW = 8.0  # s looked back for shooters when nobody released just before a score
VOLLEY_MIN_EVIDENCE = 3.0  # evidence (~ detected shots) over that window for it to count as a volley
VOLLEY_COUNTS_MADE = True  # tracked makes count towards who was firing in that longer window
TRACE_BACK = 4  # blob frames kept for tracing a ball back to its shooter
RELEASE_SPEED = 3.0  # m/s upward: launched FUEL leaves a shooter at ~8-12 m/s; crowd and hopper motion is slower
SHOT_WINDOW = 3.0  # s before a score increase in which the scoring shot was released
MIN_RISE_M = 0.5  # m a release with no target must climb to count as evidence that its robot is firing
# How much FUEL each robot scores also says who most likely scored an increase the video can't settle:
# each team's fuel OPR from the event's OTHER matches' official totals ((OPR + PRIOR_K) ** PRIOR_ALPHA,
# never this match) weighs its share of every increase. A lone seen shooter keeps the whole increase.
# Off (0), like 2025: attribution stays vision only; scripts/eval2026.py measures what it would change.
PRIOR_ALPHA, PRIOR_K = 0.0, 20.0
PRIOR_MIN_MATCHES = 12  # other matches with official breakdowns needed before the prior is used
COUNT_LAG = 1.0  # s between release and the hub sensor counting the FUEL
START_SLACK = 1.0  # s: the start worked out from the broadcast clock runs late; FUEL enters HUBs up to this much before it
TRACE_ARCS = True  # every flight without a seen release is run back along its arc to its shooter
SPLIT_BY = "live"  # "live": each score increase by who fired just before it | "made": tracked makes per period
# An increase nobody was seen firing before used to go to robots in their zone, weighted toward the HUB.
# Robots shoot from anywhere in their zone, so that is a guess: now the increase is left out of the
# live weights and the period's official count is split by the FUEL actually seen leaving robots.
POSITION_FALLBACK = False
HUB_LINK = True  # FUEL into a HUB is linked among that HUB's alliance only (hub_shooter)
# With measured flights (vision/fuel_flights.py) every ball has its robot and the moment it fell into the HUB. The score
# follows some time later (the HUB counts, the broadcast draws): how long is found for each match.
COUNT_LAGS = np.arange(0.0, 4.01, 0.1)  # s
ENTRY_SPREAD = (0.5, 1.2, 3.0)  # s between a ball's entry and its point around that lag; the next one when nobody's fits
ENTRY_LEAST = 0.5  # balls that must fit
MEASURED_SHARE = 0.5  # of a period's official count that flights must explain for all of it to be shared out like them
LINK_LOOSE, LINK_MARGIN = 1.5, 0.5  # box widths: a clearly-closest robot's stale box may be this far off
HIDDEN_MIN_S = 1.0  # s a robot must be unseen on both sides of a moment to count as hidden then
HIDDEN_REACH_M = 3.5  # m from a HUB within which a robot that drops out of sight went behind it
SIGHTING_S = 5.0  # s: an undetected shooter is the robot seen at the release spot within this long
STREAM_S, STREAM_PX, STREAM_MAJORITY = 1.0, 40.0, 0.6  # a stream: releases this close; its robot: this share


def period_of(ctx: MatchContext, vt: float) -> str | None:
    phase, rem = ctx.match_time(vt)
    if phase == "auto":
        return "auto"
    if phase == "pre":
        return "auto" if ctx.clock.start_vt - vt <= START_SLACK else None
    if phase == "pause":
        return "auto" if vt - ctx.clock.auto_end_vt < 3 else None  # auto FUEL still counting
    if phase in ("teleop", "post"):
        if phase == "post":
            return "endgame" if vt - ctx.clock.teleop_end_vt < 3.5 else None
        for name, hi, lo in TELEOP_BOUNDS:
            if lo < rem <= hi:
                return name
    return None


def hub_active(period: str, alliance: str, auto_winner: str | None) -> bool | None:
    if period in ("auto", "transition", "endgame"):
        return True
    if auto_winner is None:
        return None
    first_inactive = auto_winner  # auto winner's hub is inactive in SHIFT 1 and 3
    inactive = first_inactive if period in ("shift1", "shift3") else ("red" if first_inactive == "blue" else "blue")
    return alliance != inactive


def drawn_arc(L) -> dict:
    """A measured flight for the events, as the replay draws it: seconds in the air, from where and to where (x, y, z in
    cm), and whether it went into the HUB (null: not shot at one)."""
    a = L.arc
    return {"arc": [round(a["end"] - a["t"], 2), *(round(100 * v) for v in (*a["p"], *a["to"])),
                    int(a["in"] >= 0.5) if a["at_hub"] else None]}


def landing_point(ctx: MatchContext, L):
    """Estimated floor landing point (field meters) of a launch, or None if it can't be told.

    Fits the visible flight (x(t), y(t) quadratics in image px) and follows it past the apex
    until it is back down to about the release height (pieces leave a robot ~0.5 m up), then
    maps that image point to the floor.
    """
    if getattr(L, "arc", None):
        return np.array(L.arc["to"][:2])
    P = np.array([(p[0], p[1], p[2]) for p in L.pts], float)
    if len(P) < 4:
        return None
    t = P[:, 0] - P[0, 0]
    cx = np.polyfit(t, P[:, 1], 2 if len(P) >= 6 else 1)
    cy = np.polyfit(t, P[:, 2], 2)
    if cy[0] <= 0:  # no downward curvature: can't extrapolate a landing
        return None
    ppm = ctx.cal.px_per_meter(tuple(P[0, 1:3]))
    y_land = P[0, 2] + 0.45 * ppm
    t_apex = max(0.0, -cy[1] / (2 * cy[0]))
    ts = np.linspace(t_apex, t[-1] + 2.5, 200)
    ys = np.polyval(cy, ts)
    k = np.nonzero(ys >= y_land)[0]
    if not len(k):
        return None
    tl = ts[k[0]]
    return ctx.cal.to_field([(np.polyval(cx, tl), np.polyval(cy, tl))])[0]


class Rebuilt2026(GamePlugin):
    year = 2026
    launch_pieces = {"fuel": ((18, 90, 110), (38, 255, 255))}
    metric_defs = [
        {"key": "fuel_scored", "label": "Fuel scored", "group": "Scoring"},
        {"key": "fuel_scored_auto", "label": "Auto fuel", "group": "Scoring"},
        {"key": "fuel_scored_teleop", "label": "Teleop fuel", "group": "Scoring"},
        {"key": "fuel_shot", "label": "Fuel shot (detected)", "group": "Scoring"},
        {"key": "est_accuracy", "label": "Est. accuracy %", "group": "Scoring"},
        {"key": "inactive_shots", "label": "Shots at inactive hub", "group": "Scoring"},
        {"key": "fuel_fed", "label": "Fuel fed", "group": "Feeding"},
        {"key": "fuel_fed_raw", "label": "Fuel fed (detected)", "group": "Feeding"},
        {"key": "feed_from_opp_zone", "label": "Fed from opp. zone", "group": "Feeding"},
        {"key": "auto_tower", "label": "Auto tower", "group": "Tower"},
        {"key": "endgame_tower", "label": "Endgame tower", "group": "Tower"},
        {"key": "tower_points", "label": "Tower pts", "group": "Tower"},
        {"key": "pct_alliance_zone", "label": "% time own zone", "group": "Positioning"},
        {"key": "pct_neutral_zone", "label": "% time neutral", "group": "Positioning"},
        {"key": "pct_opp_zone", "label": "% time opp. zone", "group": "Positioning"},
        {"key": "points_contributed", "label": "Points contributed", "group": "Summary"},
    ]

    def is_feed(self, ctx: MatchContext, L, alliance: str, robot) -> bool:
        land = landing_point(ctx, L)
        own = self.field.zones[f"{alliance}_alliance"]
        if land is not None and -1.5 <= land[1] <= self.field.width + 1.5:
            # landing on the own side of the zone line (past the wall counts: calibration error)
            return land[0] <= own[2] + 0.3 if alliance == "blue" else land[0] >= own[0] - 0.3
        # Landing not visible (arc left the frame): accept only a long flight toward the own zone.
        if robot is None or len(L.pts) < 3:
            return False
        a = ctx.cal.to_field([L.pts[0][1:3], L.pts[-1][1:3]])
        toward = (a[1][0] - a[0][0]) * (1 if alliance == "red" else -1)
        return toward > 2.0

    def zone_for(self, alliance: str, p) -> str:
        z = self.field.zone_of(p)
        if z == f"{alliance}_alliance":
            return "own"
        if z == "neutral":
            return "neutral"
        if z is None:
            return "off"
        return "opp"

    def outpost_alliance(self, ctx: MatchContext, launch) -> str | None:
        """If a launch starts off-field next to an OUTPOST, return that outpost's alliance."""
        f = ctx.cal.to_field([launch.start])[0]
        if self.field.in_field(f, 0.2):
            return None
        for a in ("red", "blue"):
            if np.linalg.norm(f - self.field.element_center(f"{a}_outpost")) < 3.0:
                return a
        return None

    def analyze(self, ctx: MatchContext) -> dict:
        m = ctx.match
        bd = m.breakdown or {}
        teams = {a: m.teams(a) for a in ("red", "blue")}
        slot_team = ctx.identity
        auto_winner = None
        if bd:
            ra = bd["red"]["hubScore"]["autoCount"]
            ba = bd["blue"]["hubScore"]["autoCount"]
            if ra != ba:
                auto_winner = "red" if ra > ba else "blue"
            else:  # tie: FMS picked randomly -> infer from which hub counted nothing in SHIFT 1
                if bd["red"]["hubScore"]["shift1Count"] == 0 and bd["blue"]["hubScore"]["shift1Count"] > 0:
                    auto_winner = "red"
                elif bd["blue"]["hubScore"]["shift1Count"] == 0 and bd["red"]["hubScore"]["shift1Count"] > 0:
                    auto_winner = "blue"

        events = []
        shots = defaultdict(lambda: defaultdict(float))  # team -> period -> pieces
        made = defaultdict(lambda: defaultdict(float))  # team -> period -> pieces seen entering own hub
        have_targets = any(getattr(L, "target", None) for L in ctx.launches.get("fuel", []))
        inactive = defaultdict(float)
        feeds = defaultdict(lambda: defaultdict(float))
        feed_opp = defaultdict(float)
        knocked = defaultdict(float)
        hp_shots = defaultdict(lambda: defaultdict(float))  # alliance -> period -> pieces
        unattributed = 0.0
        shot_log = []  # (t0, team or "HP", alliance, pieces, made) for time-local attribution
        hub_zone = self.hub_top_zone(ctx)
        launches = ctx.launches.get("fuel", [])
        measured = any(getattr(L, "arc", None) for L in launches)  # flights in metres, each with its robot
        shooter_of = {} if measured else self.history_shooters(ctx, launches, hub_zone)
        from ..vision.flight_fragments import join_hub_fragments
        joined = None
        if not measured:
            launches, joined = join_hub_fragments(launches, hub_zone, shooter_of, ctx.cal.view[2] / 1920)
        if joined:
            shooter_of = self.history_shooters(ctx, launches, hub_zone)
            ctx.notes.append(f"Joined {len(joined)} rising releases to hub-entry fragments (counted once).")
        hub_links = self.link_hub_flights(ctx, launches, shooter_of, hub_zone) if HUB_LINK and not measured else {}
        for L in launches:
            period = period_of(ctx, L.entry_t if L.entry_t is not None else L.t0 + COUNT_LAG)
            if period is None:
                continue
            into_hub = bool(L.target and L.target.endswith("_hub"))
            at_hub = not measured and hub_zone(np.array([L.start[0]]), np.array([L.start[1]]))[0]
            if at_hub and not (TRACE_ARCS and into_hub):
                continue  # first seen at a HUB's top: FUEL bouncing off or dropping in, not a release
            rising = getattr(L, "rising", True)
            if measured:
                slot = L.arc["slot"]
                if slot.startswith("HP_"):
                    hp_shots[slot[3:]][period] += L.n_pieces
                    events.append({"t": round(L.release_t, 2), "period": period, "n": round(L.n_pieces, 2),
                                   "start": [round(v) for v in L.start], "end": [round(v) for v in L.end],
                                   "kind": "human_player", "alliance": slot[3:], "made": into_hub,
                                   "entry_t": round(L.entry_t, 3) if L.entry_t is not None else None, **drawn_arc(L)})
                    L.kind = "human_player"
                    continue
            elif into_hub and HUB_LINK:
                # only the HUB's own alliance can have shot FUEL into it
                slot = hub_links.get(id(L))
            else:
                # a release must be right at a robot's top: looser matches pick up crowd motion
                # and the overlay above far-side robots; ties go to whoever was already firing
                slot = shooter_of.get(id(L)) if rising and not at_hub else None
                if slot is None and (TRACE_ARCS or (into_hub and not rising)):
                    # release not seen (ascent hidden inside a volley, or first seen mid-air): run the
                    # arc back to the robot it came out of
                    slot, _ = self.trace_back(ctx, L, alliances=(L.target[:-4],) if into_hub else ("red", "blue"))
            ev = {"t": round(L.t0, 2), "period": period, "n": round(L.n_pieces, 2),
                  "start": [round(v) for v in L.start], "end": [round(v) for v in L.end], **(drawn_arc(L) if measured else {})}
            if slot is None:
                if into_hub:
                    # Keep a real tracked entry visible even when its shooter is
                    # occluded. Do not silently erase these balls from review.
                    ev.update(kind="unattributed_shot", alliance=L.target[:-4], made=True)
                    unattributed += L.n_pieces
                    events.append(ev)
                    continue
                if at_hub or not rising:
                    continue
                hp = self.outpost_alliance(ctx, L)
                if hp:
                    hp_shots[hp][period] += L.n_pieces
                    shot_log.append((L.t0, "HP", hp, L.n_pieces, False))
                    ev.update(kind="human_player", alliance=hp)
                    events.append(ev)
                else:
                    unattributed += L.n_pieces
                continue
            alliance = slot[:-1]
            release_t = L.release_t if measured else self.release_time(ctx, L, slot)
            L.release_t = release_t
            team = ctx.team_at(slot, release_t)
            if team not in teams[alliance]:
                unattributed += L.n_pieces
                continue
            L.robot = team
            r = ctx.robot_at(slot, release_t)
            ev.update(t=round(release_t, 2), first_seen=round(L.t0, 2),
                      entry_t=round(L.entry_t, 3) if L.entry_t is not None else None)
            zone = self.zone_for(alliance, r[:2]) if r else "own"
            is_made = getattr(L, "target", None) == f"{alliance}_hub"
            if measured and L.arc["at_hub"]:
                zone = "own"  # it went at the HUB: a shot, wherever on the line the robot stood
            ev.update(team=team, alliance=alliance, zone=zone, robot_xy=[round(r[0], 2), round(r[1], 2)] if r else None)
            # A tracked entry is a shot, including when its release is hidden.
            # The track's floor position can be an interpolation or a partially
            # occluded box projected onto the carpet. It must not turn a ball
            # entering the HUB into a knocked piece/feed and erase its credit.
            # Keep that position/zone for review; live score deltas still bound
            # the amount of credit supported by this entry.
            if is_made or zone == "own":
                active = hub_active(period, alliance, auto_winner)
                if active is False:
                    inactive[team] += L.n_pieces
                    ev["kind"] = "shot_inactive"
                else:
                    shots[team][period] += L.n_pieces
                    ev["kind"] = "shot"
                    if is_made:
                        made[team][period] += L.n_pieces
                        ev["made"] = True
                    if is_made or self._climbed(ctx, L, r):
                        shot_log.append((release_t, team, alliance, L.n_pieces, is_made, L.entry_t))
            else:
                # A FEED is a piece *shot* from the neutral/opponent zone that lands in the robot's
                # own ALLIANCE ZONE. Pieces knocked up while a robot drives through a pile land
                # nearby (or go elsewhere) and are not feeds.
                if self.is_feed(ctx, L, alliance, r):
                    feeds[team][period] += L.n_pieces
                    if zone == "opp":
                        feed_opp[team] += L.n_pieces
                    ev["kind"] = "feed"
                else:
                    knocked[team] += L.n_pieces
                    ev["kind"] = "knocked"
            events.append(ev)
            L.kind, L.zone = ev["kind"], zone

        # Zone occupancy (for positioning stats and as fallback weights).
        zone_time = defaultdict(lambda: defaultdict(float))  # team -> zone -> seconds
        zone_time_period = defaultdict(lambda: defaultdict(float))  # team -> period -> secs in own zone
        for slot, tr in ctx.tracks.items():
            alliance = slot[:-1]
            for i in range(1, len(tr)):
                t, x, y = tr[i][0], tr[i][1], tr[i][2]
                team = ctx.team_at(slot, t)
                dt = min(tr[i][0] - tr[i - 1][0], 0.5)
                per = period_of(ctx, t)
                if per is None:
                    continue
                z = self.zone_for(alliance, (x, y))
                zone_time[team][z] += dt
                if z == "own":
                    zone_time_period[team][per] += dt

        # Split official per-period hub counts among robots (+ human player).
        live = {}
        columns = None if measured else self.column_activity(ctx)
        lag = self.count_lag(ctx, launches) if measured else None
        prior = self.event_prior(ctx.match.key, getattr(ctx, "event_matches", [])) if PRIOR_ALPHA > 0 else None
        for a in ("red", "blue"):
            live[a], credit = (self.entry_weights(ctx, a, teams[a], launches, lag) if measured else
                               self.live_weights(ctx, a, teams[a], shot_log, columns, prior))
            events += credit
        scored = defaultdict(lambda: defaultdict(int))
        source = "breakdown" if bd else "overlay"
        alliance_summary = {}
        for a in ("red", "blue"):
            hs = bd.get(a, {}).get("hubScore", {}) if bd else {}
            tot_raw = tot_off = 0.0
            unassigned = {}
            for per in PERIODS:
                official = hs.get(f"{per}Count")
                if official is None:
                    official = self._overlay_count(ctx, a, per)
                # Evidence: pieces seen dropping into the hub count fully; other shots partially
                # (make detection misses some, e.g. when the opening is occluded).
                if live[a] is not None and SPLIT_BY != "made":
                    weights = {t: live[a][t][per] for t in teams[a]}
                    weights["HP"] = live[a]["HP"][per]
                elif have_targets:
                    weights = {t: made[t][per] + 0.3 * (shots[t][per] - made[t][per]) for t in teams[a]}
                    weights["HP"] = hp_shots[a][per]
                else:
                    weights = {t: shots[t][per] for t in teams[a]}
                    weights["HP"] = hp_shots[a][per]
                if live[a] is not None and SPLIT_BY != "made":
                    # Live weights already count credited score increments. Do
                    # not stretch one observed make to cover every unexplained
                    # ball in the period during final official reconciliation.
                    supported = min(official or 0, sum(weights.values()))
                    if measured and supported >= MEASURED_SHARE * (official or 0):
                        supported = official or 0  # the score was read a little short: the same robots shot the rest
                    split = self.proportional_split(supported, weights)
                else:
                    fallback = {t: zone_time_period[t][per] for t in teams[a]}
                    split = self.proportional_split(official or 0, weights, fallback)
                unassigned[per] = max(int(official or 0) - sum(split.values()), 0)
                for k, v in split.items():
                    scored[k][per] = v
                tot_raw += sum(shots[t][per] for t in teams[a]) + hp_shots[a][per]
                if hub_active(per, a, auto_winner) is not False:
                    tot_off += official or 0
            det_made = sum(made[t][p] for t in teams[a] for p in PERIODS)
            alliance_summary[a] = {
                "official_fuel": int(tot_off), "detected_shots": round(tot_raw, 1),
                "detected_made": round(det_made, 1),
                "made_ratio": round(det_made / tot_off, 2) if tot_off else None,
                "detection_ratio": round(tot_raw / tot_off, 2) if tot_off else None,
                "hp_fuel_scored": int(sum(scored["HP"][p] for p in PERIODS)) if a else 0,
                "unattributed_fuel": sum(unassigned.values()),
                "unattributed_fuel_by_period": unassigned,
                "auto_winner": auto_winner == a,
                "unattributed_launches": round(unattributed, 1),
            }
            scored.pop("HP", None)

        # Feeds from release evidence: release blobs seen while a robot was in the NEUTRAL or the
        # opponent's zone, converted to balls with this match's own-zone ratio of officially counted
        # FUEL to release blobs (scored FUEL is a share of shots, hence the accuracy allowance).
        ctimes, csum = columns if columns else (None, {})
        own_blobs = sum(float(c[-1]) for c in csum.values() if len(c))
        off_fuel = sum(alliance_summary[a]["official_fuel"] for a in ("red", "blue"))
        balls_per_blob = float(np.clip(off_fuel / FEED_ACCURACY / own_blobs, 0.05, 1.0)) if own_blobs > 50 else 0.0
        feed_blobs = getattr(self, "feed_blobs", {})
        if balls_per_blob:  # feed events for the timeline / annotated video, one per robot-second
            for e in events:  # whole tracked flights stay listed, but the release count is the feed tally
                if e.get("kind") == "feed":
                    e["kind"] = "feed_flight"
            buckets = defaultdict(float)
            for t, team, a, c in getattr(self, "feed_log", []):
                buckets[(int(t), team, a)] += c
            for (t, team, a), c in sorted(buckets.items()):
                n = c * balls_per_blob
                if n >= 0.5:
                    events.append({"t": float(t), "kind": "feed", "team": team, "alliance": a, "n": round(n, 2),
                                   "period": period_of(ctx, t), "by": "release"})

        teams_out = {}
        for a in ("red", "blue"):
            hs_tot = alliance_summary[a]
            # detection recall correction for feeds (shots/official fuel); bounded
            ratio = hs_tot["detection_ratio"]
            k = float(np.clip(1.0 / ratio, 0.25, 2.5)) if ratio and not measured else 1.0  # measured flights are balls
            for i, team in enumerate(teams[a]):
                st = i + 1
                at = bd.get(a, {}).get(f"autoTowerRobot{st}", "None") if bd else "Unknown"
                et = bd.get(a, {}).get(f"endGameTowerRobot{st}", "None") if bd else "Unknown"
                tower_pts = TOWER_PTS_AUTO.get(at, 0) + TOWER_PTS_END.get(et, 0)
                fuel_auto = scored[team]["auto"]
                fuel_tele = sum(scored[team][p] for p in PERIODS[1:])
                zt = zone_time[team]
                ztot = sum(zt.values()) or 1.0
                fed_raw = sum(feeds[team].values())
                fb = feed_blobs.get(team, {})
                fed_released = sum(fb.values()) * balls_per_blob
                teams_out[team] = {
                    "alliance": a, "station": st,
                    "fuel_scored": fuel_auto + fuel_tele,
                    "fuel_scored_auto": fuel_auto, "fuel_scored_teleop": fuel_tele,
                    "fuel_scored_by_period": {p: scored[team][p] for p in PERIODS},
                    "fuel_shot": round(sum(shots[team].values()), 1),
                    "fuel_made_seen": round(sum(made[team].values()), 1),
                    "est_accuracy": round(100 * (fuel_auto + fuel_tele) / sum(shots[team].values()))
                    if sum(shots[team].values()) >= 3 else None,
                    "fuel_shot_by_period": {p: round(shots[team][p], 1) for p in PERIODS},
                    "inactive_shots": round(inactive[team], 1),
                    "fuel_fed_raw": round(fed_raw, 1),
                    # whole flights tracked into the own zone miss most long lobs; releases from the
                    # neutral/opponent zone catch them, so the larger of the two estimates is used
                    "fuel_fed": int(round(max(fed_raw * k, fed_released))),
                    "fuel_fed_released": round(fed_released, 1),
                    "fuel_fed_by_period": {p: round(max(feeds[team][p] * k, fb.get(p, 0.0) * balls_per_blob), 1)
                                           for p in PERIODS},
                    "feed_from_opp_zone": int(round(feed_opp[team] * k)),
                    "knocked_pieces": round(knocked[team], 1),
                    "auto_tower": at, "endgame_tower": et, "tower_points": tower_pts,
                    "pct_alliance_zone": round(100 * zt["own"] / ztot),
                    "pct_neutral_zone": round(100 * zt["neutral"] / ztot),
                    "pct_opp_zone": round(100 * zt["opp"] / ztot),
                    "points_contributed": fuel_auto + fuel_tele + tower_pts,
                }
        return {"teams": teams_out, "alliances": alliance_summary, "events": events,
                "auto_winner": auto_winner, "count_source": source}

    def column_activity(self, ctx: MatchContext):
        """FUEL leaving each robot's shooter, per blob frame: (times, {slot: cumulative counts}).

        Inside a dense volley single balls can't be followed (identical pieces a few cm apart get
        linked to each other), but every ball of a volley leaves its shooter fast and upward.
        Moving-FUEL blobs are linked to their nearest blob in the previous blob frame to get a
        velocity; a blob counts as a release when it is in the zone just above a robot (from its
        top to ~1.6 robot heights up), moving up at launch speed (> RELEASE_SPEED m/s). Each such
        blob goes to the one robot whose release zone it is nearest, so a ball shot over a
        teammate is not credited twice, and the crowd above far-side robots (slow, not launched)
        and pieces falling into hoppers or the HUB (moving down) never count."""
        from scipy.spatial import cKDTree

        self.feed_blobs = defaultdict(lambda: defaultdict(float))  # team -> period -> release blobs
        self.feed_log = []  # (t, team, alliance, blobs) for the event list
        B = ctx.blobs.get("fuel")
        if B is None or not len(B) or ctx.blob_view is None:
            return None, {}
        order = np.argsort(B[:, 0], kind="stable")
        B = B[order]
        T = B[:, 0]
        X, Y = B[:, 1] + ctx.blob_view[0], B[:, 2] + ctx.blob_view[1]
        times, starts = np.unique(T, return_index=True)
        ends = np.r_[starts[1:], len(T)]
        slots = list(ctx.tracks)
        counts = {slot: np.zeros(len(times)) for slot in slots}
        # FUEL dropping into a HUB, or bouncing back up off its rim, passes right over robots parked
        # against it: nothing in the HUB-top zone is a release
        keep = ~self.hub_top_zone(ctx)(X, Y)
        prev_tree, prev_t, prev_xy = None, None, None
        zones_at = self._release_zones(ctx, slots, times)
        hist = []  # (t, xy, tree) of the last few blob frames, to trace balls back to where they started
        for k in range(len(times)):
            sel = keep[starts[k]: ends[k]]
            xy = np.stack([X[starts[k]: ends[k]][sel], Y[starts[k]: ends[k]][sel]], 1)
            tree = cKDTree(xy) if len(xy) else None
            if prev_tree is not None and tree is not None and 0 < times[k] - prev_t < 0.1:
                dt = times[k] - prev_t
                zones = zones_at[k]
                if zones:
                    # velocity from the nearest blob one frame back (within a fast ball's travel)
                    vmax = max(z[5] for z in zones) * 25.0 * dt
                    d, j = prev_tree.query(xy, distance_upper_bound=vmax)
                    ok = np.isfinite(d)
                    vx = np.full(len(xy), 0.0)
                    vy = np.full(len(xy), 0.0)
                    vx[ok] = (xy[ok, 0] - prev_xy[j[ok], 0]) / dt
                    vy[ok] = (xy[ok, 1] - prev_xy[j[ok], 1]) / dt
                    best = np.full(len(xy), -1)
                    best_d = np.full(len(xy), np.inf)
                    for zi, (slot, x0, y0, x1, y1, ppm, *_z) in enumerate(zones):
                        w, h = x1 - x0, max(y1 - y0, 0.5 * (x1 - x0))
                        cx = 0.5 * (x0 + x1)
                        inside = ((np.abs(xy[:, 0] - cx) < 0.7 * w) & (xy[:, 1] < y0 + 0.15 * h)
                                  & (xy[:, 1] > y0 - 1.6 * h) & (vy < -RELEASE_SPEED * ppm))
                        if inside.any():  # it must have come out of this robot, not flown in over it
                            inside[inside] = self._from_robot(xy[inside], hist, x0, y0, x1, y1, vmax)
                        dd = np.hypot((xy[:, 0] - cx) / w, (xy[:, 1] - y0) / h)
                        take = inside & (dd < best_d)
                        best[take], best_d[take] = zi, dd[take]
                    for zi, (slot, *_r, ppm, own, home, away) in enumerate(zones):
                        mine = best == zi
                        if own:  # FUEL only scores when shot from the ALLIANCE ZONE
                            counts[slot][k] = np.count_nonzero(mine)
                        elif home and away >= FEED_MIN_DEPTH:
                            # a FEED: launched from well inside the NEUTRAL / opponent zone and heading
                            # back toward the robot's own ALLIANCE ZONE (where it has to land)
                            c = np.count_nonzero(mine & (vx * home > FEED_SPEED * ppm))
                            if c:
                                team = ctx.team_at(slot, times[k])
                                self.feed_blobs[team][period_of(ctx, times[k]) or "teleop"] += c
                                self.feed_log.append((float(times[k]), team, slot[:-1], c))
            prev_tree, prev_t, prev_xy = tree, times[k], xy
            hist = (hist + [(times[k], xy, tree)])[-TRACE_BACK:]
        return times, {slot: np.cumsum(c) for slot, c in counts.items()}

    def _release_zones(self, ctx: MatchContext, slots: list, times: np.ndarray) -> list[list[tuple]]:
        """For each blob frame, the robots on the field: (slot, its box, pixels per metre there, in its own zone?,
        the way home on screen (_home_dirs), metres from its own zone). Worked out per robot for the whole match at once."""
        out = [[] for _ in times]
        for slot in slots:
            rows = ctx.rows(slot)
            if rows is None:
                continue
            a = slot[:-1]
            i = rows.nearest(times)
            known, x0, y0, x1, y1, _ = rows.boxes_at(times)
            place = {j: (self.zone_for(a, p), self._dist_from_own_zone(a, p))
                     for j in np.unique(i[known]) for p in (rows.track[j][1:3],)}
            home = self._home_dirs(ctx, a, x0, x1, y1)
            for k in np.flatnonzero(known):
                zone, away = place[i[k]]
                if zone != "off":
                    # a seen box goes on as the plain numbers it is: the FUEL is held in float32, and numpy compares
                    # that with a plain number in float32 but with its own float64 in float64, which moves a ball
                    # right on a box's edge to the other side
                    box = rows.track[i[k]][4] if rows.seen[i[k]] else (x0[k], y0[k], x1[k], y1[k])
                    out[k].append((slot, *box, float(rows.ppm[i[k]]), zone == "own", float(home[k]), away))
        return out

    @staticmethod
    def _from_robot(pts, hist, x0, y0, x1, y1, step):
        """Which of these ball positions trace back (nearest blob, frame by frame) to inside the robot's
        box within the last few frames. A ball shot by a teammate, or bouncing off the HUB, is moving up
        over a robot too, but it was never inside it."""
        w, h = x1 - x0, y1 - y0
        out = np.zeros(len(pts), bool)
        cur = pts.copy()
        alive = np.ones(len(pts), bool)
        for _t, xy, tree in reversed(hist[:-1] if hist else []):
            if tree is None or not alive.any():
                break
            d, j = tree.query(cur[alive], distance_upper_bound=step)
            idx = np.nonzero(alive)[0]
            found = np.isfinite(d)
            alive[idx[~found]] = False
            cur[idx[found]] = xy[j[found]]
            p = cur[idx[found]]
            hit = (p[:, 0] > x0 - 0.15 * w) & (p[:, 0] < x1 + 0.15 * w) & (p[:, 1] > y0 - 0.25 * h) & (p[:, 1] < y1)
            out[idx[found][hit]] = True
        # first sighting already above the box (fast release, or one missed frame): accept if it is
        # within one box height of the robot's top and directly over it
        first = ~out & ~alive
        out |= first & (np.abs(pts[:, 0] - 0.5 * (x0 + x1)) < 0.5 * w) & (pts[:, 1] > y0 - 1.0 * h)
        return out

    def history_shooters(self, ctx: MatchContext, launches, hub_zone) -> dict[int, str | None]:
        """Shooter slot of every rising launch, using each robot's recent firing history.

        Pass 1: launches whose nearest robot is detected right there (and clearly nearer than any
        other) are certain; they mark that robot as firing at that moment. Pass 2: every launch is
        scored by distance, minus a bonus for robots that fired with certainty within HISTORY_S s,
        and an estimated (not detected) box costs less for such a robot: when a shooter's detection
        drops out mid-volley, its estimated position plus its history keep the volley its own, rather
        than handing it to a detected robot nearby that never fired."""
        cand, direct = {}, {}
        sure = defaultdict(list)  # slot -> times of certain launches
        bounce = self.hub_bounce(ctx)
        for L in launches:
            if not getattr(L, "rising", True) or hub_zone(np.array([L.start[0]]), np.array([L.start[1]]))[0]:
                continue
            if bounce(L):
                continue
            ds = self.launch_distances(ctx, L)
            if not ds:
                continue
            cand[id(L)] = (L.t0, ds)
            # A release at one measured robot's top beats another robot's firing
            # history. Extended regions overlap above robots parked side by side.
            top_hits = []
            for slot, (_distance, observed) in ds.items():
                if not observed:
                    continue
                box, _ = self.robot_box(ctx, slot, L.t0)
                x0,y0,x1,y1 = box
                h = y1-y0
                if x0 <= L.start[0] <= x1 and y0-.2*h <= L.start[1] <= y0+.25*h:
                    top_hits.append(slot)
            if len(top_hits) == 1:
                direct[id(L)] = top_hits[0]
                sure[top_hits[0]].append(L.t0)
            ranked = sorted(ds.items(), key=lambda kv: kv[1][0])
            (s0, (d0, obs0)) = ranked[0]
            d1 = ranked[1][1][0] if len(ranked) > 1 else 9.0
            if obs0 and d0 < SURE_D and d1 - d0 > SURE_MARGIN:
                sure[s0].append(L.t0)
        sure = {k: np.sort(v) for k, v in sure.items()}
        out = {}
        for lid, (t, ds) in cand.items():
            if lid in direct:
                out[lid] = direct[lid]
                continue
            best, best_d = None, 1e9
            for slot, (d, observed) in ds.items():
                ts = sure.get(slot)
                fired = bool(ts is not None and len(ts) and np.min(np.abs(ts - t)) < HISTORY_S)
                penalty = self._box_penalty(ctx, slot, t, observed)
                d_eff = d + (min(penalty, 0.05) if fired else penalty) - (HISTORY_BONUS if fired else 0.0)
                if d_eff < best_d:
                    best, best_d = slot, d_eff
            out[lid] = best if best_d < 0.6 else None
        return out

    def hub_bounce(self, ctx: MatchContext):
        """f(launch) -> True for FUEL popping up in front of a HUB without ever rising to its opening:
        a bounce off the HUB face or out of a hopper parked against it, not a shot (a shot from point
        blank still has to arc up over the opening to go in)."""
        hubs = []
        for hub in ("red_hub", "blue_hub"):
            top = ctx.cal.points.get(f"{hub}_top")
            if top is not None:
                e = self.field.elements[hub]
                r = 0.6 * e["size"][0] * ctx.cal.px_per_meter_x(e["center"])
                hubs.append((float(top[0]), float(top[1]), r))

        def f(L):
            sx, sy = L.start
            for tx, ty, r in hubs:
                if abs(sx - tx) < 2.5 * r and sy > ty and L.apex[1] > ty - 0.3 * r:
                    return True
            return False
        return f

    def hub_top_zone(self, ctx: MatchContext):
        """f(X, Y) -> bool array: image points in the zone around and above either HUB opening
        (from calibration points '<hub>_top'), where FUEL is landing, not being launched."""
        tops = []
        for hub in ("red_hub", "blue_hub"):
            top = ctx.cal.points.get(f"{hub}_top")
            if top is not None:
                e = self.field.elements[hub]
                r = 0.6 * e["size"][0] * ctx.cal.px_per_meter_x(e["center"])
                tops.append((float(top[0]), float(top[1]), r))

        def inside(X, Y):
            m = np.zeros(len(X), bool)
            for tx, ty, r in tops:
                m |= (np.abs(X - tx) < 1.6 * r) & (Y < ty + 1.2 * r)
            return m
        return inside

    @staticmethod
    def _climbed(ctx: MatchContext, L, r) -> bool:
        """Whether a release that reached no target really left a shooter upward. FUEL rolling or bouncing past
        a robot also starts next to its box, but it says nothing about who is firing: left in as evidence, one
        such blip beside a parked robot takes whole score increases from a teammate's volley."""
        if r is None:
            return True
        return L.start[1] - L.apex[1] >= MIN_RISE_M * ctx.cal.px_per_meter_x(r[:2])

    def _home_dir(self, ctx: MatchContext, alliance: str, p, box) -> float:
        return float(self._home_dirs(ctx, alliance, *(np.array([float(box[i])]) for i in (0, 2, 3)))[0])

    @staticmethod
    def _home_dirs(ctx: MatchContext, alliance: str, x0, x1, y1) -> np.ndarray:
        """+1 / -1 for each box: the image-x direction (at this robot) that leads toward its ALLIANCE ZONE."""
        foot = np.stack([(x0 + x1) / 2, y1], 1)
        f = ctx.cal.to_field(np.stack([foot, foot + [20.0, 0.0]]).reshape(-1, 2)).reshape(2, -1, 2)
        dfx = f[1, :, 0] - f[0, :, 0]
        good = np.isfinite(dfx) & (np.abs(dfx) >= 1e-6)
        return np.where(good, np.sign(np.where(good, dfx, 0.0)) * (1.0 if alliance == "red" else -1.0), 0.0)

    def _dist_from_own_zone(self, alliance: str, p) -> float:
        """Metres from the robot to its ALLIANCE ZONE along the field (0 inside it)."""
        x0, _, x1, _ = self.field.zones[f"{alliance}_alliance"]
        return float(max(x0 - p[0], 0.0, p[0] - x1))

    def hub_shooter(self, ctx: MatchContext, L, alliance: str, shooter_of: dict, at_hub: bool) -> str | None:
        """Which of an alliance's robots shot FUEL that dropped into its HUB. Robots are detected only
        part of the time, so the shooter's box is often a stale estimate a little off the release: of
        the three, take the one the release (or the arc run backward) comes out of, when it is clearly
        closer than its partners even if it isn't right on top (LINK_LOOSE, LINK_MARGIN)."""
        rising = getattr(L, "rising", True)
        s = shooter_of.get(id(L)) if rising and not at_hub else None
        if s is not None and s[:-1] == alliance:
            return s
        d = {}
        if rising and not at_hub:
            for slot, (dist, observed) in self.launch_distances(ctx, L, (alliance,)).items():
                d[slot] = dist + self._box_penalty(ctx, slot, L.t0, observed)
        if TRACE_ARCS or not rising:
            for slot, (dist, _t) in self.trace_distances(ctx, L, (alliance,)).items():
                d[slot] = min(d.get(slot, 9.0), dist)
        if d:
            ranked = sorted(d.items(), key=lambda kv: kv[1])
            (best, d0), d1 = ranked[0], (ranked[1][1] if len(ranked) > 1 else 9.0)
            if d0 < 0.6 or (d0 < LINK_LOOSE and d1 - d0 >= LINK_MARGIN):
                return best
        if SIGHTING_S and rising and not at_hub:
            return self.sighted_shooter(ctx, L, alliance)
        return None

    def link_hub_flights(self, ctx: MatchContext, launches, shooter_of: dict, hub_zone) -> dict[int, str | None]:
        """Shooter of every flight into a HUB (hub_shooter), then streams made consistent: FUEL rising
        from one spot in quick succession is one robot emptying its hopper, so a stream goes to the robot
        most of its linked flights point to (STREAM_MAJORITY), including the flights no robot fitted."""
        out, rel = {}, []
        for L in launches:
            if not (L.target and L.target.endswith("_hub")):
                continue
            at_hub = bool(hub_zone(np.array([L.start[0]]), np.array([L.start[1]]))[0])
            a = L.target[:-4]
            out[id(L)] = self.hub_shooter(ctx, L, a, shooter_of, at_hub)
            if out[id(L)] is None and at_hub:
                out[id(L)] = self.hidden_shooter(ctx, L, a)
            if getattr(L, "rising", True) and not at_hub:
                rel.append((L.t0, L.start[0], L.start[1], a, id(L), L.n_pieces))
        if not STREAM_PX:
            return out
        rel.sort()
        streams = []  # chains of releases: each within STREAM_S s and STREAM_PX px of the previous one
        for r in rel:
            for s in reversed(streams[-12:]):
                q = s[-1]
                if q[3] == r[3] and r[0] - q[0] <= STREAM_S and np.hypot(r[1] - q[1], r[2] - q[2]) <= STREAM_PX:
                    s.append(r)
                    break
            else:
                streams.append([r])
        for s in streams:
            if len(s) < 3:
                continue
            votes = defaultdict(float)
            for r in s:
                if out[r[4]] is not None:
                    votes[out[r[4]]] += r[5]
            if not votes:
                continue
            best = max(votes, key=votes.get)
            if votes[best] >= STREAM_MAJORITY * sum(r[5] for r in s):
                for r in s:
                    if out[r[4]] is None:
                        out[r[4]] = best  # stream context must not overwrite individual evidence
        return out

    def hidden_shooter(self, ctx: MatchContext, L, alliance: str) -> str | None:
        """FUEL seen only around a HUB, with no release in view: it was shot from behind that HUB, out of the
        camera's sight. The shooter is the one robot of the alliance the camera lost in the HUB's shadow and
        has not seen since. A robot still in view is not hidden, however close to the HUB it stands."""
        hidden = [slot for slot in ctx.tracks if slot[:-1] == alliance and self._in_hub_shadow(ctx, slot, L.t0)]
        return hidden[0] if len(hidden) == 1 else None

    def _in_hub_shadow(self, ctx: MatchContext, slot: str, t: float) -> bool:
        """Whether a robot is unseen at t, having last been seen near its HUB on the side away from the camera."""
        ctx.robot_at(slot, t)  # fills ctx._ts
        tr = ctx.tracks[slot]
        i = int(np.searchsorted(ctx._ts[slot], t))
        before = next((r for r in reversed(tr[max(0, i - 600):i]) if r[3]), None)
        after = next((r for r in tr[i:i + 600] if r[3]), None)
        if before is None or t - before[0] < HIDDEN_MIN_S or (after is not None and after[0] - t < HIDDEN_MIN_S):
            return False
        hub = self.field.elements[f"{slot[:-1]}_hub"]["center"]
        pix = ctx.cal.points.get(f"{slot[:-1]}_hub_center")
        if pix is None or np.hypot(before[1] - hub[0], before[2] - hub[1]) > HIDDEN_REACH_M:
            return False
        # Being somewhere on the far side of the HUB is not occlusion. The
        # robot's last box must overlap the HUB's image silhouette horizontally:
        # a dropout in the central pile must not become a hidden HUB shooter.
        half = np.array(self.field.elements[f"{slot[:-1]}_hub"]["size"]) / 2
        corners = ctx.cal.to_image([np.array(hub) + half * q
                                    for q in ((-1, -1), (-1, 1), (1, -1), (1, 1))])
        box = before[4]
        if box is None or box[2] < corners[:, 0].min() or box[0] > corners[:, 0].max():
            return False
        far = ctx.cal.to_field([tuple(pix), (pix[0], pix[1] - 50.0)])  # up the image is away from the camera
        return (before[2] - hub[1]) * (far[1][1] - far[0][1]) > 0

    def sighted_shooter(self, ctx: MatchContext, L, alliance: str) -> str | None:
        """FUEL rising from a spot where no robot box is: the shooter is there but not detected (behind
        a referee, half out of frame at the field's edge). The robot of the alliance that was actually
        seen (not estimated) at that spot within SIGHTING_S s, clearly nearer than its partners' sightings."""
        sx, sy = L.start
        d = {}
        for slot, tr in ctx.tracks.items():
            if slot[:-1] != alliance:
                continue
            ctx.robot_at(slot, L.t0)  # fills ctx._ts
            ts = ctx._ts[slot]
            lo, hi = np.searchsorted(ts, [L.t0 - SIGHTING_S, L.t0 + SIGHTING_S])
            for r in tr[lo:hi]:
                if not (r[3] and r[4] is not None):
                    continue
                dist = self._release_distance(r[4], (sx, sy)) + 0.1 * abs(r[0] - L.t0)
                d[slot] = min(d.get(slot, 9.0), dist)
        if not d:
            return None
        ranked = sorted(d.items(), key=lambda kv: kv[1])
        (best, d0), d1 = ranked[0], (ranked[1][1] if len(ranked) > 1 else 9.0)
        return best if d0 < LINK_LOOSE and d1 - d0 >= LINK_MARGIN else None

    def event_prior(self, match_key: str, matches: list) -> dict[int, float] | None:
        """{team: weight} from fuel OPR (official hub totals) over the other `matches`; None when off or
        too few of them."""
        rows = [m for m in matches if m.key != match_key and m.breakdown]
        if PRIOR_ALPHA <= 0 or len(rows) < PRIOR_MIN_MATCHES:
            return None
        teams = sorted({t for m in rows for t in m.red + m.blue})
        idx = {t: i for i, t in enumerate(teams)}
        A, b = np.zeros((2 * len(rows), len(teams))), np.zeros(2 * len(rows))
        for i, m in enumerate(rows):
            for j, a in enumerate(("red", "blue")):
                for t in m.teams(a):
                    A[2 * i + j, idx[t]] = 1
                b[2 * i + j] = m.breakdown[a]["hubScore"]["totalCount"]
        opr = dict(zip(teams, np.linalg.lstsq(A, b, rcond=None)[0]))
        mean = float(np.mean(list(opr.values())))
        return {t: ((max(v, 0.0) + PRIOR_K) / (mean + PRIOR_K)) ** PRIOR_ALPHA for t, v in opr.items()}

    @staticmethod
    def _entries(ctx: MatchContext, alliance: str, launches) -> tuple[np.ndarray, list, np.ndarray]:
        """Balls that came down at a HUB: when, whose ("HP" for the human player), and how many of them went in."""
        t, who, n = [], [], []
        for L in launches:
            slot = L.arc["slot"]
            if L.entry_t is None or L.arc["in"] < 0.03 or alliance not in slot:
                continue
            t.append(L.entry_t)
            who.append("HP" if slot.startswith("HP_") else ctx.team_at(slot, L.release_t))
            n.append(L.n_pieces * L.arc["in"])
        return np.array(t), who, np.array(n)

    def count_lag(self, ctx: MatchContext, launches) -> float:
        """How long after a ball fell into a HUB its point shows on the broadcast: where both lines up best."""
        if ctx.timeline is None or ctx.clock is None:
            return COUNT_LAG
        fit = np.zeros(len(COUNT_LAGS))
        for a in ("red", "blue"):
            t, _, n = self._entries(ctx, a, launches)
            d = [(x, min(k, 10)) for x, k in ctx.timeline.deltas(a)]
            if len(t) < 10 or len(d) < 15:
                continue
            d = np.array(d, float)
            for i, lag in enumerate(COUNT_LAGS):
                u = d[:, 0][:, None] - lag - t[None]
                fit[i] += (d[:, 1][:, None] * np.exp(-0.5 * (u / 0.5) ** 2) * n[None]).sum()
        return float(COUNT_LAGS[fit.argmax()]) if fit.max() > 0 else COUNT_LAG

    def entry_weights(self, ctx: MatchContext, alliance: str, teams: list[int], launches, lag: float):
        """Credit every live score increase to the robots whose balls fell into the HUB just then (see live_weights,
        which has to work from who was shooting; same result)."""
        if ctx.timeline is None or ctx.clock is None:
            return None, []
        deltas = ctx.timeline.deltas(alliance)
        if len(deltas) < 15:
            return None, []
        ends = (ctx.clock.auto_end_vt, ctx.clock.teleop_end_vt)
        t, who, n = self._entries(ctx, alliance, launches)
        names = [*teams, "HP"]
        idx = np.array([names.index(w) if w in names else -1 for w in who], int)
        t, n, idx = t[idx >= 0], n[idx >= 0], idx[idx >= 0]
        out = defaultdict(lambda: defaultdict(float))
        credit = []
        for at, d in deltas:
            if d >= 10 and any(-1.0 < at - e < 4.0 for e in ends):
                continue  # TOWER points
            per = period_of(ctx, at - lag)
            if per is None or not len(t):
                continue
            for s in ENTRY_SPREAD:
                u = (at - lag - t) / s
                w = np.where(np.abs(u) < 3, np.exp(-0.5 * u * u), 0.0) * n
                if w.sum() >= ENTRY_LEAST:
                    break
            if w.sum() < 0.02:
                continue
            for i, v in enumerate(np.bincount(idx, w, len(names)) / w.sum() * d):
                if v < 0.005:
                    continue
                out[names[i]][per] += v
                if names[i] != "HP":
                    credit.append({"t": round(at, 2), "kind": "scored", "team": names[i], "alliance": alliance,
                                   "period": per, "n": round(float(v), 2), "by": "flight"})
        return out, credit

    def live_weights(self, ctx: MatchContext, alliance: str, teams: list[int], shot_log: list, columns=None,
                     prior: dict[int, float] | None = None):
        """Credit every live score increase to whoever was shooting just before it.

        The broadcast score rises ball by ball as the HUB counts FUEL, so it says *when* each
        alliance scored even when a volley is too dense to track ball by ball. Each increase is
        shared among the alliance's robots by their detected shots in the few seconds before it
        (a seen make counts double) and by how much moving FUEL filled the launch column above
        each of them (what reveals a volley). A tracked goal entry is matched to
        one score increase with finite ball capacity before sharing the residual.
        Returns ({team | "HP": {period: points}}, credit events), or (None, []) without a live
        score timeline.
        """
        tl = ctx.timeline
        if tl is None or ctx.clock is None:
            return None, []
        deltas = tl.deltas(alliance)
        if len(deltas) < 15:
            return None, []  # score posted in chunks, not live: no timing to work with
        ends = (ctx.clock.auto_end_vt, ctx.clock.teleop_end_vt)
        ctimes, slot_sums = columns or (None, {})
        # A score can post after two slots exchanged identities. Bind every release
        # to the team in that slot at release time, before querying score windows.
        team_sums = {}
        if ctimes is not None:
            for slot, cumulative in slot_sums.items():
                if not slot.startswith(alliance):
                    continue
                increments = np.diff(np.r_[0.0, cumulative])
                owners = np.array([ctx.team_at(slot, float(t)) for t in ctimes])
                for team in teams:
                    values = np.cumsum(np.where(owners == team, increments, 0.0))
                    team_sums[team] = team_sums.get(team, 0.0) + values
        out = defaultdict(lambda: defaultdict(float))
        credit = []  # per score increase: who was credited, for the timeline / annotated video
        hub = f"{alliance}_hub"
        direct = defaultdict(lambda: defaultdict(float))
        capacity = [float(d) if not (d >= 10 and any(-1.0 < t - e < 4.0 for e in ends))
                    and period_of(ctx, t - COUNT_LAG) is not None else 0.0 for t, d in deltas]
        entries = [s for s in shot_log if s[2] == alliance and s[4] and len(s) > 5 and s[5] is not None]
        for shot in sorted(entries, key=lambda s: s[5]):
            _, who, _, n, _, arrival = shot
            remaining = float(n)
            candidates = sorted((i for i, (t, _) in enumerate(deltas)
                                 if -0.4 <= t - arrival <= 3.0 and capacity[i] > 0),
                                key=lambda i: abs(deltas[i][0] - arrival - 0.5))
            for i in candidates:
                amount = min(remaining, capacity[i])
                direct[i][who] += amount
                capacity[i] -= amount
                remaining -= amount
                if remaining <= 0:
                    break
        for index, (t, d) in enumerate(deltas):
            if d >= 10 and any(-1.0 < t - e < 4.0 for e in ends):
                continue  # TOWER points posted at the end of AUTO / the match, not FUEL
            per = period_of(ctx, t - COUNT_LAG)
            if per is None:
                continue
            for who, amount in direct[index].items():
                out[who][per] += amount
                credit.append({"t": round(t, 2), "kind": "scored", "team": who, "alliance": alliance,
                               "period": per, "n": round(amount, 2), "by": "tracked_entry"})
            d = max(0.0, d - sum(direct[index].values()))
            if not d:
                continue
            lo, hi = t - SHOT_WINDOW, t - 0.3
            w = defaultdict(float)
            for shot in shot_log:
                t0, who, a, n, is_made = shot[:5]
                if is_made and len(shot) > 5 and shot[5] is not None:
                    continue  # this ball has a finite entry budget above
                if a == alliance and lo <= t0 <= hi:
                    w[who] += n * (2.0 if is_made else 1.0)
            if ctimes is not None:
                i0, i1 = np.searchsorted(ctimes, lo), np.searchsorted(ctimes, hi) - 1
                for team in teams:
                    if team in team_sums and i1 >= max(i0, 0):
                        c = team_sums[team][i1] - (team_sums[team][i0 - 1] if i0 > 0 else 0.0)
                        if c > 0:
                            w[team] += COLUMN_WEIGHT * c
            src = "seen" if w else "position"
            if sum(w.values()) < MIN_EVIDENCE and ctimes is not None:
                # little or nothing released in the last 3 s: the score is usually the tail of a volley that
                # started earlier (FUEL queues in the HUB before it is counted), so also count who was firing
                # over a longer window; a stray blip alone must not take a whole increase
                lo2 = t - VOLLEY_WINDOW
                # Only add the older part: the short window has already counted.
                i0, i1 = np.searchsorted(ctimes, lo2), np.searchsorted(ctimes, lo) - 1
                for team in teams:
                    if team in team_sums and i1 >= max(i0, 0):
                        c = team_sums[team][i1] - (team_sums[team][i0 - 1] if i0 > 0 else 0.0)
                        if c > 0:
                            w[team] += COLUMN_WEIGHT * c
                # Balls already matched to an increase can't be counted twice as points, but they are the
                # clearest sign of who is firing, so here they count as evidence.
                for shot in shot_log:
                    t0, who, a, n, is_made = shot[:5]
                    if is_made and len(shot) > 5 and shot[5] is not None and not VOLLEY_COUNTS_MADE:
                        continue
                    if a == alliance and lo2 <= t0 < lo:
                        w[who] += n * (2.0 if is_made else 1.0)
                if sum(w.values()) < VOLLEY_MIN_EVIDENCE:
                    w.clear()  # a few stray blobs are not a volley: leave the increase unattributed
                if w and src == "position":
                    src = "volley"
            if not w and POSITION_FALLBACK:
                for team in teams:
                    slot = ctx.slot_of(team, t)
                    pos = [ctx.robot_at(slot, x) for x in np.linspace(lo, hi, 5)] if slot else []
                    pos = [q for q in pos if q is not None and self.zone_for(alliance, q[:2]) == "own"]
                    for q in pos:
                        w[team] += 1.0 / (1.0 + self.field.dist_to_element(q[:2], hub) / 2.0)
            if prior:
                for who in w:
                    if who != "HP":
                        w[who] *= prior.get(who, 1.0)
            tot = sum(w.values())
            for who, v in w.items():
                out[who][per] += d * v / tot
                if who != "HP":
                    credit.append({"t": round(t, 2), "kind": "scored", "team": who, "alliance": alliance,
                                   "period": per, "n": round(d * v / tot, 2), "by": src})
        return out, credit

    def identity_evidence(self, ctx: MatchContext, evidence) -> None:
        """Climb results per station vs. which slot ends at its TOWER."""
        bd = ctx.match.breakdown
        if not bd or ctx.clock is None:
            return
        end = ctx.clock.teleop_end_vt
        flags = {}
        for slot in ctx.tracks:
            P = slot_positions_between(ctx, slot, end - 4, end + 1)
            if len(P):
                d = min(self.field.dist_to_element(p, f"{slot[:-1]}_tower") for p in P)
                flags[slot] = d < 0.7
        per_station = {a: [bd[a].get(f"endGameTowerRobot{i}", "None") != "None" for i in (1, 2, 3)]
                       for a in ("red", "blue")}
        add_station_evidence(ctx, evidence, per_station, flags, 1.5, "endgame tower")
        aend = ctx.clock.auto_end_vt
        flags = {}
        for slot in ctx.tracks:
            P = slot_positions_between(ctx, slot, aend - 3, aend + 1)
            if len(P):
                d = min(self.field.dist_to_element(p, f"{slot[:-1]}_tower") for p in P)
                flags[slot] = d < 0.7
        per_station = {a: [bd[a].get(f"autoTowerRobot{i}", "None") != "None" for i in (1, 2, 3)]
                       for a in ("red", "blue")}
        add_station_evidence(ctx, evidence, per_station, flags, 1.0, "auto tower")

    def _overlay_count(self, ctx: MatchContext, alliance: str, period: str) -> int:
        """Fallback when no official breakdown: score increase in the period from the overlay."""
        tl = ctx.timeline
        if tl is None or ctx.clock is None:
            return 0
        total = 0
        for t, d in tl.deltas(alliance):
            if period_of(ctx, t) == period:
                total += d
        return total
