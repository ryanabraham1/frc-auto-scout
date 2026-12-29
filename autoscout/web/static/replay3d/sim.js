// From FRC Vision Scout (experiments/replay3d, https://github.com/jonathannorris/frc-vision-scout), Copyright (c) 2026
// Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt). Changed here for autoscout's results; the changes are marked "autoscout:".
//
// Match data (measured) and everything derived from it here (inferred heading, simulated fuel).
//
// MEASURED (from the video, via the replay file): robot positions per frame and whether each frame was detected or
// estimated, launch bursts, each detected launch (when, from which robot or human player, hub / pass / unknown, fitted
// landing point), the broadcast score bar (clock, phase, shifts, scores, fuel counters, which hub counts) and the
// per-robot running fuel estimate; where the export has it, how sure the software is of each robot's name, per frame
// (name states, see nameAt; display only, the simulation never reads them); where the export has it, which way each
// robot points, about five times a second (docs/headings.md, see measureHeading).
// From the per-frame flag: NOT SEEN, a run of estimated frames longer than one second (markNotSeen). The robot is then
// held at its last seen position and heading; its coasted estimate is dropped.
// INFERRED here: heading where it is not measured (direction of travel, smoothed, held when slow; turned toward the
// target while launching), and which side is the front where only the angle is measured;
// a launch
// the software classed as a hub shot is drawn as a pass when the robot was outside its own ALLIANCE ZONE (G407).
// autoscout: MEASURED too, where the export has it (m.seenFuel): the balls on the carpet in the wide camera's view. They are
// shown where it saw them, and a ball that vanishes beside a robot went into it; only out of its sight are balls simulated.
// Balls are then not conserved: what goes behind something and what comes out from there are not matched up.
// SIMULATED here (all of it without m.seenFuel): fuel on the floor, pick-ups, how much each robot carries, the outpost stock, fuel leaving the hubs,
// and the ball physics (bounces, rolling, bumpers shoving balls; see physics.js).
// The simulation conserves fuel: 504 balls all match, none created, none lost.
import { createFloor, createHubs } from "./physics.js";
import { TEAM_LOOKS, TEAM_TYPES, TYPE_COLOURS, EVENT_TYPES } from "./teamlooks.js";
import { LOOKS_2026 } from "./ourlooks.js";

export const SLOTS = ["R1", "R2", "R3", "B1", "B2", "B3"];
export const IN = 0.0254;
export const G = 9.81;
export const BALL_R = (5.91 * IN) / 2;           // FUEL: 5.91 in foam ball [manual 5.10.1]
// generic robot: 27 x 27 in frame (perimeter 108 in <= 110 in, R104) + 3.5 in bumpers (<= 4 in, R403)
export const ROBOT_FRAME = 27 * IN;
export const BUMPER_T = 3.5 * IN;
export const ROBOT_HALF = ROBOT_FRAME / 2 + BUMPER_T; // 0.432 m: half of the outer bumper square
export const PRELOAD = 8;                         // at most 8 FUEL per robot at the start (G303-I); assumed full
// Two generic robot types (assumed numbers, not measured): a tall robot near the 30 in height limit (R107) and a low
// robot under the 22.25 in TRENCH clearance [manual 5.6; drawing FE-2026 sheet 4]. Capacity = what the model's hopper
// holds; intake rate = balls per second it can take in while collecting.
export const ROBOT_TYPES = {
  tall: { cap: 48, rate: 18, height: 29.5 * IN, shooterZ: 0.72 },
  // autoscout: a low robot carries about as many as a tall one (its hopper opens over the intake), more than are drawn
  low: { cap: 40, drawn: 28, rate: 18, height: 21.5 * IN, shooterZ: 0.50 },
};
export const TOTAL_FUEL = 504;                    // [6.3.4]
export const CHUTE_START = 24;                    // FUEL in each OUTPOST chute at the start [6.3.4 B]
export const DEPOT_START = 24;                    // FUEL in each DEPOT [6.3.4 A]
export const NEUTRAL_START = 360;                 // remainder in the NEUTRAL ZONE with full preloads [6.3.4 D]
export const HUB_TOP_Z = 72 * IN;                 // top of the HUB opening [manual 5.4; GE-26300 sheet 4: 72.000]

// ---------------------------------------------------------------------------------------------- helpers
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const wrap = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };

// change points [[frame, value], ...] -> array over frames 0..N-1
export function expand(cp, N, fill = null) {
  const out = new Array(N).fill(fill);
  if (!cp) return out;
  for (let k = 0; k < cp.length; k++) {
    const [f, v] = cp[k];
    const end = k + 1 < cp.length ? cp[k + 1][0] : N;
    for (let i = Math.max(0, f); i < end && i < N; i++) out[i] = v;
  }
  return out;
}

export const allianceOf = (src) => (src.startsWith("HP_") ? src.slice(3) : src[0] === "R" ? "red" : "blue");

// ---------------------------------------------------------------------------------------------- geometry
export function makeGeo(field) {
  const L = field.length, W = field.width;
  const bumps = field.elements.filter((e) => e.kind === "bump").map((e) => {
    const xs = e.poly.map((p) => p[0]), ys = e.poly.map((p) => p[1]);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys), alliance: e.alliance };
  });
  const box = (name) => {
    const e = field.elements.find((q) => q.name === name);
    const xs = e.poly.map((p) => p[0]), ys = e.poly.map((p) => p[1]);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  };
  const BUMP_H = 6.513 * IN, BUMP_RUN = 20 * IN; // height [manual 5.5]; ramp run estimated (15 deg ramps)
  const zb = field.zone_bounds;
  const geo = {
    L, W, cx: field.center_x, cy: W / 2, field,
    hub: { red: field.hub.red, blue: field.hub.blue }, HUB_HALF: (47 * IN) / 2,
    hubBox: { red: box("red_hub"), blue: box("blue_hub") },
    towerBox: { red: box("red_tower"), blue: box("blue_tower") },
    depotBox: { red: box("red_depot"), blue: box("blue_depot") },
    outpost: field.outpost, bumps, BUMP_H, BUMP_RUN,
    zb, ownZone: { blue: zb.blue_alliance_zone, red: zb.red_alliance_zone },
    // +1: toward higher x. The HUB's back (net, exits) faces the NEUTRAL ZONE.
    toNeutral: { blue: 1, red: -1 },
  };
  geo.groundZ = (x, y) => {
    let z = 0;
    for (const b of bumps) {
      if (x <= b.x0 || x >= b.x1 || y <= b.y0 || y >= b.y1) continue;
      const d = Math.min(x - b.x0, b.x1 - x);
      z = Math.max(z, BUMP_H * Math.min(1, d / BUMP_RUN));
    }
    return z;
  };
  geo.inHub = (x, y, m = 0) => {
    for (const al of ["red", "blue"]) {
      const b = geo.hubBox[al];
      if (x > b.x0 - m && x < b.x1 + m && y > b.y0 - m && y < b.y1 + m) return al;
    }
    return null;
  };
  // G407: a robot may only launch into its HUB while its BUMPERS are partially or fully within its ALLIANCE ZONE
  geo.inOwnZone = (al, x) => (al === "blue" ? x - ROBOT_HALF < zb.blue_alliance_zone[1] : x + ROBOT_HALF > zb.red_alliance_zone[0]);
  geo.wallX = (al) => (al === "blue" ? 0 : L);
  // DRIVER STATIONS along each ALLIANCE WALL [manual 5.9, Figure 5-14; drawing FE-2026 rev B sheets 3 and 7]. From the
  // guardrail at the OUTPOST end: the OUTPOST up to the first driver station support (49.84 in), DRIVER STATION 3, the
  // TOWER WALL (49.25 in [5.8], centred 26.22 + 121.25 = 147.47 in from that guardrail, sheet 3; its edges are
  // 5.13 in beyond the 39.0 in TOWER BASE, sheet 7), DRIVER STATION 2, DRIVER STATION 1 at the DEPOT end. The drawings
  // give no edge between stations 1 and 2: the 145.59 in from the TOWER WALL to the far guardrail is split equally
  // (est.). Station 3 comes out 73.01 in wide, stations 1 and 2 72.80 in.
  {
    const OUT = 49.84 * IN, TWC = 147.47 * IN, TWW = 49.25 * IN, t0 = TWC - TWW / 2, t1 = TWC + TWW / 2, mid = (t1 + W) / 2;
    geo.stations = {};
    for (const al of ["red", "blue"]) {
      const dir = field.outpost[al].y < W / 2 ? 1 : -1, e = dir > 0 ? 0 : W;
      const span = (a, b) => { const p = e + dir * a, q = e + dir * b; return { y0: Math.min(p, q), y1: Math.max(p, q), yc: (p + q) / 2 }; };
      geo.stations[al] = { 1: span(mid, W), 2: span(t1, mid), 3: span(OUT, t0), tower: span(t0, t1), outpost: span(0, OUT) };
    }
  }
  return geo;
}

// ---------------------------------------------------------------------------------------------- decode
export function decode(m, geo) {
  const fps = m.fps, f0 = m.f0, N = m.frames;
  // robots are copied: decode never changes the object it is given (the same data can be mounted twice)
  const robots = {};
  for (const s of SLOTS) {
    const r = { ...((m.robots || {})[s] || {}) };
    r.alliance = r.alliance || (s[0] === "R" ? "red" : "blue");
    r.type = r.type === "tall" ? "tall" : "low"; r.spec = ROBOT_TYPES[r.type];
    robots[s] = r;
  }
  const eventKey = String(m.id || m.event || "").split("_")[0];
  for (const s of SLOTS) robots[s].shooter = shooterOf(robots[s].team, fps, eventKey);
  const D = { id: m.id, label: m.label, event: m.event, eventKey, fps, f0, N, raw: m, geo, robots, events: m.events || {}, game: m.game || 2026 };
  // A robot with no measured track (the site has matches where none was tracked) is parked 3 m behind its own driver
  // station, out of everything, and left out of the view, the launches and the shots given to robots (D.absent).
  // A robot whose team did not play the match (robots[s].absent, from meta.robots[slot].absent) takes the same path
  // even if a track is present, and is also marked in D.dnp: the simulation gives it no fuel at all (see simulate).
  D.dnp = {};
  for (const s of SLOTS) if (robots[s].absent) D.dnp[s] = true;
  const tracksIn = m.tracks || {};
  const nMax = Math.max(0, ...SLOTS.map((s) => (!D.dnp[s] && tracksIn[s] && tracksIn[s].n) || 0));
  D.n = nMax > 0 ? nMax : Math.max(1, N - f0);
  D.f1 = f0 + D.n - 1;
  D.absent = {};
  D.tracks = {};
  for (const s of SLOTS) {
    const t = tracksIn[s];
    if (!t || !t.n || D.dnp[s]) {
      const n = D.n, al = robots[s].alliance, x = new Float32Array(n), y = new Float32Array(n);
      x.fill(al === "blue" ? -3 : geo.L + 3);
      y.fill(geo.stations[al][+s[1]].yc);
      D.tracks[s] = { x, y, est: new Uint8Array(n).fill(1), sp: new Float32Array(Math.ceil(n / 3)), n, name: null };
      D.absent[s] = true;
      continue;
    }
    // autoscout: replay-data.js gives the positions, what is an estimate and what is not known per frame
    if (t.x instanceof Float32Array) {
      D.tracks[s] = { x: t.x.slice(), y: t.y.slice(), est: t.est, gaps: t.ns, from: t.from, sp: t.sp, n: t.n, name: decodeNames(t.ids, t.n, fps), view: null };
      continue;
    }
    const n = t.n;
    const x = new Float32Array(n), y = new Float32Array(n);
    let ax = 0, ay = 0;
    for (let i = 0; i < n; i++) { ax += t.x[i]; ay += t.y[i]; x[i] = ax / 100; y[i] = ay / 100; }
    const est = new Uint8Array(n);
    for (const [a, b] of t.est) for (let f = a; f < b; f++) if (f - f0 >= 0 && f - f0 < n) est[f - f0] = 1;
    const sp = Float32Array.from(t.sp, (v) => v / 100);
    // view: 1 on frames where the robot was seen only in an alliance camera (never est; null when the export has no
    // such field). Those frames are seen frames: solid robot at its tracked position, and they break a not-seen run
    let view = null;
    if (Array.isArray(t.view)) {
      view = new Uint8Array(n);
      for (const [a, b] of t.view) for (let f = a; f < b; f++) if (f - f0 >= 0 && f - f0 < n) view[f - f0] = 1;
    }
    D.tracks[s] = { x, y, est, sp, n, name: decodeNames(t.ids, n, fps), view };
  }
  // not seen (see markNotSeen): from est only, before the launches are classed (a launch from a robot not seen is
  // classed from its own measured launch point)
  for (const s of SLOTS) markNotSeen(D.tracks[s], fps, !!D.absent[s]);
  // hasNames: the export grades the names (any robot shown has a name state); labels then follow nameAt()
  D.hasNames = SLOTS.some((s) => !D.absent[s] && !!D.tracks[s].name);
  // hasViews: the export says where a robot was seen only in an alliance camera (the card then has a third wording)
  D.hasViews = SLOTS.some((s) => !D.absent[s] && !!D.tracks[s].view);
  // hasHeadings: the export has a measured heading for a robot that is shown
  const HE = Object.fromEntries(SLOTS.map((s) => [s, D.absent[s] ? null : headingEntries(m.headings, s, fps)]));
  for (const s of SLOTS) D.tracks[s].he = HE[s];
  D.hasHeadings = SLOTS.some((s) => !!HE[s]);
  D.shoot = {};
  D.shootRuns = {};
  for (const s of SLOTS) {
    const a = new Uint8Array(N);
    for (const [p, q] of (m.shooting && m.shooting[s]) || []) for (let f = p; f < q && f < N; f++) a[f] = 1;
    D.shoot[s] = a;
    D.shootRuns[s] = (m.shooting && m.shooting[s]) || [];
  }
  const F = (m.launches && m.launches.fields) || [];
  D.launches = ((m.launches && m.launches.rows) || []).map((r) => {
    const o = {};
    F.forEach((k, i) => (o[k] = r[i]));
    const cm = (v) => (v === null || v === undefined ? null : v / 100);
    return { lf: o.launch_frame, ef: o.end_frame, src: o.src, att: !!o.attributed, tgt: o.target,
      lx: cm(o.launch_x_cm), ly: cm(o.launch_y_cm), dx: cm(o.land_x_cm), dy: cm(o.land_y_cm), conf: o.conf, arc: o.arc || null,
      al: allianceOf(o.src), hp: o.src.startsWith("HP_") };
  }).filter((L) => L.hp || (SLOTS.includes(L.src) && !D.absent[L.src]));
  classifyLaunches(D);
  const ov = {};
  for (const k of Object.keys(m.overlay || {})) {
    ov[k] = expand(m.overlay[k], N);
    // the score bar disappears after the match: keep showing the last scores
    if (/_(score|fuel)$/.test(k)) { let last = null; for (let i = 0; i < N; i++) { if (ov[k][i] === null) ov[k][i] = last; else last = ov[k][i]; } }
  }
  D.ov = ov;
  D.fuel = {};
  for (const s of SLOTS) {
    const cp = (m.fuel && m.fuel[s]) || [];
    D.fuel[s] = expand(cp.map((r) => [r[0], r[1] === null ? null : [r[1], r[2], r[3]]]), N);
  }
  // headings come from the raw track (so the jump to the detected position when the robot is seen again does not spin
  // the model); then every not-seen frame holds the last seen frame's position and heading. The coasted estimate is
  // kept only for working out headings (rx, ry): nothing drawn or simulated can follow it
  for (const s of SLOTS) {
    const T = D.tracks[s];
    T.rx = T.x.slice(); T.ry = T.y.slice();
    for (let i = 0; i < T.n; i++) if (T.ns[i]) { const h = T.hold[i]; T.x[i] = T.x[h]; T.y[i] = T.y[h]; }
  }
  computeHeadings(D);
  for (const s of SLOTS) markShown(D.tracks[s], fps);
  return D;
}

// NOT SEEN (the same rule as the site's 2D map): a robot is not seen for the whole of an unbroken run of estimated
// (coasted, status "c"; where the export has pos_state, its "c", so a frame seen only in an alliance camera breaks
// the run) frames longer than round(NOT_SEEN_S * fps) frames; a shorter run stays "estimated" as before,
// drawn on its estimate. Runs are per track index. Sets on the track:
//   ns    Uint8Array, 1 = not seen
//   nsS   Float32Array, seconds since the last detected frame (1 / fps at a run's first frame; counted from the
//         track's start when the run starts the track); 0 when seen
//   hold  Int32Array, the frame whose position a frame is drawn at: the last frame before the run whose est is 0 (the
//         run's first frame when the run starts the track) for a not-seen frame, else the frame itself
// A track that is not shown (D.absent) gets no not-seen frames, so it is simulated exactly as before.
export const NOT_SEEN_S = 1.0;
export function markNotSeen(T, fps, none = false) {
  if (T.gaps) return markGaps(T, fps);
  const n = T.n, lim = Math.round(NOT_SEEN_S * fps);
  const ns = new Uint8Array(n), nsS = new Float32Array(n), hold = new Int32Array(n);
  for (let i = 0; i < n;) {
    if (none || !T.est[i]) { hold[i] = i; i++; continue; }
    let j = i;
    while (j < n && T.est[j]) j++;
    const long = j - i > lim, h = i > 0 ? i - 1 : i;
    for (let k = i; k < j; k++) {
      hold[k] = long ? h : k;
      if (long) { ns[k] = 1; nsS[k] = (k - i + 1) / fps; }
    }
    i = j;
  }
  T.ns = ns; T.nsS = nsS; T.hold = hold;
  return T;
}

// autoscout: not seen is what the data says it is (paths.py leaves every stretch it cannot vouch for empty), however
// short. Before its first sighting a robot is held at that first place, and not drawn (markShown)
function markGaps(T, fps) {
  const n = T.n, nsS = new Float32Array(n), hold = new Int32Array(n);
  for (let i = 0, last = -1; i < n; i++) {
    if (!T.gaps[i]) { last = hold[i] = i; continue; }
    hold[i] = last < 0 ? Math.max(0, T.from) : last; nsS[i] = last < 0 ? 0 : (i - last) / fps;
  }
  T.ns = T.gaps; T.nsS = nsS; T.hold = hold;
  return T;
}

// HOW SOLID A ROBOT IS DRAWN (display only: the not-seen rule, the card's wording and the simulation do not use it).
// Worked out once from the whole track, so a moment looks the same however the timeline gets there, and eased, so that
// nothing pops. Three values per frame:
//   sol   0..1, the model's opacity: 1 seen, or estimated for up to SHOW_SHORT_S (too short to show: it would flicker),
//         SHOW_EST on a longer estimate, SHOW_NS not known; averaged over about SHOW_EASE_S
//   gho   0..1, how much it is a ghost: grey, a dashed outline, no carried balls. autoscout: on a longer estimate too,
//         as no camera sees it then either. Seen again for less than SHOW_BRIEF_S in between, it stays one
//   vis   0..1, multiplies everything: down to 0 at the old spot and up from 0 at the new one where a robot that was not
//         seen comes back more than SHOW_JUMP_M away
export const SHOW_EASE_S = 0.3, SHOW_SHORT_S = 0.5, SHOW_BRIEF_S = 0.4, SHOW_JUMP_M = 0.12, SHOW_EST = 0.5, SHOW_NS = 0.36;
export function markShown(T, fps) {
  const n = T.n, sol = new Float32Array(n).fill(1), gho = new Float32Array(n), vis = new Float32Array(n).fill(1);
  T.sol = sol; T.gho = gho; T.vis = vis;
  if (!T.ns) return T;
  const kind = new Uint8Array(n), unseen = (i) => T.est[i] || T.ns[i];   // 0 solid, 1 estimated, 2 not known
  for (let i = 0; i < n;) {
    let j = i;
    while (j < n && !!unseen(j) === !!unseen(i)) j++;
    if (unseen(i) && (j - i > SHOW_SHORT_S * fps || T.ns[i] || T.ns[j - 1])) for (let k = i; k < j; k++) kind[k] = T.ns[k] ? 2 : 1;
    i = j;
  }
  for (let i = 0; i < n;) {                                         // brief sightings between two unseen runs
    if (kind[i]) { i++; continue; }
    let j = i;
    while (j < n && !kind[j]) j++;
    if (i > 0 && j < n && j - i < SHOW_BRIEF_S * fps) kind.fill(Math.min(kind[i - 1], kind[j]), i, j);
    i = j;
  }
  const h = Math.max(1, Math.round((SHOW_EASE_S * fps) / 2)), lev = [1, SHOW_EST, SHOW_NS];
  let a = 0, g = 0, lo = 0, hi = -1;                                // a running mean over i - h .. i + h
  for (let i = 0; i < n; i++) {
    while (hi < Math.min(n - 1, i + h)) { hi++; a += lev[kind[hi]]; g += kind[hi] ? 1 : 0; }
    while (lo < i - h) { a -= lev[kind[lo]]; g -= kind[lo] ? 1 : 0; lo++; }
    const m = hi - lo + 1;
    sol[i] = Math.min(1, a / m); gho[i] = Math.min(1, Math.max(0, g / m));
  }
  const smooth = (u) => u * u * (3 - 2 * u), out = Math.round(SHOW_EASE_S * fps), inn = Math.round(1.4 * SHOW_EASE_S * fps);
  for (let i = 0; i + 1 < n; i++) if (T.ns[i] && !T.ns[i + 1] && Math.hypot(T.x[i + 1] - T.x[i], T.y[i + 1] - T.y[i]) > SHOW_JUMP_M) {
    for (let k = 0; k < out && i - k >= 0; k++) vis[i - k] = Math.min(vis[i - k], smooth(k / out));
    for (let k = 0; k < inn && i + 1 + k < n; k++) vis[i + 1 + k] = Math.min(vis[i + 1 + k], smooth(k / inn));
  }
  if (T.from > 0) { vis.fill(0, 0, T.from); for (let k = 0; k < inn && T.from + k < n; k++) vis[T.from + k] = Math.min(vis[T.from + k], smooth(k / inn)); }
  return T;
}
// a launch point (metres) the replay can start a flight at: given and on the field
const onField = (g, x, y) => x !== null && y !== null && Number.isFinite(x) && Number.isFinite(y) && x >= 0 && x <= g.L && y >= 0 && y <= g.W;

// Decide what each launch is in the view and where it comes down.
//   kind "h": into the own HUB. Only from a robot inside its own ALLIANCE ZONE (G407) or a human player throw the
//             software classed as a hub shot.
//   kind "p" / "u": comes down on the carpet at (tx, ty). A robot hub shot from outside its own zone becomes a pass
//             (conv = true): it lands at the fitted landing point when that is plausible (on the carpet, clear of
//             both hubs, on the robot's own half), otherwise in the robot's own alliance zone beyond its hub.
function classifyLaunches(D) {
  const g = D.geo, rng = mulberry32(27);
  const plausible = (L, own) => {
    if (L.dx === null || L.dy === null) return false;
    if (L.dx < 0.15 || L.dx > g.L - 0.15 || L.dy < 0.15 || L.dy > g.W - 0.15) return false;
    if (g.inHub(L.dx, L.dy, 0.3)) return false;
    return !own || (L.al === "blue" ? L.dx < g.cx : L.dx > g.cx);
  };
  for (const L of D.launches) {
    L.kind = L.tgt === "h" ? "h" : L.tgt === "p" ? "p" : "u";
    L.conv = false;
    if (!L.hp) {
      // the robot's position at the launch; for a robot not seen then, the launch's own measured point (on the
      // field), else the robot's last seen position. A not-seen launch's flight starts there (L.ns, L.fromPt)
      const T = D.tracks[L.src], i = clamp(L.lf - D.f0, 0, T.n - 1);
      L.ns = T.ns[i] === 1;
      if (L.ns) {
        L.fromPt = onField(g, L.lx, L.ly);
        if (L.fromPt) { L.rx = L.lx; L.ry = L.ly; } else { L.rx = T.x[T.hold[i]]; L.ry = T.y[T.hold[i]]; }
      } else { L.rx = T.x[i]; L.ry = T.y[i]; }
      if (L.kind === "h" && !L.arc && !g.inOwnZone(L.al, L.rx)) { L.kind = "p"; L.conv = true; }
    }
    if (L.kind === "h") { [L.tx, L.ty] = g.hub[L.al]; continue; }
    if (plausible(L, L.conv)) { L.tx = L.dx; L.ty = L.dy; L.fitLand = true; continue; }
    if (L.conv || L.kind === "p") {
      // toward the own alliance zone: past the own hub, inside the zone
      const [hx, hy] = g.hub[L.al], z = g.ownZone[L.al], sx = L.al === "blue" ? -1 : 1;
      const ox = L.hp ? g.wallX(L.al) : L.rx, oy = L.hp ? g.outpost[L.al].y : L.ry;
      let dx = hx - ox, dy = hy - oy;
      const dl = Math.hypot(dx, dy) || 1;
      dx /= dl; dy /= dl;
      if (dx * sx < 0.3) { dx = 0.3 * sx; }
      const r = g.HUB_HALF + 1.0 + rng() * 1.8;
      L.tx = clamp(hx + dx * r, Math.min(...z) + 0.5, Math.max(...z) - 0.5);
      L.ty = clamp(hy + dy * r + (rng() - 0.5) * 1.2, 0.4, g.W - 0.4);
      continue;
    }
    // unknown without a usable landing point: 3 m ahead of the robot (heading is not known yet: toward the target hub)
    const [hx, hy] = g.hub[L.al], ox = L.hp ? g.wallX(L.al) : L.rx, oy = L.hp ? g.outpost[L.al].y : L.ry;
    const a = Math.atan2(hy - oy, hx - ox);
    L.tx = clamp(ox + Math.cos(a) * 3, 0.2, g.L - 0.2); L.ty = clamp(oy + Math.sin(a) * 3, 0.2, g.W - 0.2);
    if (g.inHub(L.tx, L.ty, 0.3)) { L.tx = ox + Math.cos(a) * 1.5; L.ty = oy + Math.sin(a) * 1.5; }
  }
}

// ---------------------------------------------------------------------------------------------- name states
// How sure the software is of each robot's name, frame by frame (frames.json tracks[slot].id_state, carried by
// sitedata.js / build_data.py as tracks[slot].ids): C confirmed by evidence, P probable, U unknown, "-" no track or no
// name. Graded by software, not checked by a person. The labels follow the same rule as the site's 2D map: C the label
// as before, P an outlined label with the team number, U the slot label (R1 .. B3), never the team number. Matches
// whose export has no id_state have D.tracks[s].name === null and are drawn exactly as before.
export const NAME_SMOOTH_S = 0.5;   // a state shorter than this between two others is shown as its neighbour's
// Copied from the site's dashboard/js/data.js smoothStates (same algorithm, same results; checked against it on every
// id_state string of the site). Display smoothing only (the data are never changed): a run of one state shorter than
// minRun frames with another state on both sides takes a neighbour's state, so labels do not flicker. Equal
// neighbours: theirs. Different neighbours: the one nearer in certainty (C - P - U), on a tie the less certain one.
// Shortest runs first, the first one on a tie, until none is left. Runs next to "-" (no track or no name) stay.
const NAME_RANK = { C: 0, P: 1, U: 2 };
export function smoothStates(str, minRun) {
  if (!str || !(minRun > 1)) return str || "";
  let rs = [];
  for (let i = 0; i < str.length;) { let j = i; while (j < str.length && str[j] === str[i]) j++; rs.push([str[i], j - i]); i = j; }
  for (;;) {
    let best = -1;
    for (let k = 1; k < rs.length - 1; k++) {
      const [c, n] = rs[k];
      if (n >= minRun || !(c in NAME_RANK) || !(rs[k - 1][0] in NAME_RANK) || !(rs[k + 1][0] in NAME_RANK)) continue;
      if (best < 0 || n < rs[best][1]) best = k;
    }
    if (best < 0) break;
    const c = rs[best][0], a = rs[best - 1][0], b = rs[best + 1][0];
    const da = Math.abs(NAME_RANK[a] - NAME_RANK[c]), db = Math.abs(NAME_RANK[b] - NAME_RANK[c]);
    rs[best][0] = a === b ? a : da < db ? a : db < da ? b : NAME_RANK[a] > NAME_RANK[b] ? a : b;
    const out = [];
    for (const r of rs) { if (out.length && out[out.length - 1][0] === r[0]) out[out.length - 1][1] += r[1]; else out.push([r[0], r[1]]); }
    rs = out;
  }
  return rs.map(([c, n]) => c.repeat(n)).join("");
}
// tracks[slot].ids (run-length pairs) to the smoothed per-frame string of length n, or null (none, or not n long)
function decodeNames(ids, n, fps) {
  if (!Array.isArray(ids)) return null;
  let s = "";
  for (const [c, k] of ids) s += String(c).repeat(k);
  if (s.length !== n) return null;
  return smoothStates(s, Math.max(1, Math.round(NAME_SMOOTH_S * (fps || 30))));
}
// the name state shown for slot s at track index i (poseAt(...).i): "C" | "P" | "U", or null (no name states in this
// match, no track or no name)
export function nameAt(D, s, i) {
  const nm = D.tracks[s] && D.tracks[s].name;
  if (!nm) return null;
  const c = nm[i];
  return c === "C" || c === "P" || c === "U" ? c : null;
}

// ---------------------------------------------------------------------------------------------- how each robot shoots
// From the project's descriptions of the teams' robots (teamlooks.js): a turret, or two, that turns by itself; a wide
// roller with two to four lanes that can send balls side by side; or a single stream; out over the front or the back.
// Modelled, not measured: the detected launches keep their frames, only the lane each leaves from is chosen here.
export const TURRET_X = -0.23, SHOOTER_X = -0.205, SHOOTER_OUT = 0.07;   // pivot and roller behind the robot's middle, the outlet from them (m)
export const LANE_REST_S = 0.095;                  // between two balls from one lane (as the Blender work's feeders)
// A team without a description gets one of six generic robots, all in the same greys: a row as in teamlooks.js for each
// type, with typical values of the described teams that have that kind of shooter (est.). Which team gets which:
// TEAM_TYPES; "plain" (a closed cover, a plain single stream) where nothing is known
const GENERIC = {
  wide_clear: ["w", 17, 29, "l", "x", "c", 100, "o", "a4a7ac", "c0c3c8", "a4a7ac", "26272a", "7f8287", "8d9095", "", [17.5, 0, -17.5], [33, 43, 24], 54, 11.4, 0],
  wide_net: ["w", 17, 29, "t", "x", "s", 100, "o", "26272a", "7f8287", "26272a", "26272a", "7f8287", "4a4c51", "", [17.5, 0, -17.5], [33, 43, 24], 54, 11.4, 0],
  single: ["f", 0, 24, "l", "o", "c", 100, "o", "a4a7ac", "4a4c51", "8d9095", "26272a", "7f8287", "8d9095", "", [0], [100], 0, 5, 0],
  turret: ["t", 0, 25, "l", "o", "c", 100, "o", "6d7076", "c0c3c8", "8d9095", "26272a", "7f8287", "4a4c51", "", [0], [100], 0, 7, 0],
  twin: ["2", 16, 25, "l", "o", "c", 100, "o", "6d7076", "c0c3c8", "8d9095", "26272a", "7f8287", "4a4c51", "", [16.3, -16.3], [100], 0, 8.8, 0],
  plain: ["b", 0, 27, "l", "o", "c", 100, "o", "6d7076", "7f8287", "8d9095", "26272a", "7f8287", "8d9095", "", [0], [100], 0, 6, 0],
};
const typeOf = new Map(Object.entries(TEAM_TYPES).flatMap(([type, teams]) => teams.map((t) => [Math.abs(t), { type, back: t < 0 }])));
// a team's own description (null), or its generic type: the one it had at this event (the match id up to its first "_"),
// else the team's usual one
function genericOf(team, event) {
  const e = EVENT_TYPES[event] && EVENT_TYPES[event][+team];
  if (e) return { type: e[0], back: !!e[1], colours: e.slice(2) };
  if (+team && TEAM_LOOKS[+team]) return null;
  return { type: "plain", back: false, ...typeOf.get(+team), colours: TYPE_COLOURS[+team] || [] };
}
// which model a team's robot is drawn with: "described" (its own row) or the name of a generic type
export const modelOf = (team, event) => { if (LOOKS_2026[+team]) return "described"; const q = genericOf(team, event); return q ? q.type : "described"; };
// autoscout: our own descriptions (ourlooks.js) come first: a kind of shooter, with the parts that differ from its row
const OUR = { half: 2, side: 3, rear: 4, wall: 5, rim: 6, intake: 7, f: 8, tr: 9, arm: 10, ro: 11, dr: 12, drive: 12, dm: 13, led: 14 };
export const lookExtra = (team) => LOOKS_2026[+team] || {};
export function lookRow(team, event) {
  const o = LOOKS_2026[+team];
  if (o) {
    const r = GENERIC[o.t].slice();
    for (const k in OUR) if (o[k] !== undefined) r[OUR[k]] = o[k];
    if (o.back) r[19] = 180;
    return r;
  }
  const q = genericOf(team, event);
  if (!q) return TEAM_LOOKS[+team];
  const r = GENERIC[q.type].slice();
  r[8] = q.colours[0] || r[8]; r[9] = q.colours[1] || r[9];
  if (q.back && r[0] !== "t" && r[0] !== "2") r[19] = 180;
  return r;
}
export function shooterOf(team, fps = 30, event = "") {
  const r = lookRow(team, event), kind = r[0], half = clamp(r[2] / 100, 0.19, 0.31), turret = kind === "t" || kind === "2";
  const most = kind === "t" ? 0.1 : half - 0.055;
  return { turret, lanes: r[15].map((y) => clamp(y / 100, -most, most)), share: r[16].map((v) => v / 100), gap: Math.round((r[17] / 1000) * fps), rate: r[18] || 6, back180: r[19] === 180 };
}
// Counted fuel with no detected launch (its launch time is made up, about 1.1 s before the count): balls one robot
// would launch within VOLLEY_JOIN_S leave as volleys of the sizes its shooter throws, apart by its own stagger. The
// launches move by at most that much, so the arrivals still agree with the score bar. Where the bar jumps by more than the
// shooter can throw (it was not seen counting), the rest leave earlier, at the shooter's own rate, up to VOLLEY_EARLY_S
const VOLLEY_JOIN_S = 0.27, VOLLEY_EARLY_S = 2;
function groupVolleys(D, unseen, fps) {
  const R = mulberry32(10554), join = Math.round(VOLLEY_JOIN_S * fps), early = Math.round(VOLLEY_EARLY_S * fps), rest = Math.ceil(LANE_REST_S * fps);
  for (const s of SLOTS) {
    const S = D.robots[s].shooter, list = unseen.filter((u) => u.pre === s).sort((a, b) => a.lf - b.lf), V = [];
    const wide = S.lanes.length > 1 && !S.turret;
    for (let i = 0; i < list.length;) {
      let size = 1, r = R(), j = i + 1;
      if (wide) while (size < S.share.length && r > S.share[size - 1]) r -= S.share[size++ - 1];
      while (j < list.length && j - i < size && list[j].lf - list[i].lf <= join) j++;
      const n = j - i;
      V.push({ us: list.slice(i, j), t: Math.round(list.slice(i, j).reduce((a, u) => a + u.lf, 0) / n), step: Math.max(S.turret ? 1 : rest, S.gap + 1, Math.round((fps * n) / S.rate)) });
      i = j;
    }
    for (let k = V.length - 2; k >= 0; k--) V[k].t = Math.max(V[k].t - early, Math.min(V[k].t, V[k + 1].t - V[k].step));
    for (let k = 1; k < V.length; k++) V[k].t = Math.max(V[k].t, V[k - 1].t + Math.min(V[k].step, rest));
    for (const v of V) v.us.forEach((u, k) => { u.lf = v.t + (k ? Math.floor(R() * (S.gap + 1)) : 0); });
  }
}

// robot pose at fractional frame t (absolute video frame). est: estimated (coasted) frame; ns: not seen (also est,
// see markNotSeen; the position is then the last seen one), nsS: seconds since the last seen frame (0 when seen);
// view: seen only in an alliance camera at this frame (a seen frame, never est); sol, gho, vis: how it is drawn (see
// markShown)
// hm: the heading is measured at this frame, 1 with its front, 2 the angle only (front guessed), 0 all guessed
// tur: the turrets' directions in the field frame (null: no turret)
export function poseAt(D, s, t) {
  const T = D.tracks[s];
  let i = t - D.f0;
  if (i < 0) i = 0;
  if (i > T.n - 1) i = T.n - 1;
  const i0 = Math.floor(i), i1 = Math.min(T.n - 1, i0 + 1), u = i - i0;
  // the short way round: the step from a held (not seen) heading to the detected one can be more than half a turn
  const h = T.head[i0] + wrap(T.head[i1] - T.head[i0]) * u;
  const si = i / 3, s0 = Math.min(T.sp.length - 1, Math.floor(si)), s1 = Math.min(T.sp.length - 1, s0 + 1);
  return {
    x: T.x[i0] + (T.x[i1] - T.x[i0]) * u, y: T.y[i0] + (T.y[i1] - T.y[i0]) * u, h,
    est: T.est[i0] === 1, sp: T.sp[s0] + (T.sp[s1] - T.sp[s0]) * (si - s0), i: i0,
    ns: T.ns[i0] === 1, nsS: T.nsS[i0],
    sol: T.sol[i0] + (T.sol[i1] - T.sol[i0]) * u, gho: T.gho[i0] + (T.gho[i1] - T.gho[i0]) * u, vis: T.vis[i0] + (T.vis[i1] - T.vis[i0]) * u, view: !!T.view && T.view[i0] === 1,
    hm: T.hm ? T.hm[i0] : 0,
    tur: T.tur ? T.tur.map((a) => a[i0] + wrap(a[i1] - a[i0]) * u) : null,
  };
}

// ---------------------------------------------------------------------------------------------- heading (measured)
// The measured headings of one robot (frames.json headings, docs/headings.md): entry k is video frame f0 + k * step; deg
// 0 = along +x, 90 = along +y; sure: f angle and front, a angle only (the front may be 90, 180 or 270 off), u a guess, - none.
// -> { f0, step, a: radians, use: 2 front sure, 1 angle sure, 0 not used } or null. A guess counts only as a short gap
// (up to HEAD_GUESS_S) between two sure entries with nothing missing in it: its angle is then drawn, its front never believed
export const HEAD_GUESS_S = 1;
export function headingEntries(H, s, fps) {
  const r = H && H.robots && H.robots[s];
  if (!r || !Array.isArray(r.deg) || typeof r.sure !== "string" || !Number.isFinite(H.f0) || !(H.step > 0)) return null;
  const n = Math.min(r.deg.length, r.sure.length), a = new Float64Array(n), use = new Uint8Array(n), ok = (k) => Number.isFinite(r.deg[k]);
  let any = false;
  for (let k = 0; k < n; k++) {
    if (!ok(k)) continue;
    a[k] = (r.deg[k] * Math.PI) / 180;
    use[k] = r.sure[k] === "f" ? 2 : r.sure[k] === "a" ? 1 : 0;
    if (use[k]) any = true;
  }
  if (!any) return null;
  for (let k = 0, last = -1; k < n; k++) {
    if (!ok(k)) last = -1;
    else if (use[k]) { if (last >= 0 && k - last > 1 && (k - last - 1) * H.step <= HEAD_GUESS_S * fps) use.fill(1, last + 1, k); last = k; }
  }
  return { f0: H.f0, step: H.step, a, use };
}
// How many quarter turns to add to each entry. The front given with an angle is kept, also where it is not settled ("a"):
// checked by eye against the video it is the intake side far more often than a side picked from how the robot drives.
// Only a short flip is taken out: the angle jumps a quarter or more between two neighbouring entries and soon jumps
// back, which no robot does. A flip costs HEAD_FLIP at each end, drawing over it 0.3 an entry, so up to about 5 s goes
const HEAD_FLIP = 4, HEAD_OFF = 0.3, HEAD_JUMP = Math.PI / 3;
function headingQuarters(E) {
  const K = E.a.length, Q = Math.PI / 2, from = [], ks = [], quarter = new Uint8Array(K);
  let cost = null;
  for (let k = 0; k < K; k++) {
    if (!E.use[k]) continue;
    const c = [0, 1, 2, 3].map((q) => (q ? (E.use[k] === 2 ? 1e9 : HEAD_OFF) : 0));
    if (!cost) { cost = c; from.push(null); ks.push(k); continue; }
    const p = ks[ks.length - 1], gap = k - p > 1, turn = E.a[k] - E.a[p], next = [0, 0, 0, 0], back = [0, 0, 0, 0];
    for (let q = 0; q < 4; q++) {
      let best = Infinity;
      for (let o = 0; o < 4; o++) {
        const v = cost[o] + (!gap && Math.abs(wrap(turn + (q - o) * Q)) > HEAD_JUMP ? HEAD_FLIP : 0) + (!gap && q !== o && Math.abs(wrap(turn)) <= HEAD_JUMP ? 1e6 : 0);
        if (v < best) { best = v; back[q] = o; }
      }
      next[q] = best + c[q];
    }
    cost = next; from.push(back); ks.push(k);
  }
  let q = cost.indexOf(Math.min(...cost));
  for (let j = ks.length - 1; j >= 0; j--) { quarter[ks[j]] = q; if (from[j]) q = from[j][q]; }
  return quarter;
}
// Puts the measured headings into head (per frame, unwrapped, the guess): between two neighbouring entries the short way
// round, lightly smoothed. Where nothing is measured the guess stays; it is only turned to meet the measured angle, over
// HEAD_EASE_S at each edge. Returns per frame 1 angle and front measured, 2 the angle only, 0 guessed
// autoscout: the way it was turned at one edge goes over into that at the other through a gap of up to HEAD_JOIN_S. Back to
// the guess and out again would turn a robot that stands still, or backs up, right round and back
export const HEAD_EASE_S = 0.5, HEAD_JOIN_S = 8;
function measureHeading(T, head, f0, fps) {
  const E = T.he, n = T.n, off = E.f0 - f0, quarter = headingQuarters(E), hm = new Uint8Array(n), H = 3;
  const runs = [];                                                   // [first frame, last frame] of unbroken entries
  const val = new Float64Array(n);
  for (let k = 0; k < E.a.length; k++) {
    if (!E.use[k]) continue;
    let a = E.a[k] + (quarter[k] * Math.PI) / 2, first = Math.max(0, Math.ceil(off + k * E.step)), last = -1;
    while (true) {
      const i = off + k * E.step, more = k + 1 < E.a.length && E.use[k + 1] > 0;
      const b = more ? a + wrap(E.a[k + 1] + (quarter[k + 1] * Math.PI) / 2 - a) : a;
      for (let j = Math.max(0, Math.ceil(i)); j < n && (more ? j < i + E.step : j <= i); j++) {
        const u = (j - i) / E.step;
        val[j] = a + (b - a) * u; hm[j] = E.use[u < 0.5 ? k : k + 1] === 2 ? 1 : 2; last = j;
      }
      if (!more) break;
      a = b; k++;
    }
    if (last >= first) runs.push([first, last]);
  }
  const smooth = (u) => u * u * (3 - 2 * u), F = Math.round(HEAD_EASE_S * fps), corr = new Float64Array(n);
  for (const [a, b] of runs) for (let i = a; i <= b; i++) {
    const h = Math.min(H, i - a, b - i);                             // symmetric, so the ends stay where they are measured
    let m = 0;
    for (let j = i - h; j <= i + h; j++) m += val[j];
    corr[i] = m / (2 * h + 1) - head[i];
  }
  for (let r = 0; r <= runs.length; r++) {                           // the gaps: before the first run, between runs, after the last
    const p = r ? runs[r - 1][1] : -1, q = r < runs.length ? runs[r][0] : n;
    const L = p >= 0 ? wrap(corr[p]) : 0, R = q < n ? wrap(corr[q]) : 0, both = p >= 0 && q < n && q - p <= HEAD_JOIN_S * fps;
    for (let i = p + 1; i < q; i++) {
      corr[i] = both ? L + wrap(R - L) * smooth((i - p) / (q - p))
        : (p >= 0 && i - p < F ? L * smooth(1 - (i - p) / F) : 0) + (q < n && q - i < F ? R * smooth(1 - (q - i) / F) : 0);
    }
  }
  for (let i = 0; i < n; i++) head[i] = i ? head[i - 1] + wrap(head[i] + corr[i] - head[i - 1]) : head[i] + corr[i];
  return hm;
}

// ---------------------------------------------------------------------------------------------- heading (inferred)
const targetPoint = (D, L) => [L.tx, L.ty];

// Which way each robot faces, and each turret points. extra: further launches the simulation adds ([{ src, lf, tx, ty }]:
// counted fuel with no detected launch), aimed like the detected ones. A robot with a fixed shooter turns the side it
// fires from to its target around a launch; one with a turret keeps the heading of its driving, its turret turns. A
// measured heading replaces all of this (measureHeading)
export function computeHeadings(D, extra = []) {
  const fps = D.fps, f0 = D.f0, K = 4, SMOOTH = 7;
  for (const s of SLOTS) {
    const T = D.tracks[s], n = T.n, al = D.robots[s].alliance, X = T.rx, Y = T.ry, shooter = D.robots[s].shooter;
    const aim = new Float32Array(n).fill(NaN), at = new Int32Array(n).fill(-1);   // at: which launch it is aimed for
    const mine = D.launches.filter((L) => L.src === s).concat(extra.filter((L) => L.src === s)).sort((a, b) => a.lf - b.lf);
    const back = shooter.back180 && !shooter.turret ? Math.PI : 0;
    // while in a launch burst: face the target of the nearest launch of this robot (own hub if none)
    for (const [a, b] of D.shootRuns[s]) {
      const near = mine.filter((L) => L.lf >= a - 10 && L.lf <= b + 10);
      for (let f = a; f < b; f++) {
        const i = f - f0;
        if (i < 0 || i >= n) continue;
        let best = null, bd = 1e9;
        for (const L of near) { const d = Math.abs(L.lf - f); if (d < bd) { bd = d; best = L; } }
        const p = best ? targetPoint(D, best) : D.geo.hub[al];
        aim[i] = Math.atan2(p[1] - Y[i], p[0] - X[i]) + back;
        at[i] = best ? mine.indexOf(best) : -1;
      }
    }
    mine.forEach((L, q) => {
      const p = targetPoint(D, L);
      for (let f = L.lf - 15; f <= L.lf + 9; f++) {
        const i = f - f0;
        // between two launches: the nearer one's target
        if (i < 0 || i >= n || (at[i] >= 0 && Math.abs(mine[at[i]].lf - f) < Math.abs(L.lf - f))) continue;
        aim[i] = Math.atan2(p[1] - Y[i], p[0] - X[i]) + back;
        at[i] = q;
      }
    });
    if (shooter.turret) aim.fill(NaN);
    const tgt = new Float32Array(n);
    let prev = NaN;
    for (let i = 0; i < n; i++) {
      let d = aim[i];
      if (Number.isNaN(d)) {
        let a = Math.max(0, i - K), b = Math.min(n - 1, i + K);
        if (T.gaps) {                    // autoscout: never across a gap, where the position jumps
          if (T.ns[i]) { tgt[i] = prev; continue; }
          while (T.ns[a]) a++;
          while (T.ns[b]) b--;
          for (let k = a; k < i; k++) if (T.ns[k]) a = k + 1;
          for (let k = b; k > i; k--) if (T.ns[k]) b = k - 1;
          if (a === b) { tgt[i] = prev; continue; }
        }
        const dt = (b - a) / fps;
        const vx = (X[b] - X[a]) / dt, vy = (Y[b] - Y[a]) / dt;
        if (Math.hypot(vx, vy) > (T.gaps ? 0.6 : 0.35)) {
          d = Math.atan2(vy, vx);
          // autoscout, 2025: which end leads is not known and robots back away from the REEF, so the nearer one does
          if (D.game === 2025 && !Number.isNaN(prev) && Math.abs(wrap(d - prev)) > Math.PI / 2) d = wrap(d + Math.PI);
        }
      }
      tgt[i] = Number.isNaN(d) ? prev : d;
      if (!Number.isNaN(d)) prev = d;
    }
    // before the first known direction: face away from the own alliance wall
    const firstOk = tgt.findIndex((v) => !Number.isNaN(v));
    const start = firstOk >= 0 ? tgt[firstOk] : al === "red" ? Math.PI : 0;
    for (let i = 0; i < n && Number.isNaN(tgt[i]); i++) tgt[i] = start;
    // unwrap, then a centred moving average (no lag, no change of position)
    const u = new Float64Array(n);
    u[0] = tgt[0];
    for (let i = 1; i < n; i++) u[i] = u[i - 1] + wrap(tgt[i] - u[i - 1]);
    const c = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) c[i + 1] = c[i] + u[i];
    const head = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - SMOOTH), b = Math.min(n - 1, i + SMOOTH);
      head[i] = (c[b + 1] - c[a]) / (b - a + 1);
    }
    T.hm = T.he ? measureHeading(T, head, f0, fps) : null;
    T.head = head;
    T.tur = shooter.turret ? shooter.lanes.map((y) => turretTrack(D, T, y, al, mine, at)) : null;
    // not seen: heading and turrets stay as they were last seen
    for (let i = 0; i < n; i++) if (T.ns[i]) { const h = T.hold[i]; head[i] = head[h]; if (T.hm) T.hm[i] = 0; if (T.tur) for (const a of T.tur) a[i] = a[h]; }
  }
}
// One turret's direction (field frame, radians, unwrapped) at every frame: at the own hub, or around a launch at that
// launch's target; at most TURRET_RATE, eased both ways in time so that it is there when the launch comes
export const TURRET_RATE = 8;                      // rad/s (est.)
function turretTrack(D, T, y, al, mine, at) {
  const n = T.n, u = new Float64Array(n), hub = D.geo.hub[al], step = TURRET_RATE / D.fps;
  for (let i = 0; i < n; i++) {
    const c = Math.cos(T.head[i]), s = Math.sin(T.head[i]), px = T.rx[i] + TURRET_X * c - y * s, py = T.ry[i] + TURRET_X * s + y * c;
    const p = at[i] >= 0 ? targetPoint(D, mine[at[i]]) : hub, a = Math.atan2(p[1] - py, p[0] - px);
    u[i] = i ? u[i - 1] + wrap(a - u[i - 1]) : a;
  }
  const f = u.slice(), b = u.slice();
  for (let i = 1; i < n; i++) f[i] = clamp(u[i], f[i - 1] - step, f[i - 1] + step);
  for (let i = n - 2; i >= 0; i--) b[i] = clamp(u[i], b[i + 1] - step, b[i + 1] + step);
  const out = new Float32Array(n), h = 3, cum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) cum[i + 1] = cum[i] + (f[i] + b[i]) / 2;
  for (let i = 0; i < n; i++) { const p = Math.max(0, i - h), q = Math.min(n - 1, i + h); out[i] = (cum[q + 1] - cum[p]) / (q - p + 1); }
  return out;
}

// ---------------------------------------------------------------------------------------------- simulation
// Everything below is a simulation kept consistent with the measured launches and score bar, and with the fuel count:
// every ball is on the carpet, in a robot, in the air, inside a hub or in an outpost (chute / corral) at all times.
//
// Rules used (the manual where it says so, otherwise assumptions):
//  - start: 8 preloaded per robot, 24 per depot, 24 per outpost chute, 360 in the neutral zone [6.3.4]. A robot whose
//    team did not play (D.dnp) starts empty: "a FUEL not pre-loaded in a ROBOT is staged in the NEUTRAL ZONE" [6.3.4 C],
//    so its 8 are added to the neutral zone (where exactly is assumed, see below). It never takes in, carries,
//    launches or feeds fuel and is given no unseen shot
//  - a robot takes in a ball it drives over on its intake side while it is collecting: it collects when it has fewer
//    balls than it will launch in the next LOOKAHEAD seconds (its detected launches plus score-bar fuel given to it)
//    plus 3, up to its type's capacity, at its type's intake rate. The intake test runs first each frame; any ball
//    the robot does not take is a solid obstacle its bumpers shove (physics.js)
//  - a robot at its own outpost is fed from the chute (G425 A) while it is collecting
//  - a ball that ends up in the outpost's floor opening goes to that outpost's stock (G405 exception, G427)
//  - a launch takes one carried ball. With none carried: the nearest ball on the carpet within TAKE_R (it rolls in);
//    with none there either, the launch is drawn faint ("unsourced") and vanishes: it adds nothing anywhere
//  - a human-player throw takes one ball from the outpost stock; with none there, the nearest ball on the carpet within
//    HP_BACK_R of the outpost (pushed back in through the floor opening), else one from an own robot parked at the
//    outpost (it fed the corral); otherwise it is drawn faint like an unsourced launch
//  - a ball that goes into a hub is followed through it: funnel, throat, ramp, out through one of four exits on the
//    neutral-zone side [5.4], then on as a ball on the floor (physics.js createHubs)
//  - a detected hub shot that no score-bar count matches, arriving while its hub counts, is a miss: off the rim
//  - passes, misses and hub exits come down with their arrival speed and then bounce, roll and rest (physics.js)
//  - score-bar fuel no detected launch accounts for: one ball from a robot of that alliance inside its own alliance
//    zone (one that is launching first, else the nearest to the hub); if none has a ball, the count only flashes
//  - a robot NOT SEEN (markNotSeen) takes part in nothing that needs its position: no pick-up, no chute feed, not the
//    human player's feeder, not the source of an unseen shot, no bumper box in the ball physics, no contact ring. Its
//    detected launches stay (measured flights): from its hopper count, starting at the launch's measured point (else
//    its last seen position) at its shooter height; with an empty hopper the floor ball is looked for around there
export const LOOKAHEAD_S = 40;
export const TAKE_R = 5.0;
export const INTAKE_REACH = 0.35;                 // how far ahead of the bumper the intake grabs (assumed)
export const HP_BACK_R = 4.0;                     // a ball this close to an empty outpost is taken back in (assumed)
export const OUTPOST_FEED_RATE = 6;               // balls per second through the chute door (assumed)
const TURN_S = 0.5;                               // a robot turns to a launch it was not foreseen for this long before and after it (faceFor)

// onFrame(f, S, lives), optional: called when frame f has been worked out, with everything so far: S (the same object that
// is returned at the end; its lives, stats and mem are filled only then) and lives, two lists: the balls on the floor, the
// balls in the hubs. It must change nothing (simulateInParts below)
export function simulate(D, onFrame = null) {
  const g = D.geo, fps = D.fps, f0 = D.f0, n = D.n, N = D.N;
  const rng = mulberry32(2026);
  // did not play: no ball source at all (no preload, no pick-ups, no outpost feed, no unseen shot). The older no-track
  // case (D.absent without D.dnp) is unchanged: it keeps its preload, parked behind its driver station
  const dnp = D.dnp || {};
  const fEnd = f0 + n - 1;
  const S = { lives: [], flights: [], contacts: [], hop: {}, chute: { red: new Int16Array(N), blue: new Int16Array(N) },
    hubFlash: { red: [], blue: [] }, stats: {}, count: {} };
  const cnt = { floor: new Int16Array(N), air: new Int16Array(N), hub: new Int16Array(N), robots: new Int16Array(N), outposts: new Int16Array(N) };
  S.count = cnt;

  // ---- flight geometry
  const hubXY = (al) => g.hub[al];
  const nearHubPath = (x0, y0, x1, y1) => {
    for (const al of ["red", "blue"]) {
      const [hx, hy] = g.hub[al];
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy || 1;
      const u = clamp(((hx - x0) * dx + (hy - y0) * dy) / l2, 0, 1);
      if (Math.hypot(x0 + u * dx - hx, y0 + u * dy - hy) < g.HUB_HALF + 0.6) return true;
    }
    return false;
  };
  // where a ball leaves robot src at frame f from one of its shooter's lanes (or heads), in the field frame
  const outlet = (src, f, lane, off = 0) => {
    const p = poseAt(D, src, f), S = D.robots[src].shooter, c = Math.cos(p.h), s = Math.sin(p.h), y = S.lanes[lane] || 0;
    const lx = S.turret ? TURRET_X : SHOOTER_X + (S.back180 ? -SHOOTER_OUT : SHOOTER_OUT), ex = S.turret ? SHOOTER_OUT : 0, a = S.turret ? p.tur[lane] ?? p.h : 0, b = S.turret ? a : p.h;
    return [p.x + lx * c - y * s + ex * Math.cos(a) - off * Math.sin(b), p.y + lx * s + y * c + ex * Math.sin(a) + off * Math.cos(b), D.robots[src].spec.shooterZ + g.groundZ(p.x, p.y)];
  };
  // from: [x, y] where a launch by a robot not seen starts (its measured launch point, else the robot's last seen
  // position; classifyLaunches), at that robot's shooter height; null: at the robot's shooter
  function makeFlight(src, al, hp, lf, kind, tx, ty, obsT, from = null, lane = 0) {
    let x0, y0, z0;
    if (hp) {
      const o = g.outpost[al];
      x0 = al === "red" ? g.L + 0.35 : -0.35; y0 = o.y; z0 = 1.9; // behind the alliance wall at the outpost
    } else if (from) {
      [x0, y0] = from; z0 = D.robots[src].spec.shooterZ + g.groundZ(x0, y0);
    } else {
      [x0, y0, z0] = outlet(src, lf, lane);
    }
    let x1 = tx, y1 = ty, z1;
    if (kind === "h" || kind === "m") z1 = HUB_TOP_Z + BALL_R;   // ends as it drops through the opening (or hits the rim)
    else {
      x1 = clamp(x1, 0.12, g.L - 0.12); y1 = clamp(y1, 0.12, g.W - 0.12);
      z1 = BALL_R + g.groundZ(x1, y1);
    }
    const d = Math.hypot(x1 - x0, y1 - y0);
    const atHub = kind === "h" || kind === "m";
    let H = atHub ? clamp(2.5 + 0.1 * d, 2.6, 3.8) : clamp(1.6 + 0.18 * d, 2.0, 5.0);
    if (!atHub && nearHubPath(x0, y0, x1, y1)) H = Math.max(H, 3.7); // over the hub and its 120 in net
    const apex = Math.max(H, z0 + 0.3, z1 + 0.3);
    const vzH = Math.sqrt(2 * G * (apex - z0));
    const TH = (vzH + Math.sqrt(Math.max(0, vzH * vzH - 2 * G * (z1 - z0)))) / G;
    const Ts = obsT ? clamp(obsT, TH * 0.9, TH * 1.25) : TH;
    const vz = (z1 - z0 + 0.5 * G * Ts * Ts) / Ts;
    return { lf, T: Ts * fps, Ts, x0, y0, z0, x1, y1, z1, vz, kind, al, src, hp, lane };
  }

  // autoscout: a flight that was measured keeps its start, its time in the air and where it came down
  function measured(F, [Ts, x0, y0, z0, x1, y1]) {
    [F.x0, F.y0, F.z0, F.x1, F.y1] = [x0, y0, z0, x1, y1].map((v) => v / 100);
    F.arc = true;
    F.Ts = Math.max(Ts, 0.1); F.T = F.Ts * fps;
    if (F.kind === "h") {                                    // into the opening, clear of its rim
      const [hx, hy] = g.hub[F.al], r = Math.hypot(F.x1 - hx, F.y1 - hy), k = r > 0.40 ? 0.40 / r : 1;
      F.off = [F.x1 - hx, F.y1 - hy]; F.x1 = hx + F.off[0] * k; F.y1 = hy + F.off[1] * k;
    } else { F.x1 = clamp(F.x1, 0.12, g.L - 0.12); F.y1 = clamp(F.y1, 0.12, g.W - 0.12); }
    F.vz = (F.z1 - F.z0 + 0.5 * G * F.Ts * F.Ts) / F.Ts;
    return F;
  }

  // Scoring shots do not all drop through the centre of the opening: each one ends at its own point inside the
  // hexagon (simulated; nothing measures where a ball enters). The spread is wider along the shot than across it and
  // stays 0.40 m from the centre, so the ball clears the rim (41.93 in across the flats). Balls from a wide shooter's lanes
  // come in side by side, as they left. No two balls reach the rim in the same place at the same time: a point too near
  // another arrival is drawn again. It has its own seed and moves only the end point, never a launch or a flight time.
  const rngHub = mulberry32(72);
  const bell = () => rngHub() + rngHub() + rngHub() - 1.5;   // roughly normal, sd 0.5
  function scatterHub(F) {
    let ux = F.x1 - F.x0, uy = F.y1 - F.y0;
    const ul = Math.hypot(ux, uy) || 1; ux /= ul; uy /= ul;
    const S = F.hp ? null : D.robots[F.src].shooter, wide = S && !S.turret && S.lanes.length > 1;
    // which side of the shot the lane is on: the lanes run across the robot, whose firing side faces the hub
    const off = wide ? clamp(S.lanes[F.lane] * (S.back180 ? -1 : 1), -0.26, 0.26) : 0, spread = wide ? 0.1 : 0.3;
    const cx = F.x1, cy = F.y1, tA = F.lf + F.T, all = arrivals[F.al], close = all.filter((o) => Math.abs(o[0] - tA) < 4);   // (4 frames)
    let best = null, gap = -1;
    for (let k = 0; k < 120 && gap < 1.12 * 2 * BALL_R; k++) {
      let a = bell() * 0.42, b = off + bell() * (spread + 0.012 * k);      // along the shot, across it (m)
      const r = Math.hypot(a, b);
      if (r > 0.40) { a *= 0.40 / r; b *= 0.40 / r; }
      const x = cx + ux * a - uy * b, y = cy + uy * a + ux * b;
      let d = 9;                                               // to the nearest other ball, both near the rim (they fall at about 4 m/s)
      for (const o of close) d = Math.min(d, Math.hypot(o[1] - x, o[2] - y, (Math.abs(o[0] - tA) / fps) * 4));
      if (d > gap) { gap = d; best = [x, y]; }
    }
    [F.x1, F.y1] = best;
    all.push([tA, F.x1, F.y1]);
    return F;
  }
  const arrivals = { red: [], blue: [] };

  // start a flight at its lane's outlet; its end and its time stay
  // balls from one lane on the same frame leave side by side: how far out the one after k others is
  const twin = (k) => (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (2 * BALL_R + 0.01);
  const aimFrom = (F, off = 0) => {
    [F.x0, F.y0, F.z0] = outlet(F.src, F.lf, F.lane, off);
    F.vz = (F.z1 - F.z0 + 0.5 * G * F.Ts * F.Ts) / F.Ts;
  };

  // ---- 1. detected launches
  const launches = [];
  for (const L of D.launches) {
    if (L.lf < f0 || L.lf >= fEnd) continue;
    const from = !L.hp && L.ns ? [L.rx, L.ry] : null;
    const F = makeFlight(L.src, L.al, L.hp, L.lf, L.kind, L.tx, L.ty, (L.ef - L.lf) / fps, from);
    if (L.arc) measured(F, L.arc);
    F.L = L; F.conv = L.conv; F.from = from;
    launches.push(F);
  }
  launches.sort((a, b) => a.lf - b.lf);

  // ---- 2. score-bar fuel: match each counted ball to a detected hub arrival; the rest is given to a robot in its zone
  const unseen = [];
  for (const al of ["red", "blue"]) {
    const arr = launches.filter((F) => F.kind === "h" && F.al === al).map((F) => ({ f: F.lf + F.T, used: false, F })).sort((a, b) => a.f - b.f);
    const cp = D.raw.counts ? [] : (D.raw.overlay && D.raw.overlay[`${al}_fuel`]) || [];
    // autoscout: every counted ball comes with the robot it was credited to (or none). It takes that robot's own
    // earliest unused launch; with none there, that robot sends one that was not seen; credited to nobody, any launch
    // of the alliance will do, and without one the count only flashes
    for (const [f, slot] of (D.raw.counts && D.raw.counts[al]) || []) {
      S.hubFlash[al].push(f);
      const fits = (a) => !a.used && !(a.F.L.arc && a.F.L.arc[7] === 0) && f - a.f >= -45 && f - a.f <= 75;   // (a measured miss is one)
      const best = arr.find((a) => fits(a) && a.F.src === slot) || (slot ? null : arr.find(fits));
      if (best) best.used = true; else unseen.push({ f, al, slot, credited: true });
    }
    let last = 0;
    for (const [f, v] of cp) {
      if (v === null) continue;
      for (let k = 0; k < v - last; k++) {
        S.hubFlash[al].push(f);
        // the earliest unused detected arrival from 1.5 s after to 2.5 s before the count (keeps the order of a burst)
        let best = null;
        for (const a of arr) { if (a.used) continue; const dd = f - a.f; if (dd >= -45 && dd <= 75) { best = a; break; } }
        if (best) best.used = true; else unseen.push({ f, al });
      }
      if (v > last) last = v;
    }
    // a detected hub shot no score-bar count matches, arriving while its hub counts, is drawn as a miss: it hits the
    // rim and drops to the carpet (decided by the measured score bar, never by the physics)
    for (const a of arr) {
      if (a.used) continue;
      const fa = clamp(Math.round(a.f), 0, N - 1), ph = (D.ov.phase || [])[fa], arrow = D.ov[`${al}_arrow`];
      const counting = (ph === "auto" || ph === "teleop") && (!arrow || arrow[fa] === 1);
      if (!counting) { S.stats.inactiveIn = (S.stats.inactiveIn || 0) + 1; continue; }
      const F = a.F, [hx, hy] = g.hub[al];
      let ux = hx - F.x0, uy = hy - F.y0;
      const ul = Math.hypot(ux, uy) || 1; ux /= ul; uy /= ul;
      const nearSide = rng() < 0.65;
      const th = F.arc && Math.hypot(...F.off) > 0.2 ? Math.atan2(F.off[1], F.off[0]) : Math.atan2(nearSide ? -uy : uy, nearSide ? -ux : ux) + (rng() - 0.5) * 1.2;
      const c = Math.cos(th), sn = Math.sin(th);
      const rf = (41.93 * IN) / Math.sqrt(3);
      const r = Math.max(rf + BALL_R + 0.01, (g.HUB_HALF + BALL_R + 0.01) / Math.max(Math.abs(c), Math.abs(sn)));
      const M = makeFlight(F.src, al, F.hp, F.lf, "m", hx + c * r, hy + sn * r, F.L ? (F.L.ef - F.L.lf) / fps : null, F.from);
      if (F.arc) { Object.assign(M, { x0: F.x0, y0: F.y0, z0: F.z0, Ts: F.Ts, T: F.T }); M.vz = (M.z1 - M.z0 + 0.5 * G * M.Ts * M.Ts) / M.Ts; }
      Object.assign(F, M, { L: F.L, conv: F.conv, from: F.from, miss: true, rimN: [c, sn], near: nearSide, lane: F.lane });
    }
  }
  // who most likely launched it: in its own zone, launching, else nearest to the hub (decided now for the look-ahead).
  // A robot not seen at f is never chosen (its position is not known)
  const inZoneRobots = (al, f) => SLOTS.filter((s) => D.robots[s].alliance === al && !D.absent[s]).map((s) => {
    const p = poseAt(D, s, f), [hx, hy] = hubXY(al);
    return { s, p, ok: f >= f0 && f <= fEnd && !p.ns && g.inOwnZone(al, p.x), shooting: D.shoot[s][clamp(f, 0, N - 1)] === 1 || D.shoot[s][clamp(f - 20, 0, N - 1)] === 1, d: Math.hypot(p.x - hx, p.y - hy) };
  }).filter((q) => q.ok).sort((a, b) => (b.shooting - a.shooting) || (a.d - b.d));
  for (const u of unseen) {
    u.lf = Math.round(u.f - 1.1 * fps);       // launched ~1.1 s before it was counted
    const c = inZoneRobots(u.al, u.lf).filter((q) => !u.credited || q.s === u.slot);
    u.pre = c.length ? c[0].s : null;
  }
  groupVolleys(D, unseen, fps);
  // robots turn (or turn their turrets) to these launches too; then every flight starts at its lane's outlet as the
  // robot stands at that moment. Launch frames and flight times stay as they are
  computeHeadings(D, unseen.filter((u) => u.pre).map((u) => ({ src: u.pre, lf: u.lf, tx: g.hub[u.al][0], ty: g.hub[u.al][1] })));
  const busy = Object.fromEntries(SLOTS.map((s) => [s, D.robots[s].shooter.lanes.map(() => new Uint8Array(n + 1))]));   // which frames each lane launches on
  const rngLane = mulberry32(2935);
  // a launch that falls to another robot than foreseen (the first had no ball left): a robot with a fixed shooter turns
  // to it in the half second before (from its last launch, if that is nearer) and back to its way after, the short way
  const faceFor = (src, f, p) => {
    const T = D.tracks[src], S = D.robots[src].shooter, i = f - f0, H = Math.round(TURN_S * fps);
    const free = (k) => !T.ns[k] && !(T.hm && T.hm[k]);              // a measured heading is never turned
    if (S.turret || i < 0 || i >= n || !free(i)) return;
    let last = f - 1;
    while (f - last < H && !busy[src].some((B) => B[last - f0])) last--;
    let a = i, b = i;
    while (a > 0 && free(a - 1) && i - a < Math.max(4, Math.min(H, f - last))) a--;
    while (b < n - 1 && free(b + 1) && b - i < H) b++;
    const ha = T.head[a], hb = T.head[b], to = Math.atan2(p[1] - T.y[i], p[0] - T.x[i]) + (S.back180 ? Math.PI : 0), ease = (u) => u * u * (3 - 2 * u);
    for (let k = a; k <= i; k++) T.head[k] = ha + wrap(to - ha) * (i > a ? ease((k - a) / (i - a)) : 1);
    for (let k = i + 1; k <= b; k++) T.head[k] = to + wrap(hb - to) * ease((k - i) / (b - i));
  };
  // the lane that has rested longest around frame f (the balls of a volley so leave from different ones), and how long
  const restedLane = (src, f) => {
    let best = 0, rest = -1;
    const B = busy[src], k0 = Math.floor(rngLane() * B.length);
    for (let k = 0; k < B.length; k++) {
      const q = (k + k0) % B.length;
      let r = 0;                                               // (off either end of the video: undefined, free)
      while (r < 60 && !B[q][f - f0 - r] && !B[q][f - f0 + r]) r++;
      if (r > rest) { rest = r; best = q; }
    }
    return [best, rest];
  };
  for (const F of launches) {
    if (F.arc) { if (!F.hp) busy[F.src][F.lane][F.lf - f0]++; continue; }
    if (!F.hp && !F.from) { F.lane = restedLane(F.src, F.lf)[0]; aimFrom(F, twin(busy[F.src][F.lane][F.lf - f0]++)); }
    if (F.kind === "h") { scatterHub(F); }
  }

  // ---- demand per robot (look-ahead for collecting)
  const needs = {};
  SLOTS.forEach((s) => (needs[s] = []));
  for (const F of launches) if (!F.hp) needs[F.src].push(F.lf);
  for (const u of unseen) if (u.pre) needs[u.pre].push(u.lf);
  const needCum = {};
  for (const s of SLOTS) {
    const a = new Int32Array(N + 1);
    for (const f of needs[s]) if (f >= 0 && f < N) a[f + 1]++;
    for (let f = 0; f < N; f++) a[f + 1] += a[f];
    needCum[s] = a;
  }
  const LOOK = Math.round(LOOKAHEAD_S * fps);
  const demand = (s, f) => needCum[s][Math.min(N, f + LOOK)] - needCum[s][Math.min(N, f)];

  // ---- 3. contacts between robots (from the measured positions only): bumpers touching and closing in
  // autoscout: our positions are good to about a third of a metre, too coarse to say that two robots touched
  const lastContact = new Map();
  for (let i = 1; i < n && !D.raw.counts; i++) {
    for (let a = 0; a < 6; a++) for (let b = a + 1; b < 6; b++) {
      const A = D.tracks[SLOTS[a]], B = D.tracks[SLOTS[b]];
      if (A.ns[i] || A.ns[i - 1] || B.ns[i] || B.ns[i - 1]) continue;   // not seen: no contact with it
      const ex = A.x[i] - B.x[i], ey = A.y[i] - B.y[i];
      if (ex > 1 || ex < -1 || ey > 1 || ey < -1) continue;            // (far apart: most of the time)
      const d = Math.hypot(ex, ey);
      const dp = Math.hypot(A.x[i - 1] - B.x[i - 1], A.y[i - 1] - B.y[i - 1]);
      if (d < 2 * ROBOT_HALF + 0.03 && dp >= 2 * ROBOT_HALF + 0.03 && (dp - d) * fps > 0.3) {
        const key = a * 6 + b;
        if (i - (lastContact.get(key) ?? -1e9) < fps) continue;
        lastContact.set(key, i);
        S.contacts.push({ f: i + f0, x: (A.x[i] + B.x[i]) / 2, y: (A.y[i] + B.y[i]) / 2, a: SLOTS[a], b: SLOTS[b] });
      }
    }
  }

  // ---- 4. the floor (ball physics, physics.js) and the frame-by-frame simulation
  const floor = createFloor(g, { R: BALL_R, robotHalf: ROBOT_HALF, fps });
  let floorN = 0, airN = 0;
  const hubs = createHubs(g, { R: BALL_R, fps, random: mulberry32(735) });
  const hubN = { red: 0, blue: 0 };
  const stock = { red: CHUTE_START, blue: CHUTE_START };
  let corralIn = 0;
  // a ball in the outpost's floor opening (32 in wide) goes to that alliance's outpost (corral)
  const opR = g.outpost.red, opB = g.outpost.blue;
  const inOutpostOpening = (x, y) => (Math.abs(x - opR.x) < 0.16 && Math.abs(y - opR.y) < 16 * IN ? "red"
    : Math.abs(x - opB.x) < 0.16 && Math.abs(y - opB.y) < 16 * IN ? "blue" : null);
  const spawn = (f, x, y, z, vx, vy, vz, extra) => {
    const op = inOutpostOpening(x, y);
    if (op && f > f0 && (z === undefined || z < 0.25)) { stock[op]++; corralIn++; return null; }
    floorN++;
    return floor.spawn(f, x, y, z, vx, vy, vz, extra);
  };
  const endLife = (life, f, end, by) => { floor.end(life, f, end, by); floorN--; };
  // autoscout: the balls the wide camera saw on the carpet
  const seen = D.raw.seenFuel || null, seenLives = [];
  const isOpen = (x, y) => {
    if (!seen) return false;
    const i = Math.floor(x / seen.cell), j = Math.floor(y / seen.cell);
    return i >= 0 && j >= 0 && i < seen.nx && j < seen.ny && seen.open[j * seen.nx + i] === "1";
  };
  const place = (x, y) => { if (!isOpen(x, y)) spawn(f0, x, y); };         // the balls that start on the carpet

  // neutral zone: box 206 in (across) x 72 in (along the field) at the centre [6.3.4.1], 360 FUEL
  const bx = 72 * IN, by = 206 * IN, nx = 12, ny = 30;
  // (autoscout: the export has these ball by ball where the camera saw the box: seen.block)
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny && !(seen && seen.block); j++) {
    const x = g.cx - bx / 2 + (i + 0.5) * (bx / nx) + (rng() - 0.5) * 0.002;
    const y = g.cy - by / 2 + (j + 0.5) * (by / ny) + (rng() - 0.5) * 0.02;
    place(x, y);
  }
  // depots: 24 each [6.3.4 A]
  for (const al of ["red", "blue"]) {
    const b = g.depotBox[al], m = 3.2 * IN;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 6; j++) {
      const x = b.x0 + m + (i + 0.5) * ((b.x1 - b.x0 - 2 * m) / 4);
      const y = b.y0 + m + (j + 0.5) * ((b.y1 - b.y0 - 2 * m) / 6);
      place(x, y);
    }
  }
  // the preload of a robot that did not play: 8 more in the NEUTRAL ZONE [6.3.4 C, D: 360 to 408 there, depending on
  // the preloads]. ASSUMPTION of the simulation: the manual says only "the NEUTRAL ZONE"; the box above is already full,
  // so they go in one extra column on each side of it (half a cell outside its 72 in depth, toward each alliance),
  // centred across the field at the box's spacing. Own seed, so the rest of the simulation draws the same numbers
  const dnpN = SLOTS.filter((s) => dnp[s]).length * PRELOAD;
  if (dnpN) {
    const rx = mulberry32(408), side = [Math.ceil(dnpN / 2), Math.floor(dnpN / 2)];
    for (const [k, sg] of [[0, -1], [1, 1]]) {
      const m = side[k], x = g.cx + sg * (bx / 2 + bx / nx / 2);
      for (let j = 0; j < m; j++) {
        const y = g.cy + (j - (m - 1) / 2) * (by / ny) + (rx() - 0.5) * 0.02;
        place(x + (rx() - 0.5) * 0.002, y);
      }
    }
  }
  // events per frame (more are added while running: arrivals, landings, exits)
  const ev = new Map();
  const at = (f, e) => { f = Math.max(0, Math.round(f)); (ev.get(f) || ev.set(f, []).get(f)).push(e); };
  for (const F of launches) at(F.lf, { k: "launch", F });
  for (const u of unseen) at(u.lf, { k: "unseen", u });
  if (seen) seen.balls.forEach((b, i) => {
    const m = b.length / 3, keys = new Float32Array(4 * m);
    for (let k = 0; k < m; k++) keys.set([b[3 * k], b[3 * k + 1], b[3 * k + 2], BALL_R + g.groundZ(b[3 * k + 1], b[3 * k + 2])], 4 * k);
    const life = { id: 2e6 + i, t0: b[0], t1: Infinity, end: 6, by: -1, kf: keys, x: b[3 * m - 2], y: b[3 * m - 1], seen: 1 };
    at(b[0], { k: "seen", life }); at(b[3 * m - 3] + 1, { k: "gone", life });
  });

  const spec = Object.fromEntries(SLOTS.map((s) => [s, D.robots[s].spec]));
  const hop = {}, tokens = {}, hopArr = {}, feedT = {};
  SLOTS.forEach((s) => { hop[s] = dnp[s] ? 0 : PRELOAD; tokens[s] = 0; feedT[s] = 0; hopArr[s] = new Int16Array(n); });
  S.hop = hopArr;
  const st = { ghost: 0, ghostHP: 0, far: 0, unseenFromRobot: 0, unseenFlashOnly: 0, pickups: 0,
    outpostFeeds: 0, robotToHP: 0, hpFromFloor: 0, corralIn: 0, missOff: 0, converted: launches.filter((F) => F.conv).length,
    convertedFitLand: launches.filter((F) => F.conv && F.L.fitLand).length, misses: launches.filter((F) => F.miss).length,
    inactiveIn: S.stats.inactiveIn || 0, absorbed: 0,
    // launches by a robot not seen: started at the launch's measured point, or at the robot's last seen position
    nsLaunches: launches.filter((F) => F.from).length, nsFromPoint: launches.filter((F) => F.from && F.L.fromPt).length,
    nsFromLastSeen: launches.filter((F) => F.from && !F.L.fromPt).length };
  // not seen at absolute frame f (false outside the tracked range)
  const nsAt = (s, f) => { const i = f - f0; return i >= 0 && i < n && D.tracks[s].ns[i] === 1; };
  const hw = ROBOT_HALF + 0.02;
  const slotIdx = Object.fromEntries(SLOTS.map((s, i) => [s, i]));
  const wants = (s, f) => hop[s] < Math.min(spec[s].cap, demand(s, f) + 3);

  const nearestFloor = (x, y, R) => floor.nearest(x, y, R);
  // a ball leaves the hopper (or the outpost) into the air; it arrives / lands later
  const fly = (F, f) => {
    airN++;
    S.flights.push(F);
    // a flight that goes on (into the hub, off the rim, onto the carpet) is taken up at the very moment it ends, in the
    // frame that moment lies in
    at(F.kind === "x" ? F.lf + F.T : Math.floor(F.lf + F.T), { k: F.kind === "h" ? "arrive" : F.kind === "x" ? "feed" : F.kind === "m" ? "rim" : "land", F });
  };

  for (let f = 0; f < N; f++) {
    const evs = ev.get(f);
    if (evs) for (let q = 0; q < evs.length; q++) {
      const e = evs[q];
      if (e.k === "launch") {
        const F = e.F;
        if (F.hp) {
          if (stock[F.al] > 0) { stock[F.al]--; fly(F, f); continue; }
          if (seen) { fly(F, f); continue; }
          // the human player has nothing: a ball near the outpost was pushed back in through the floor opening
          const o = g.outpost[F.al];
          const back = nearestFloor(o.x + (F.al === "red" ? -0.2 : 0.2), o.y, HP_BACK_R);
          if (back) { endLife(back, f, 3, -1); back.ox = o.x; back.oy = o.y; st.hpFromFloor++; fly(F, f); continue; }
          // or an own robot parked at the outpost fed the corral
          const feeder = SLOTS.find((s) => !dnp[s] && D.robots[s].alliance === F.al && hop[s] > 0 && f >= f0 && f <= fEnd && !nsAt(s, f) &&
            Math.hypot(D.tracks[s].x[f - f0] - o.x, D.tracks[s].y[f - f0] - o.y) < 1.5);
          if (feeder) { hop[feeder]--; st.robotToHP++; fly(F, f); continue; }
          F.ghost = true; st.ghostHP++; S.flights.push(F);
          continue;
        }
        if (hop[F.src] > 0) { hop[F.src]--; fly(F, f); continue; }
        if (seen) { st.uncounted = (st.uncounted || 0) + 1; fly(F, f); continue; }   // it held more than were seen going in
        // empty hopper: the nearest floor ball rolls in, to the robot, or for a robot not seen to the flight's start
        const i = clamp(f - f0, 0, n - 1), T = D.tracks[F.src];
        const cx = F.from ? F.from[0] : T.x[i], cy = F.from ? F.from[1] : T.y[i];
        const life = nearestFloor(cx, cy, TAKE_R);
        if (life) {
          endLife(life, f, 1, slotIdx[F.src]); life.far = Math.hypot(life.x - cx, life.y - cy); st.far++;
          if (F.from) { life.tox = cx; life.toy = cy; }
          fly(F, f); continue;
        }
        F.ghost = true; st.ghost++; S.flights.push(F);
      } else if (e.k === "unseen") {
        const u = e.u;
        const pp = u.pre ? poseAt(D, u.pre, f) : null;
        let src = u.pre && hop[u.pre] > 0 && !pp.ns && g.inOwnZone(u.al, pp.x) ? u.pre : null;
        if (!src && !u.credited) { const c = inZoneRobots(u.al, f).filter((q) => hop[q.s] > 0); src = c.length ? c[0].s : null; }
        // autoscout: never another robot than the credited one; out of balls, the nearest on the floor rolls in (as for a detected launch)
        if (!src && u.credited && u.pre && !pp.ns && g.inOwnZone(u.al, pp.x)) {
          const life = nearestFloor(pp.x, pp.y, TAKE_R);
          if (life) { endLife(life, f, 1, slotIdx[u.pre]); life.far = Math.hypot(life.x - pp.x, life.y - pp.y); st.far++; hop[u.pre]++; src = u.pre; }
        }
        if (!src && seen && u.credited && u.pre && !pp.ns && g.inOwnZone(u.al, pp.x)) { src = u.pre; hop[src]++; }
        if (!src) { st.unseenFlashOnly++; continue; }
        // no lane free just now (a lane needs LANE_REST_S between balls): a moment later
        let [lane, rest] = restedLane(src, f);
        if (rest < LANE_REST_S * fps && (u.wait = (u.wait || 0) + 1) <= 30) { at(f + 1, { k: "unseen", u }); continue; }
        const others = busy[src][lane][f - f0]++;
        if (src !== u.pre) faceFor(src, f, g.hub[u.al]);
        hop[src]--; st.unseenFromRobot++;
        const F = scatterHub(makeFlight(src, u.al, false, f, "h", ...g.hub[u.al], null, null, lane));
        if (others) aimFrom(F, twin(others));
        F.inferred = true; F.pre = u.pre;
        fly(F, f);
      } else if (e.k === "seen") {
        // a ball comes into sight: one that has just left a hub or landed there is this one
        const l = e.life, [, x, y] = l.kf;
        let old = null, bd = 1.0;
        for (const b of floor.near(x, y, 1.0, false)) { const d = Math.hypot(b.x - x, b.y - y); if (b.t0 > f - 2.5 * fps && d < bd) { bd = d; old = b; } }
        if (old) endLife(old, f, 6, -1);
        seenLives.push(l); floorN++;
      } else if (e.k === "gone") {
        // out of sight: into the robot beside it, or behind something, or no telling
        const l = e.life, i = clamp(f - f0, 0, n - 1), m = l.kf.length;
        let who = null, bd = ROBOT_HALF + 0.4;
        for (const s of SLOTS) {
          const T = D.tracks[s];
          if (dnp[s] || T.ns[i]) continue;
          const dx = l.x - T.x[i], dy = l.y - T.y[i], c = Math.cos(T.head[i]), sn = Math.sin(T.head[i]), d = Math.max(Math.abs(dx * c + dy * sn), Math.abs(dy * c - dx * sn));
          if (d < bd) { bd = d; who = s; }
        }
        l.t1 = f; floorN--;
        if (who) { l.end = 1; l.by = slotIdx[who]; hop[who]++; st.pickups++; st.seenPickups = (st.seenPickups || 0) + 1; } else if (m >= 8) {
          const dt = Math.max(1, l.kf[m - 4] - l.kf[m - 8]) / fps, vx = (l.x - l.kf[m - 7]) / dt, vy = (l.y - l.kf[m - 6]) / dt;
          if (Math.hypot(vx, vy) > 0.2 && !isOpen(l.x + 0.4 * vx, l.y + 0.4 * vy)) { l.next = spawn(f, l.x, l.y, undefined, vx, vy, 0); if (l.next) l.end = 7; }
        }
      } else if (e.k === "arrive") {
        if (e.F.ghost) continue;
        airN--; hubN[e.F.al]++;
        const F = e.F;
        F.next = hubs.enter(F.al, F.lf + F.T, F.x1, F.y1, F.z1, (F.x1 - F.x0) / F.Ts, (F.y1 - F.y0) / F.Ts, F.vz - G * F.Ts);
      } else if (e.k === "land") {
        // a pass / unknown launch comes down at its landing point with the speed it arrives with, then bounces
        if (e.F.ghost) continue;
        airN--;
        const F = e.F;
        F.next = spawn(F.lf + F.T, F.x1, F.y1, F.z1, (F.x1 - F.x0) / F.Ts, (F.y1 - F.y0) / F.Ts, F.vz - G * F.Ts, { launched: true });
      } else if (e.k === "rim") {
        // a miss: off the rim, away from the opening, then down past the hub body
        if (e.F.ghost) continue;
        airN--;
        const F = e.F, [nx, ny] = F.rimN, vx = (F.x1 - F.x0) / F.Ts, vy = (F.y1 - F.y0) / F.Ts, vz = F.vz - G * F.Ts;
        const vr = Math.max(0.6, Math.abs(vx * nx + vy * ny) * 0.45) * (0.8 + 0.4 * rng()), vt = (-vx * ny + vy * nx) * 0.5;
        F.next = spawn(F.lf + F.T, F.x1, F.y1, F.z1, nx * vr - ny * vt, ny * vr + nx * vt, Math.max(0.8, -vz * 0.35), { launched: true, miss: true });
        st.missOff = (st.missOff || 0) + 1;
      } else if (e.k === "feed") {
        airN--; hop[e.F.src]++;
      } else if (e.k === "exit") {
        // processed FUEL has left the HUB through one of four exits into the NEUTRAL ZONE [5.4]: on with the same
        // position and speed
        const b = e.b;
        hubN[b.al]--;
        b.life.next = spawn(f, b.x, b.y, b.z, b.vx, b.vy, b.vz, { exit: true });
      }
    }
    // robots: collect (intake side, wanting balls, rate permitting), get fed at the outpost, or push aside
    if (f >= f0 && f <= fEnd) {
      const i = f - f0;
      for (const s of SLOTS) {
        if (dnp[s]) continue;                  // did not play: nothing in, nothing fed (its hopper count stays 0)
        const T = D.tracks[s], x = T.x[i], y = T.y[i], h = T.head[i], al = D.robots[s].alliance;
        const c = Math.cos(h), sn = Math.sin(h);
        tokens[s] = Math.min(3, tokens[s] + spec[s].rate / fps);
        feedT[s] = Math.max(0, feedT[s] - 1);
        // not seen: no pick-up and no chute feed (its position is not known); the hopper count carries on
        if (T.ns[i]) { hopArr[s][i] = hop[s]; continue; }
        const want = wants(s, f);
        // outpost chute: the human player releases fuel through the chute door to a robot at the outpost (G425 A)
        const o = g.outpost[al];
        if (want && stock[al] > 0 && feedT[s] === 0 && Math.abs(x - o.x) < ROBOT_HALF + 0.3 && Math.abs(y - o.y) < 0.6) {
          stock[al]--; st.outpostFeeds++; feedT[s] = Math.round(fps / OUTPOST_FEED_RATE);
          const out = al === "red" ? 1 : -1;
          const F = { lf: f, T: 10, Ts: 10 / fps, x0: o.x + out * 0.05, y0: o.y, z0: 28.1 * IN + BALL_R, x1: x + c * 0.3, y1: y + sn * 0.3, z1: 0.25, vz: 0, kind: "x", al, src: s, hp: false };
          F.vz = (F.z1 - F.z0 + 0.5 * G * F.Ts * F.Ts) / F.Ts;
          fly(F, f);
        }
        // intake first: a ball in the intake zone (the front bumper and 0.35 m ahead of it, full width) is taken in when
        // the robot is collecting and its intake rate allows; every other ball it meets is shoved by the bumpers in the
        // physics step below
        if (want && hop[s] < spec[s].cap && tokens[s] >= 1) {
          const cand = floor.near(x + c * 0.3, y + sn * 0.3, hw + INTAKE_REACH).filter((b) => {
            const dx = b.x - x, dy = b.y - y, lx = dx * c + dy * sn, ly = -dx * sn + dy * c;
            b._lx = lx;
            return lx > -0.05 && lx < hw + INTAKE_REACH && Math.abs(ly) < hw + 0.04;
          }).sort((p, q) => p._lx - q._lx || p.id - q.id);
          for (const life of cand) {
            if (tokens[s] < 1 || hop[s] >= spec[s].cap) break;
            tokens[s] -= 1; hop[s]++; st.pickups++;
            endLife(life, f, 1, slotIdx[s]);
          }
        }
        hopArr[s][i] = hop[s];
      }
    }
    // ball physics from f to f + 1 with the robots as moving boxes
    if (f >= f0 && f < fEnd) {
      const i = f - f0;
      const rob = [];
      SLOTS.forEach((s, k) => {
        if (dnp[s]) return;                    // not on the field: no box to shove balls with
        const T = D.tracks[s];
        // not seen at either end of the step: no box (its position is not known, and the jump when it is seen again
        // must not sweep a box across the carpet)
        if (T.ns[i] || T.ns[i + 1]) return;
        // the heading turns the short way (faceFor can leave whole turns between two frames)
        // fresh: the first step after it was not seen (its box appears, perhaps on top of resting balls)
        rob.push({ slot: k, x0: T.x[i], y0: T.y[i], h0: T.head[i], x1: T.x[i + 1], y1: T.y[i + 1], h1: T.head[i] + wrap(T.head[i + 1] - T.head[i]), zTop: spec[s].height,
          fresh: i > 0 && T.ns[i - 1] === 1 });
      });
      const moved = floor.step(f, rob, inOutpostOpening);
      for (const b of moved) {
        if (b.t1 !== Infinity) continue;
        const op = inOutpostOpening(b.x, b.y);
        if (op && b.z < 0.25) { endLife(b, f + 1, 4, -1); stock[op]++; corralIn++; st.absorbed++; }
      }
    } else floor.step(f, [], () => false);
    // a simulated ball lying where the camera sees the carpet, and saw none
    if (seen && f % 5 === 0) for (const b of floor.lives) if (b.t1 === Infinity && f - b.t0 > 1.2 * fps && isOpen(b.x, b.y) && floor.grounded(b)) endLife(b, f, 6, -1);
    for (const b of hubs.step(f)) at(f + 1, { k: "exit", b });
    S.chute.red[f] = stock.red; S.chute.blue[f] = stock.blue;
    let hs = 0;
    for (const s of SLOTS) hs += hop[s];
    cnt.floor[f] = floorN; cnt.air[f] = airN; cnt.hub[f] = hubN.red + hubN.blue; cnt.robots[f] = hs;
    cnt.outposts[f] = stock.red + stock.blue;
    if (onFrame) onFrame(f, S, [floor.lives, hubs.lives, seenLives]);
  }
  st.corralIn = corralIn;
  // conservation check over the whole match
  let lo = 1e9, hi = -1e9;
  const total = new Int16Array(N);
  for (let f = 0; f < N; f++) {
    total[f] = cnt.floor[f] + cnt.air[f] + cnt.hub[f] + cnt.robots[f] + cnt.outposts[f];
    if (f >= f0) { lo = Math.min(lo, total[f]); hi = Math.max(hi, total[f]); }
  }
  cnt.total = total;
  // per-robot share of the match spent at capacity
  st.atCap = {};
  for (const s of SLOTS) { let k = 0; for (let i = 0; i < n; i++) if (hopArr[s][i] >= spec[s].cap) k++; st.atCap[s] = +(k / n).toFixed(3); }
  S.stats = { ...st, totalMin: lo, totalMax: hi, totalEnd: total[N - 1], unseen: unseen.length,
    unseenByAlliance: { red: unseen.filter((u) => u.al === "red").length, blue: unseen.filter((u) => u.al === "blue").length } };
  if (dnpN) S.stats.dnpNeutral = dnpN;           // preload balls of did-not-play robots staged in the neutral zone

  S.flights.sort((a, b) => a.lf - b.lf);
  S.mem = floor.finish();
  const hubKf = hubs.finish();
  S.mem.keyframes += hubKf; S.mem.bytes += hubKf * 16;
  S.lives = floor.lives.concat(hubs.lives, seenLives).sort((p, q) => p.t0 - q.t0 || p.id - q.id);
  const ps = floor.stats;
  Object.assign(S.stats, { shoves: ps.shoves, launchedBounced: ps.bounced, bounces: ps.bounces, clampWall: ps.clampWall,
    clampFloor: ps.clampFloor, clampAt: ps.clampAt, ballHits: ps.ballHits, keyframes: ps.keyframes, maxAwake: ps.maxAwake });
  // through the hubs: balls in, seconds inside (median, longest), how often the safety net was used, most at once
  const ht = hubs.stats.times.sort((a, b) => a - b);
  S.stats.hub = { entered: hubs.stats.entered, medianS: ht.length ? +ht[ht.length >> 1].toFixed(2) : 0, maxS: ht.length ? +ht[ht.length - 1].toFixed(2) : 0,
    guided: hubs.stats.guided, forced: hubs.stats.forced, most: hubs.stats.most };
  return S;
}

// ---------------------------------------------------------------------------------------------- the simulation in parts
// The simulation takes a second or more, so the replay runs it in a worker (sim-worker.js) and shows the balls as they
// come: simulateInParts() runs it and hands over what is new since the last part, joinParts() puts the parts together
// again. When the last part has come, the result has the same values as simulate()'s in everything the replay reads.
// The first part comes PART_AHEAD_S of match after the start time, the next ones every PART_EVERY_S of match.
//
// One part:
//   from, to   the video frames worked out since the last part (to is exclusive)
//   upTo       everything is final up to this frame (Infinity in the last part). A little before `to`, because a robot
//              can still be turned to a launch that comes up (faceFor)
//   lives      the balls that are new, moved or have ended: [{ ...LIFE_KEYS, at, n }]; their new keyframes are the n
//              values from `at` in kf, all balls in one array, so that it can be handed over without copying
//   flights    the flights that started, without what only the simulation needs (next, L)
//   chute, count   the values of the frames from .. to - 1 only
//   hop        per robot, the same frames, from track index hopAt on
//   head       per robot, its heading from track index headAt on: only as far as it can have changed
//   first      only in the first part: { tur, hm, contacts, hubFlash }, known for the whole match before the first frame
//   last       only in the last part: { stats, mem, ms }, ms: how long the simulation took
export const PART_AHEAD_S = 2, PART_EVERY_S = 20;
const LIFE_KEYS = ["id", "t0", "t1", "end", "by", "x", "y", "far", "tox", "toy", "ox", "oy", "seen"];
const COUNT_KEYS = ["floor", "air", "hub", "robots", "outposts"];

// start: the video frame the view starts at. send(part) is called while the simulation runs. Returns simulate()'s result
export function simulateInParts(D, start, send) {
  const { fps, f0, n, N } = D, turn = Math.max(4, Math.round(TURN_S * fps)), t0 = performance.now();
  const sent = new Map();                         // ball -> { n: keyframe values handed over, t1: its end then }
  let from = 0, flights = 0, next = Math.max(f0, start) + PART_AHEAD_S * fps + turn;

  function give(to, S, lives, last = null) {
    const part = { from, to, upTo: last ? Infinity : to - 1 - turn, lives: [], flights: [], hop: {}, chute: {}, count: {}, head: {} };
    let size = 0;
    const changed = [];
    for (const l of lives) {
      const had = sent.get(l);
      if (had && had.n === l.kf.length && had.t1 === l.t1) continue;
      changed.push([l, had ? had.n : 0]);
      size += l.kf.length - (had ? had.n : 0);
      sent.set(l, { n: l.kf.length, t1: l.t1 });
    }
    changed.sort(([p], [q]) => p.t0 - q.t0 || p.id - q.id);
    part.kf = new Float32Array(size);
    let at = 0;
    for (const [l, had] of changed) {
      const o = { at, n: l.kf.length - had };
      for (const k of LIFE_KEYS) if (l[k] !== undefined) o[k] = l[k];
      part.kf.set(l.kf.slice(had), at);
      at += o.n;
      part.lives.push(o);
    }
    part.flights = S.flights.slice(flights).map(({ next, L, ...F }) => F).sort((a, b) => a.lf - b.lf);
    flights = S.flights.length;
    for (const al of ["red", "blue"]) part.chute[al] = S.chute[al].slice(from, to);
    for (const k of COUNT_KEYS) part.count[k] = S.count[k].slice(from, to);
    // per track index i = frame - f0; the headings also a turn's length to both sides, all of them the first time
    const idx = (i) => Math.max(0, Math.min(n, i)), i0 = idx(from - f0), i1 = idx(to - f0);
    part.hopAt = i0; part.headAt = from === 0 ? 0 : idx(i0 - turn);
    for (const s of SLOTS) {
      part.hop[s] = S.hop[s].slice(i0, i1);
      part.head[s] = D.tracks[s].head.slice(part.headAt, from === 0 ? n : i1 + turn);
    }
    if (from === 0) {
      const per = (k) => Object.fromEntries(SLOTS.map((s) => [s, D.tracks[s][k]]));
      part.first = { tur: per("tur"), hm: per("hm"), contacts: S.contacts, hubFlash: S.hubFlash };
    }
    if (last) part.last = last;
    from = to;
    send(part);
  }

  const S = simulate(D, (f, S, [onFloor, inHubs, inSight]) => {
    if (f < next || f >= N - 1) return;
    next = f + PART_EVERY_S * fps;
    give(f + 1, S, onFloor.concat(inHubs, inSight));
  });
  give(N, S, S.lives, { stats: S.stats, mem: S.mem, ms: performance.now() - t0 });
  return S;
}

// Puts the parts together again. S has the shape of simulate()'s result and grows with every add(part); it may be read
// up to frame upTo (-1 before the first part). The headings and turrets the simulation worked out go into D, as
// simulate(D) itself would leave them
export function joinParts(D) {
  const { n, N } = D, frames = () => new Int16Array(N), byId = new Map();
  const S = { lives: [], flights: [], contacts: [], hop: Object.fromEntries(SLOTS.map((s) => [s, new Int16Array(n)])),
    chute: { red: frames(), blue: frames() }, hubFlash: { red: [], blue: [] }, stats: null, mem: null,
    count: Object.fromEntries([...COUNT_KEYS, "total"].map((k) => [k, frames()])) };
  const J = { S, upTo: -1, add };
  function add(part) {
    for (const { at, n: size, ...l } of part.lives) {
      const kf = part.kf.subarray(at, at + size), had = byId.get(l.id);
      if (!had) { l.kf = kf; byId.set(l.id, l); S.lives.push(l); continue; }      // (new balls start later than all before)
      const all = new Float32Array(had.kf.length + size);
      all.set(had.kf); all.set(kf, had.kf.length);
      Object.assign(had, l, { kf: all });
    }
    S.flights.push(...part.flights);
    for (const al of ["red", "blue"]) S.chute[al].set(part.chute[al], part.from);
    for (const k of COUNT_KEYS) S.count[k].set(part.count[k], part.from);
    for (let f = part.from; f < part.to; f++) S.count.total[f] = COUNT_KEYS.reduce((a, k) => a + S.count[k][f], 0);
    for (const s of SLOTS) {
      S.hop[s].set(part.hop[s], part.hopAt);
      D.tracks[s].head.set(part.head[s], part.headAt);
      if (part.first) { D.tracks[s].tur = part.first.tur[s]; D.tracks[s].hm = part.first.hm[s]; }
    }
    if (part.first) { S.contacts = part.first.contacts; S.hubFlash = part.first.hubFlash; }
    if (part.last) { S.stats = part.last.stats; S.mem = part.last.mem; }
    J.upTo = part.upTo;
  }
  return J;
}
