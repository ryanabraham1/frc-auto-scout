// From an autoscout result to a replay, in two steps. No DOM and no three.js here: the page, the simulation's worker
// and the tests all use it.
//
//   toReplay(match)   the `match` of an export envelope (autoscout/integration.py export_result, what the scouting app
//                     stores) -> the Replay JSON, documented in docs/REPLAY_FORMAT.md: small, and all the viewer reads
//   toMatch(replay)   the Replay JSON -> what the engine (sim.js, replay.js) works on: positions and score per video
//                     frame at FPS frames a second, frame 0 being PRE_S before AUTO starts
//
// Honest by construction: a robot's position is "seen" (a camera saw it), "estimated" (one of paths.py's links
// between two sightings) or not known at all, and the three never mix. Nothing is filled in here.
export const FPS = 30, PRE_S = 2, POST_S = 4;
export const SLOTS = ["R1", "R2", "R3", "B1", "B2", "B3"];
const LEVELS = ["L4", "L3", "L2", "L1"];
const SURE = 0.8;                                  // identity confidence below which a name is shown as probable

const num = (v) => (Number.isFinite(+v) && v !== null && v !== "" ? +v : null);
const r2 = (v) => Math.round(v * 100) / 100;

function endgameOf(t) {
  const v = String(t.endgame || t.endgame_tower || "").toLowerCase();
  return v.includes("deep") ? "Deep cage" : v.includes("shallow") ? "Shallow cage" : v.includes("park") ? "Parked"
    : /level\s?([123])/.test(v) ? `Climbed L${/level\s?([123])/.exec(v)[1]}` : null;
}
// the robot card's match totals: [[label, value], ...]
function numbersOf(t, game) {
  const out = [], put = (k, v) => { if (v !== null && v !== undefined && v !== "") out.push([k, v]); };
  if (game === 2025) {
    const by = LEVELS.map((l) => [l, num(t[`coral_${l}`]) || 0]).filter(([, n]) => n);
    put("Coral", by.length ? by.map(([l, n]) => `${n}×${l}`).join(" ") : "0");
    if (num(t.auto_coral)) put("Auto coral", num(t.auto_coral));
    put("Algae", `${num(t.algae_net) || 0} net, ${num(t.algae_processor) || 0} proc.`);
  } else {
    if (num(t.fuel_scored) !== null) put("Fuel scored", `${Math.round(t.fuel_scored)} (${Math.round(t.fuel_scored_auto || 0)} auto)`);
    if (num(t.fuel_fed) !== null) put("Fuel fed", Math.round(t.fuel_fed));
  }
  put("Endgame", endgameOf(t));
  return out;
}

// Nearly every robot of 2026 fits under the TRENCH arms (22.25 in), so one is drawn low unless the video measured it
// clearly higher (robot_heights in autoscout/replay.py: about 5 cm too high, and good to about 5 cm) and it was not seen driving under one.
const TALL_M = 0.72;
function drivesUnderTrench(runs, [, W]) {
  let passes = 0;
  for (const [, xy] of runs) for (let i = 2, inside = false; i < xy.length; i += 2) {
    const x = Math.min(xy[i], 1654.1 - xy[i]), y = Math.min(xy[i + 1], W * 100 - xy[i + 1]);
    const now = x > 440 && x < 485 && y < 95;
    if (now && !inside) passes++;
    inside = now;
  }
  return passes > 0;
}

/** The Replay JSON of one exported match, or null when it has no paths or no clock (nothing to replay). */
export function toReplay(match) {
  const paths = match && match.paths, ck = (match && match.clock) || {}, year = +(match && match.year);
  if (!paths || !paths.robots || !(year === 2025 || year === 2026) || num(ck.auto_end_vt) === null) return null;
  const start = ck.auto_end_vt - ck.auto_len, at = (vt) => r2(vt - start), end = paths.end_s;
  const inside = (t) => t > -PRE_S && t < end + POST_S;
  const slotOf = {}, robots = [], P = {}, teams = match.teams || {}, extra = match.replay || {};
  const conf = {};
  for (const [k, team] of Object.entries(match.identity || {})) conf[String(team)] = (match.identity_conf || {})[k];
  for (const al of ["red", "blue"]) (match[al] || []).slice(0, 3).forEach((team, i) => {
    const slot = (al === "red" ? "R" : "B") + (i + 1), key = String(team).replace(/^frc/, ""), t = teams[key] || {}, p = paths.robots[`frc${key}`];
    slotOf[key] = slot;
    const c = num(conf[key]);
    const robot = { slot, team: key, alliance: al, sure: c === null || c >= SURE, numbers: numbersOf(t, year) };
    if (endgameOf(t)) robot.endgame = endgameOf(t);
    if (p) {
      P[slot] = { seen: p.runs || [], est: p.links || [] };
      robot.seen = p.seen;
      if (year === 2026 && num((extra.heights || {})[`frc${key}`]) > TALL_M && !drivesUnderTrench(p.runs || [], paths.field)) robot.tall = true;
    }
    robots.push(robot);
  });
  // measured headings (degrees, 0 along +x, 90 along +y): entry i is sample k0 + i, `hz` a second from AUTO's start
  const H = extra.headings, headings = { hz: (H && num(H.hz)) || 5, robots: {} };
  for (const [key, h] of Object.entries((H && H.robots) || {})) {
    const slot = slotOf[key.replace(/^frc/, "")];
    if (slot && h && Array.isArray(h.deg) && typeof h.sure === "string") headings.robots[slot] = { k0: h.k0 || 0, deg: h.deg, sure: h.sure };
  }
  const who = (e) => (e.team === null || e.team === undefined ? null : slotOf[String(e.team).replace(/^frc/, "")] || null);
  const events = (match.events || []).filter((e) => e && num(e.t) !== null);
  const out = {
    v: 1, game: year, match_key: match.match_key, event_key: match.event_key, label: match.label || match.match_key,
    clock: { auto_s: paths.auto_s, teleop_s: paths.teleop_s, end_s: end },
    video: { id: (!extra.own_clip && match.video) || null, start_s: r2(start) },
    red_on_right: typeof extra.red_on_right === "boolean" ? extra.red_on_right : guessSide(events),
    final: { red: num(match.red_score), blue: num(match.blue_score) }, score: extra.score || [],
    ticks: extra.clock || [], camera: extra.camera || null,
    field: paths.field, robots, paths: { hz: paths.hz, robots: P },
  };
  if (Object.keys(headings.robots).length) out.headings = headings;
  if (year === 2026) {
    const KIND = { shot: "h", shot_inactive: "h", feed_flight: "p", human_player: "h" };
    out.auto_winner = match.auto_winner || null;
    // the balls on the carpet as the wide camera saw them, and which part of the carpet it sees (vision/floor_fuel.py)
    const seen = extra.fuel;
    if (seen && num(seen.hz) && Array.isArray(seen.balls) && seen.balls.length && seen.open) out.fuel = { hz: seen.hz, balls: seen.balls, open: seen.open };
    // launches seen on the video: [t, who, "h" hub | "p" pass, how many, x cm, y cm], and where its flight was measured
    // (vision/fuel_flights.py) also [seconds, x0, y0, z0, x1, y1, z1 in cm, 1 went in | 0 missed | null no shot at a HUB]
    out.launches = [];
    for (const e of events) {
      const arc = Array.isArray(e.arc) && e.arc.length === 8 ? e.arc : null;
      const kind = KIND[e.kind] ? (arc && arc[7] === null ? "p" : KIND[e.kind]) : arc && (e.kind === "feed" || e.kind === "knocked") ? "p" : null;
      const src = e.kind === "human_player" ? (e.alliance ? `HP_${e.alliance}` : null) : kind ? who(e) : null;
      if (!src || !inside(at(e.t))) continue;
      const xy = e.robot_xy || [];
      out.launches.push([at(e.t), src, kind, Math.max(1, Math.round(e.n || 1)), num(xy[0]) === null ? null : Math.round(xy[0] * 100), num(xy[1]) === null ? null : Math.round(xy[1] * 100), ...(arc ? [arc] : [])]);
    }
    // fuel the official count credits: [t, alliance, who or null, how many (a share can be a fraction)]
    out.counted = events.filter((e) => e.kind === "scored" && e.alliance && inside(at(e.t))).map((e) => [at(e.t), e.alliance, who(e), e.n || 0]);
  } else {
    // [t, kind, alliance, who or null, branch or null, 1 when a camera saw it land there]
    out.pieces = [];
    for (const e of events) {
      const coral = LEVELS.includes(e.kind), n = coral ? e.node : null;
      if (!coral && e.kind !== "net" && e.kind !== "processor") continue;
      const seen = !!(n && n.timed === "coral"), t = at(n && num(n.t) !== null ? n.t : e.t);
      if (!inside(t)) continue;
      const hp = e.human_player === true || e.by === "human_player";
      out.pieces.push([t, e.kind, e.alliance, hp ? null : who(e), (n && n.branch) || null, seen ? 1 : 0]);
    }
    out.pieces.sort((a, b) => a[0] - b[0]);
  }
  return out;
}

// Results exported before the camera's side was: worked out from launches, whose robot is known on the field (m) and
// in the picture (px). null when there are too few to tell
function guessSide(events) {
  let n = 0, sx = 0, sp = 0, sxp = 0;
  for (const e of events) if (Array.isArray(e.robot_xy) && Array.isArray(e.start) && num(e.robot_xy[0]) !== null) {
    n++; sx += e.robot_xy[0]; sp += e.start[0]; sxp += e.robot_xy[0] * e.start[0];
  }
  return n < 20 ? null : sxp / n - (sx / n) * (sp / n) > 0;
}

// ------------------------------------------------------------------------------------------- for the engine
// One robot, per frame: x, y (m); est 1 where the position is an estimate; ns 1 where it is not known (x, y then stay
// where it was last seen); from: the first frame it was seen at. The 5 a second samples are joined by a smooth curve
// through them (Catmull-Rom), never across a gap
function track({ seen, est: links }, hz, N) {
  const step = FPS / hz, at = new Map(), F = (k) => Math.round(k * step + PRE_S * FPS);
  for (const [list, e] of [[links, 1], [seen, 0]]) for (const [k0, xy] of list || []) for (let i = 0; i + 1 < xy.length; i += 2) at.set(k0 + i / 2, [xy[i] / 100, xy[i + 1] / 100, e]);
  const x = new Float32Array(N), y = new Float32Array(N), est = new Uint8Array(N).fill(1), ns = new Uint8Array(N).fill(1);
  for (const [k, p] of at) {
    const q = at.get(k + 1), a = F(k);
    if (a >= 0 && a < N) { x[a] = p[0]; y[a] = p[1]; est[a] = p[2]; ns[a] = 0; }
    if (!q) continue;
    const o = at.get(k - 1) || p, r = at.get(k + 2) || q, b = F(k + 1);
    for (let f = Math.max(0, a + 1); f < b && f < N; f++) {
      const u = (f - a) / (b - a), u2 = u * u, u3 = u2 * u;
      const c = (i) => 0.5 * (2 * p[i] + (q[i] - o[i]) * u + (2 * o[i] - 5 * p[i] + 4 * q[i] - r[i]) * u2 + (3 * p[i] - o[i] - 3 * q[i] + r[i]) * u3);
      x[f] = c(0); y[f] = c(1); est[f] = p[2] || q[2]; ns[f] = 0;
    }
  }
  const from = ns.indexOf(0);
  if (from < 0) return null;
  for (let f = 0; f < N; f++) if (ns[f]) { const h = f < from ? from : f - 1; x[f] = x[h]; y[f] = y[h]; }
  const sp = new Float32Array(Math.ceil(N / 3)), w = Math.round(FPS / 5);
  for (let i = 0; i < sp.length; i++) {
    let a = 3 * i, b = a;
    if (ns[a]) continue;
    while (a > 0 && 3 * i - a < w && !ns[a - 1]) a--;
    while (b < N - 1 && b - 3 * i < w && !ns[b + 1]) b++;
    sp[i] = b > a ? (Math.hypot(x[b] - x[a], y[b] - y[a]) * FPS) / (b - a) : 0;
  }
  return { n: N, x, y, est, ns, sp, from };
}

// The board's clock: { ticks: [[t, seconds shown], ...], auto, autoOver, teleop, over: when each period starts on it }. It
// counts up to the full second (1 is its last second), and puts TELEOP's time up as soon as AUTO is over. Without the
// ticks read from the video they are worked out from the match clock, which is off by up to a second or so
function boardClock(read, auto_s, teleop_s, end_s, tele) {
  const ticks = (read || []).filter(([t]) => t > -PRE_S && t < end_s + POST_S);
  if (ticks.length < 0.8 * (auto_s + tele)) {
    const down = (from, n) => Array.from({ length: n }, (_, s) => [from + s, n - s - 1]);
    return { ticks: [...down(0, auto_s), [auto_s, tele], ...down(end_s - tele, tele)], auto: 0, autoOver: auto_s, teleop: teleop_s, over: end_s };
  }
  const up = ticks.findIndex(([, v]) => v > auto_s), auto = ticks.slice(0, up), rest = ticks.slice(up), when = (v, list) => (list.find((q) => q[1] === v) || [])[0];
  // a period starts one second before its first tick
  return { ticks, auto: auto[0][0] - 1, autoOver: when(0, auto) ?? rest[0][0], teleop: (when(tele - 1, rest) ?? teleop_s + 1) - 1, over: when(0, rest) ?? end_s };
}

// Headings as sim.js reads them: one row for all robots, entry i at frame f0 + i * step
function headingsOf({ hz, robots }) {
  const step = FPS / hz, k0 = Math.min(...Object.values(robots).map((h) => h.k0)), out = { f0: PRE_S * FPS + k0 * step, step, robots: {} };
  for (const [s, h] of Object.entries(robots)) {
    const pad = h.k0 - k0;
    out.robots[s] = { deg: [...Array(pad).fill(null), ...h.deg], sure: "-".repeat(pad) + h.sure };
  }
  return out;
}

/**
 * The broadcast's wide camera as a view for the orbit camera (controls.js), for a box `asp` times as wide as it is
 * high: { target, radius, az, pol, roll, fov, shift }. Same place, same line of sight, and all of the wide shot in
 * the box. Its lens is not centred on the picture, so the picture is `shift` (parts of the box's width and height, down
 * and right) off the line of sight. free: the part of the box's height left between the bars, lift: how far up (parts
 * of the height) the middle of that part is.
 */
export function broadcastView(cam, asp, field = [16.54, 8.07], { free = 1, lift = 0 } = {}) {
  const [x, y, z] = cam.at, f = cam.forward, [l, t, r, b] = cam.tan;
  // it turns round the point on its line of sight that is nearest the middle of the field, or where that meets the floor
  const near = (field[0] / 2 - x) * f[0] + (field[1] / 2 - y) * f[1] - z * f[2], floor = f[2] < -0.02 ? -z / f[2] : Infinity;
  const radius = Math.min(40, Math.max(3, Math.min(near, floor)));
  const n = Math.hypot(f[0], f[1]), r0 = [f[1] / n, -f[0] / n, 0], u0 = [r0[1] * f[2], -r0[0] * f[2], r0[0] * f[1] - r0[1] * f[0]];
  const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const tv = Math.max((b - t) / 2 / free, (r - l) / 2 / asp);        // half the box's height, as a tangent
  return { target: [x + f[0] * radius, y + f[1] * radius, z + f[2] * radius], radius, az: Math.atan2(-f[1], -f[0]), pol: Math.acos(-f[2]),
    roll: Math.atan2(dot(cam.right, u0), dot(cam.right, r0)), fov: (2 * Math.atan(tv) * 180) / Math.PI,
    shift: [(l + r) / 2 / (2 * tv * asp), (t + b) / 2 / (2 * tv) + lift] };
}

// The 2026 shifts by seconds left in TELEOP [manual 6.4]: [until, number]; 1 transition, 2-5 the shifts, 6 end game
const SHIFTS = [[130, 1], [105, 2], [80, 3], [55, 4], [30, 5], [0, 6]];

/** The engine's match object. The same Replay JSON always gives the same one. */
export function toMatch(R) {
  const { auto_s, teleop_s, end_s } = R.clock, N = Math.round((PRE_S + end_s + POST_S) * FPS) + 1;
  const F = (t) => Math.max(0, Math.min(N - 1, Math.round((t + PRE_S) * FPS)));
  const m = { v: 1, id: R.match_key, game: R.game, event: R.event_key, label: R.label, fps: FPS, frames: N, f0: 0,
    events: { match_start: F(0), match_end: F(end_s) }, red_right: R.red_on_right === true, robots: {}, tracks: {}, shooting: {}, fuel: {},
    official: { red: { score: R.final.red }, blue: { score: R.final.blue } }, sideKnown: typeof R.red_on_right === "boolean" };
  for (const r of R.robots) {
    m.robots[r.slot] = { team: r.team, alliance: r.alliance, type: r.tall ? "tall" : "low", numbers: r.numbers || [], endgame: r.endgame || null };
    const t = R.paths.robots[r.slot] && track(R.paths.robots[r.slot], R.paths.hz, N);
    if (t) m.tracks[r.slot] = { ...t, ids: r.sure === false ? [["P", N]] : null };
  }
  if (R.headings) m.headings = headingsOf(R.headings);
  if (R.camera) m.camera = R.camera;
  // the clock as the broadcast's board showed it, tick by tick. Its clock runs a little uneven against the video, so the
  // period and the shift come from the seconds it shows, as they do on the board
  const tele = Math.round(end_s - teleop_s), B = boardClock(R.ticks, auto_s, teleop_s, end_s, tele);
  const ov = m.overlay = { phase: [[0, "pre"], [F(B.auto), "auto"], [F(B.autoOver), "transition"], [F(B.teleop), "teleop"], [F(B.over), "post"]], timer_s: [[0, auto_s]] };
  for (const [t, v] of B.ticks) ov.timer_s.push([F(t), v]);
  ov.red_score = [[0, 0]]; ov.blue_score = [[0, 0]];
  for (const [t, r, b] of R.score) { ov.red_score.push([F(t), r]); ov.blue_score.push([F(t), b]); }
  if (!R.score.length) ov.red_score = ov.blue_score = [[0, null]];
  if (R.game !== 2026) { m.pieces = (R.pieces || []).map(([t, kind, al, slot, branch, seen]) => ({ f: F(t), kind, al, slot, branch, seen: !!seen })); return m; }

  const first = R.auto_winner, other = first === "red" ? "blue" : "red";      // whose HUB rests in shifts 1 and 3, 2 and 4
  ov.shift_num = []; ov.shift_timer_s = []; ov.red_arrow = [[0, 1]]; ov.blue_arrow = [[0, 1]];
  for (const [t, left] of [[B.teleop, tele], ...B.ticks.filter(([t]) => t > B.teleop)]) {
    const [until, n] = SHIFTS.find(([u]) => left > u) || SHIFTS[5], f = F(t), off = !first || n === 1 || n === 6 ? null : n % 2 ? other : first;
    ov.shift_num.push([f, n]); ov.shift_timer_s.push([f, left - until]);
    for (const al of ["red", "blue"]) ov[`${al}_arrow`].push([f, off === al ? 0 : 1]);
  }
  // launches; several at once leave a few frames apart. A burst: launches of one robot under a second apart
  const rows = [], by = {};
  // (balls that were seen to fly side by side do so)
  const beside = (arc, k) => {
    if (!k) return arc;
    const dx = arc[4] - arc[1], dy = arc[5] - arc[2], l = Math.hypot(dx, dy) || 1, o = 16 * (k % 2 ? 1 : -1) * Math.ceil(k / 2);
    return [arc[0], arc[1] - dy / l * o, arc[2] + dx / l * o, arc[3], arc[4] - dy / l * o, arc[5] + dx / l * o, arc[6], arc[7]];
  };
  for (const [t, src, kind, n, x, y, arc] of R.launches || []) for (let k = 0; k < Math.min(n, 6); k++) rows.push(arc
    ? [F(t), F(t) + Math.max(1, Math.round(arc[0] * FPS)), src, 1, kind, x, y, arc[4], arc[5], 1, beside(arc, k)]
    : [F(t) + 2 * k, null, src, 1, kind, x, y, null, null, 1, null]);
  rows.sort((a, b) => a[0] - b[0]);
  for (const r of rows) (by[r[2]] || (by[r[2]] = [])).push(r[0]);
  for (const s of SLOTS) {
    const runs = [];
    for (const f of by[s] || []) { const l = runs[runs.length - 1]; if (l && f - l[1] < FPS) l[1] = f + 10; else runs.push([Math.max(0, f - 5), f + 10]); }
    m.shooting[s] = runs;
  }
  if (R.fuel) {
    // each ball as keyframes [frame, x m, y m, ...], within the replay's time
    const { cell, nx, rows } = R.fuel.open, step = FPS / R.fuel.hz, balls = [];
    for (const b of R.fuel.balls) {
      const k = [];
      for (let i = 0; i + 2 < b.length; i += 3) {
        const f = PRE_S * FPS + b[i] * step, x = b[i + 1] / 100, y = b[i + 2] / 100;
        if (f < 0) k.splice(0, 3, 0, x, y);                    // it lay there before the replay starts
        else if (f < N) { if (f === 0) k.length = 0; k.push(f, x, y); }
      }
      if (PRE_S * FPS + b[b.length - 3] * step < 0) continue;  // and was gone by then
      if (k.length) balls.push(k);
    }
    m.seenFuel = { balls, cell, nx, ny: rows.length, open: rows.join(""), block: !!R.fuel.block };
  }
  m.launches = { fields: ["launch_frame", "end_frame", "src", "attributed", "target", "launch_x_cm", "launch_y_cm", "land_x_cm", "land_y_cm", "conf", "arc"], rows };
  // counted fuel, ball by ball, from the running shares: [frame, slot or null]
  m.counts = { red: [], blue: [] };
  const sum = {}, total = { red: 0, blue: 0 };
  ov.red_fuel = [[0, 0]]; ov.blue_fuel = [[0, 0]];
  for (const s of SLOTS) m.fuel[s] = [[0, 0, 0, 0]];
  for (const [t, al, slot, n] of [...(R.counted || [])].sort((a, b) => a[0] - b[0])) {
    const key = slot || al, was = Math.round(sum[key] || 0), f = F(t);
    sum[key] = (sum[key] || 0) + n;
    const now = Math.round(sum[key]);
    if (now === was) continue;
    for (let k = was; k < now; k++) m.counts[al].push([f, slot]);
    total[al] += now - was;
    ov[`${al}_fuel`].push([f, total[al]]);
    if (slot) m.fuel[slot].push([f, now, now, now]);
  }
  return m;
}
