// 2026: keeps the simulated FUEL on the carpet where the wide camera saw FUEL.
//
// The camera marks balls five times a second, but not the same ball all the way: people and robots pass in front of it,
// so 504 balls come out as thousands of short sightings. Drawn as they are, they blink. Here every ball is one of the
// physics' own (physics.js: it rolls, is shoved by bumpers, bounces), and a sighting only says where one of them should
// be: each is given the nearest ball that has none, and that ball rolls there. A ball never jumps, and one in the open
// neither appears nor goes while anybody could see it do so, but for the few counted in stats (born, faded).
//
// Simulated: which ball it is and how it got there. Measured: where balls lie, wherever the camera sees the carpet.

const NEAR = 0.45;            // m: a ball this near a sighting is it, at once
const REACH = [1.3, 2.6, 5];  // m: and this near after WAIT[0], WAIT[1], WAIT[2] seconds without one
const WAIT = [0.35, 1.2, 2];
const LOST = 1.6;             // m: a ball this far from its sighting (a robot took it along) is not that one any more
const SHORT = 0.7;            // s: a sighting shorter than this is not worth a new ball
const BIRTH = 3.0;            // s without any ball in reach: one is put there
const STRAY = 1.5, FADE = 12;  // s an unseen ball may lie in the open before a robot nearby takes it in; before it goes
const GRAB = 1.6;             // m from a robot's middle for that
const AT_ROBOT = [0.85, 0.5]; // m, s: one that went out of sight right at a robot is in it sooner
const EASE = 0.22;            // share of the way to the wanted speed a ball gets in one frame
const TOP = 1.6;              // m/s: how fast a ball may roll by itself to where it was seen

export function createGuide(seen, floor, { fps, isOpen }) {
  const every = Math.max(1, Math.round(fps / 5)), stats = { sightings: seen.balls.length, matched: 0, born: 0, faded: 0, taken: 0 };
  const list = seen.balls.map((k, i) => ({ i, k, t0: k[0], t1: k[k.length - 3], at: 0, x: k[1], y: k[2], vx: 0, vy: 0, ball: null, since: k[0] }))
    .sort((a, b) => a.t0 - b.t0);
  let next = 0, live = [];
  const strays = new Map();                                        // ball -> the frame since when no sighting has it

  // where the sighting is at frame f, and how fast it goes
  const aim = (s, f) => {
    const k = s.k;
    while (s.at + 5 < k.length && k[s.at + 3] <= f) s.at += 3;
    const o = s.at;
    if (o + 5 < k.length && f > k[o]) {
      const d = k[o + 3] - k[o], u = (f - k[o]) / d;
      s.x = k[o + 1] + (k[o + 4] - k[o + 1]) * u; s.y = k[o + 2] + (k[o + 5] - k[o + 2]) * u;
      s.vx = ((k[o + 4] - k[o + 1]) / d) * fps; s.vy = ((k[o + 5] - k[o + 2]) / d) * fps;
    } else { s.x = k[o + 1]; s.y = k[o + 2]; s.vx = s.vy = 0; }
  };
  const gone = (b) => b.t1 !== Infinity;

  /** Before the physics step of frame f. robots: [{ k, x, y, h, room }] the robots seen now.
   *  Returns what the simulation has to do: { born: [[x, y]], fade: [ball], take: [[ball, robot k]] }. */
  function step(f, robots) {
    const out = { born: [], fade: [], take: [] };
    while (next < list.length && list[next].t0 <= f) { const s = list[next++]; if (s.t1 >= f) { s.since = f; live.push(s); } }
    if (live.some((s) => s.t1 < f)) live = live.filter((s) => { if (s.t1 >= f) return true; if (s.ball) s.ball.guided = null; return false; });
    for (const s of live) aim(s, f);
    if (f % every === 0) {
      for (const s of live) {
        const b = s.ball;
        if (b && (gone(b) || Math.hypot(b.x - s.x, b.y - s.y) > LOST)) { b.guided = null; s.ball = null; s.since = f; }
      }
      const pairs = [];
      for (const s of live) {
        if (s.ball) continue;
        const w = (f - s.since) / fps, r = w >= WAIT[2] ? REACH[2] : w >= WAIT[1] ? REACH[1] : w >= WAIT[0] ? REACH[0] : NEAR;
        for (const b of floor.near(s.x, s.y, r)) if (!b.guided && !gone(b)) { const d = Math.hypot(b.x - s.x, b.y - s.y); if (d < r) pairs.push([d, s, b]); }
      }
      pairs.sort((p, q) => p[0] - q[0] || p[1].i - q[1].i || p[2].id - q[2].id);
      for (const [, s, b] of pairs) if (!s.ball && !b.guided) { s.ball = b; b.guided = s; stats.matched++; }
      for (const s of live) if (!s.ball && (f - s.since) / fps >= BIRTH && (s.t1 - s.t0) / fps >= SHORT) { out.born.push([s.x, s.y]); s.since = f; stats.born++; }
      // balls that lie in the open where the camera sees none
      for (const b of floor.lives) {
        if (gone(b)) continue;
        if (b.guided || !isOpen(b.x, b.y) || !floor.grounded(b)) { strays.delete(b); continue; }
        if (!strays.has(b)) { strays.set(b, f); continue; }
        const w = (f - strays.get(b)) / fps;
        if (w < AT_ROBOT[1]) continue;
        let who = null, bd = w < STRAY ? AT_ROBOT[0] : GRAB;
        for (const r of robots) { const d = Math.hypot(b.x - r.x, b.y - r.y); if (r.room > 0 && d < bd) { bd = d; who = r; } }
        if (who) { who.room--; out.take.push([b, who.k]); stats.taken++; strays.delete(b); }
        else if (w >= FADE) { out.fade.push(b); stats.faded++; strays.delete(b); }
      }
    }
    // each ball leans toward its sighting; one that a bumper has just shoved goes where it was shoved
    for (const s of live) {
      const b = s.ball;
      if (!b || gone(b) || !floor.grounded(b) || f - floor.shovedAt(b) < 4) continue;
      const dx = s.x - b.x, dy = s.y - b.y, d = Math.hypot(dx, dy), still = s.vx === 0 && s.vy === 0;
      if (still && d < 0.04) continue;
      let wx = s.vx + 2.5 * dx, wy = s.vy + 2.5 * dy;
      const w = Math.hypot(wx, wy), top = Math.max(TOP, 1.3 * Math.hypot(s.vx, s.vy));
      if (w > top) { wx *= top / w; wy *= top / w; }
      const [vx, vy] = floor.velocity(b);
      floor.roll(b, vx + (wx - vx) * EASE, vy + (wy - vy) * EASE);
    }
    return out;
  }
  return { step, stats };
}
