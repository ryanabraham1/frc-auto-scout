// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// The drive teams behind the alliance walls and the human players at the outposts: simple low-detail people (scenery).
// Each is made of lofted tubes in a person's proportions (hips, waist, chest, sloping shoulders, bent arms and legs with
// hands and shoes, neck, head, hair or cap, safety glasses), dressed and posed a little differently from a fixed seed.
// Nobody in particular: no faces, names, numbers or logos. All of them are one still geometry with a colour per vertex.
import * as THREE from "./three.js";
import { rng } from "./look.js";

const lin = (h) => new THREE.Color(h).toArray();
const SHIRT = [0x474d5a, 0x7b8189, 0x4f6a59, 0x3d4c70, 0x7d6b54, 0x5a4f72, 0x3a5d6b, 0x4a4c53].map(lin);
const TROUSERS = [0x23252b, 0x2f3b52, 0x6b604d, 0x3b3d42, 0x46566e, 0x1d1e22].map(lin);
const SKIN = [0xe0b096, 0xcf9a78, 0xb07a57, 0x8a5a3c, 0x5d3b28, 0xd8a78a].map(lin);
const HAIR = [0x17120f, 0x2b1d14, 0x4a3220, 0x7d5c36, 0x6d6a66, 0x241a18].map(lin);
const SHOE = [0x1c1d20, 0x34363b, 0xb9b8b4].map(lin);
const GLASSES = lin(0x39424c), PAD = lin(0x1a1b1e);
const TEAM = { red: lin(0xa8323a), blue: lin(0x2f58ab) };

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const sub = (a, b) => add(a, b, -1);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// where the middle joint (elbow, knee) of a limb from S to T goes, bent toward pole; T is pulled in if out of reach
function bend(S, T, l1, l2, pole) {
  let d = sub(T, S);
  const len = Math.min(Math.hypot(...d), (l1 + l2) * 0.985), u = unit(d);
  T = add(S, u, len);
  const a = (l1 * l1 - l2 * l2 + len * len) / (2 * len), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  return [add(add(S, u, a), unit(add(pole, u, -dot(pole, u))), h), T];
}

class Body {
  constructor(put) { this.p = []; this.n = []; this.c = []; this.put = put; }       // put: own frame -> field frame
  v(q, n, c) { this.p.push(...this.put(q, 1)); this.n.push(...this.put(n, 0)); this.c.push(...c); }
  // a skin over rings { c centre, A, B its two half axes (vectors, A x B along the tube) }; cols: a colour for each span;
  // shape(i, angle): how far out ring i is there (1: on the ellipse)
  loft(rings, seg, cols, { shape = null, caps = true } = {}) {
    const N = rings.length, P = rings.map((r, i) => Array.from({ length: seg }, (_, j) => {
      const t = (2 * Math.PI * j) / seg, k = shape ? shape(i, t) : 1;
      return add(add(r.c, r.A, k * Math.cos(t)), r.B, k * Math.sin(t));
    }));
    const nrm = P.map((R, i) => R.map((_, j) => unit(cross(sub(R[(j + 1) % seg], R[(j + seg - 1) % seg]), sub(P[Math.min(N - 1, i + 1)][j], P[Math.max(0, i - 1)][j])))));
    for (let i = 0; i + 1 < N; i++) for (let j = 0; j < seg; j++) {
      const k = (j + 1) % seg, c = cols[Math.min(i, cols.length - 1)];
      for (const [a, b] of [[i, j], [i, k], [i + 1, k], [i, j], [i + 1, k], [i + 1, j]]) this.v(P[a][b], nrm[a][b], c);
    }
    if (caps) for (const e of [0, N - 1]) {
      const n = unit(cross(rings[e].A, rings[e].B)).map((v) => (e ? v : -v)), c = cols[Math.min(e ? N - 2 : 0, cols.length - 1)];
      for (let j = 1; j + 1 < seg; j++) for (const b of e ? [0, j, j + 1] : [0, j + 1, j]) this.v(P[e][b], n, c);
    }
  }
  // a limb through points with radii; ref: the way its first half axis leans
  tube(pts, radii, seg, cols, ref = [0, 1, 0], flat = 1) {
    this.loft(pts.map((c, i) => {
      const D = unit(sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)])), A = unit(add(ref, D, -dot(ref, D))), B = cross(D, A);
      return { c, A: A.map((v) => v * radii[i]), B: B.map((v) => v * radii[i] * flat) };
    }), seg, cols);
  }
}

// one person at (0, 0) facing +x, H tall. pose: "pad" (a gamepad in both hands), "sticks" (a hand on each of two
// controls on the shelf), "chute" (reaching for the chute in front); reach: how far ahead the shelf's edge or chute is
function figure(B, R, { H, girth, shirt, accent, pose, reach, fine }) {
  const s = fine ? [9, 6, 8] : [7, 5, 6], pick = (a) => a[Math.floor(R() * a.length)], w = H * girth, r = (a, b) => a + (b - a) * R();
  const skin = pick(SKIN), pants = pick(TROUSERS), hair = pick(HAIR), shoe = pick(SHOE), long = R() < 0.35;
  const side = R() < 0.5 ? -1 : 1, lean = pose === "pad" ? r(0.0, 0.07) : r(0.08, 0.17), sway = side * r(0.008, 0.022) * H, twist = r(-0.16, 0.16);
  const hipZ = 0.5 * H, spine = (z) => [lean * (z - hipZ) + 0.008 * H, sway * (1 - 0.8 * ((z - hipZ) / (0.35 * H))), z];
  const ring = (z, a, b, yaw = 0, dx = 0) => { const c = spine(z * H), C = Math.cos(yaw), S = Math.sin(yaw); return { c: [c[0] + dx * H, c[1], c[2]], A: [C * a * w, S * a * w, 0], B: [-S * b * w, C * b * w, 0] }; };
  // hips in trousers, then the shirt over them, up to the collar
  B.loft([ring(0.455, 0.052, 0.075), ring(0.49, 0.064, 0.093), ring(0.54, 0.063, 0.092)], s[0], [pants], { caps: false });
  B.loft([ring(0.478, 0.073, 0.102), ring(0.545, 0.072, 0.099), ring(0.615, 0.066, 0.086, twist * 0.3), ring(0.70, 0.074, 0.098, twist * 0.7), ring(0.765, 0.072, 0.106, twist), ring(0.812, 0.054, 0.09, twist), ring(0.838, 0.043, 0.053, twist), ring(0.85, 0.036, 0.038, twist)],
    s[0], [shirt, shirt, shirt, shirt, shirt, shirt, accent]);
  // legs: the weight on one, the other a step out with its knee eased
  for (const q of [-1, 1]) {
    const free = q !== side, hip = add(spine(0.49 * H), [0, q * 0.047 * w, 0]);
    const foot = [free ? r(-0.05, 0.1) : r(-0.02, 0.02), q * (0.055 * w + r(0.01, 0.05)) + sway * 0.6, 0.05 * H];
    const [knee, ankle] = bend(hip, foot, 0.232 * H, 0.222 * H, [1, q * 0.15, 0]), mid = (a, b, k) => add(a, sub(b, a), k);
    B.tube([hip, mid(hip, knee, 0.5), knee, mid(knee, ankle, 0.4), add(ankle, [0, 0, -0.012 * H])], [0.053 * w, 0.046 * w, 0.034 * w, 0.033 * w, 0.027 * w], s[1], [pants]);
    const a = q * r(0.1, 0.35), d = [Math.cos(a), Math.sin(a), 0], l = [-Math.sin(a), Math.cos(a), 0], f = (k, z, hw, hh) => ({ c: [ankle[0] + d[0] * k * H, ankle[1] + d[1] * k * H, z * H], A: l.map((v) => v * hw * H), B: [0, 0, hh * H] });
    B.loft([f(-0.035, 0.022, 0.018, 0.021), f(0.01, 0.026, 0.024, 0.026), f(0.07, 0.016, 0.027, 0.016), f(0.108, 0.011, 0.016, 0.01)], s[1], [shoe]);
  }
  // arms: sleeve, bare or covered forearm, hand; the hands go to what they hold
  const C = Math.cos(twist), S = Math.sin(twist), top = 0.94 + r(0.09, 0.16), hold = pose === "pad" ? [Math.min(reach, 0.2 * H), r(-0.03, 0.03), Math.max(top, (0.61 + r(0, 0.07)) * H)] : null;
  for (const q of [-1, 1]) {
    const sh = add(spine(0.792 * H), [-S * q * 0.103 * w, C * q * 0.103 * w, 0]);
    const to = hold ? add(hold, [-0.02, q * 0.068, 0]) : pose === "sticks" ? [reach + r(0.0, 0.05), q * r(0.12, 0.2), 1.0 + r(0, 0.03)] : [reach + r(-0.02, 0.04), q * r(0.1, 0.24), q === side ? 1.2 : 1.1];
    const [el, wr] = bend(sh, to, 0.168 * H, 0.148 * H, [-0.55, q * r(0.45, 0.9), -0.7]), mid = (a, b, k) => add(a, sub(b, a), k), fore = unit(sub(wr, el));
    B.tube([add(sh, [0, -q * 0.012 * w, 0.012 * H]), mid(sh, el, 0.28), mid(sh, el, 0.62), mid(sh, el, 0.68), el, mid(el, wr, 0.35), wr], [0.024 * w, 0.034 * w, 0.031 * w, long ? 0.028 * w : 0.024 * w, long ? 0.026 * w : 0.023 * w, long ? 0.024 * w : 0.022 * w, long ? 0.02 * w : 0.0145 * w], s[1],
      long ? [shirt] : [shirt, shirt, accent, skin], [0, 0, 1]);
    const tip = unit([fore[0], fore[1] - q * 0.45, fore[2] * 0.5]);
    B.tube([add(wr, fore, -0.006), add(wr, tip, 0.045), add(wr, tip, 0.09)], [0.015 * H, 0.025 * H, 0.012 * H], s[1], [skin], [0, 1, 0.3], 0.55);
    if (pose === "sticks") B.tube([[to[0] + 0.05, to[1] - q * 0.03, 0.936], [to[0] + 0.05, to[1] - q * 0.03, 0.985]], [0.055, 0.045], 4, [PAD], [1, 1, 0]);
  }
  if (hold) B.tube([add(hold, [0.045, -0.085, 0]), add(hold, [0.055, -0.04, 0.006]), add(hold, [0.055, 0.04, 0.006]), add(hold, [0.045, 0.085, 0])], [0.03, 0.038, 0.038, 0.03], 5, [PAD], [1, 0, 0], 0.5);
  // neck and head, turned to where they look
  const nk = spine(0.84 * H), yaw = r(-0.45, 0.45), nod = r(-0.02, 0.16), hc = add(nk, [0.022 * H, 0, 0.079 * H]);
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cn = Math.cos(nod), sn = Math.sin(nod);
  const turn = (v) => { const x = cn * v[0] + sn * v[2], z = -sn * v[0] + cn * v[2]; return [cy * x - sy * v[1], sy * x + cy * v[1], z]; };
  const hr = (x, z, a, b) => ({ c: add(hc, turn([x * H, 0, z * H])), A: turn([a * H, 0, 0]), B: turn([0, b * H, 0]) });
  B.tube([add(nk, [-0.004 * H, 0, -0.01 * H]), add(hc, turn([-0.012 * H, 0, -0.035 * H]))], [0.036 * H, 0.034 * H], s[1], [skin]);
  const skull = [[0.016, -0.066, 0.02, 0.018], [0.01, -0.05, 0.043, 0.032], [0.003, -0.018, 0.055, 0.042], [0, 0.02, 0.058, 0.045], [-0.003, 0.05, 0.047, 0.037], [-0.005, 0.067, 0.02, 0.017]];
  B.loft(skull.map((k) => hr(...k)), s[2], [skin]);
  const cap = R() < 0.3, bob = !cap && R() < 0.4, big = cap ? 1.07 : 1.1;
  // hair: a shell over the skull, inside it where the face is; or a cap with its brim
  const low = bob ? -0.075 : -0.022, shell = [[-0.006, low, bob ? 0.05 : 0.05, bob ? 0.044 : 0.04], [-0.002, 0.004, 0.059, 0.046], [-0.001, 0.028, 0.06, 0.047], [-0.004, 0.056, 0.047, 0.038], [-0.006, 0.072, 0.02, 0.017]];
  const face = (i, t) => (i < 2 && Math.cos(t) > (i ? 0.45 : 0.1) ? (i ? 0.9 : 0.6) : big);
  if (!cap || R() < 0.7) B.loft((cap ? shell.slice(0, 3) : shell).map((k) => hr(...k)), s[2], [hair], { shape: face });
  if (cap) {
    const c = R() < 0.6 ? accent : shirt;
    B.loft([hr(0, 0.024, 0.064, 0.05), hr(-0.002, 0.05, 0.058, 0.046), hr(-0.005, 0.074, 0.026, 0.022)], s[2], [c]);
    B.loft([hr(0.055, 0.021, 0.05, 0.04), hr(0.055, 0.026, 0.05, 0.04)], s[2], [c]);
  } else if (!bob && R() < 0.35) B.tube([0.03, 0.0, -0.05, -0.085].map((z, i) => add(hc, turn([(-0.062 - 0.014 * Math.min(i, 1)) * H, 0, z * H]))), [0.012 * H, 0.02 * H, 0.017 * H, 0.006 * H], s[1], [hair]);
  // safety glasses: a dark band round the front of the head
  const g = [-1.15, -0.45, 0.45, 1.15].map((t) => [-0.0, 0.021].map((z) => add(hc, turn([(0.002 + 0.0625 * Math.cos(t)) * H, 0.0495 * Math.sin(t) * H, z * H - 0.004 * H]))));
  for (let i = 0; i < 3; i++) { const n = turn(unit([Math.cos((i - 1) * 0.8), Math.sin((i - 1) * 0.8), 0])); for (const q of [g[i][0], g[i + 1][0], g[i + 1][1], g[i][0], g[i + 1][1], g[i][1]]) B.v(q, n, GLASSES); }
}

// places: [{ x, y, yaw (field frame, metres), alliance, team (0..7: who wears the same shirt), pose, reach }]
export function peopleGeometry(places, fine = true) {
  const parts = { p: [], n: [], c: [] };
  places.forEach((q, i) => {
    const R = rng(610 + 97 * i), c = Math.cos(q.yaw), s = Math.sin(q.yaw);
    const B = new Body((v, w) => [c * v[0] - s * v[1] + w * q.x, s * v[0] + c * v[1] + w * q.y, v[2]]);
    figure(B, R, { H: 1.56 + 0.3 * R(), girth: 0.9 + 0.28 * R() * R() + 0.06 * R(), shirt: SHIRT[q.team % SHIRT.length], accent: TEAM[q.alliance], pose: q.pose, reach: q.reach, fine });
    for (const k of ["p", "n", "c"]) for (const v of B[k]) parts[k].push(v);
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(parts.p, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(parts.n, 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(parts.c, 3));
  return g;
}
