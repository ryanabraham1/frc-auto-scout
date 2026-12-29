// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt). Changes marked "autoscout:".
//
// The robots: a 27 x 27 in frame inside 3.5 in alliance bumpers (2.0-7.0 in above the floor: covers the 2.5-5.75 in
// BUMPER ZONE, R405) with white team numbers on all four sides, and on it a machine put together from one kit of parts:
// swerve modules, a dark mechanism tower with rollers, belts, motors and wires at the back, a shooter on top of it (one
// or two turrets that turn, a wide roller or a single hood, over the front or the back: sim.js shooterOf), a hopper of clear sheet, net or black sheet over the front half showing the carried fuel, and an intake
// over the front bumper. Which parts, and their colours, come from the project's own short description of each team's
// robot (teamlooks.js, 67 teams; autoscout: ourlooks.js for the teams we met, and robots2025.js for 2025): a resemblance to the team's kind of robot, not an exact model. Any other team gets one
// of six generic grey robots from the same parts (sim.js GENERIC). The model is the scheduled team's for the whole
// match; how sure the software is of the name at a moment shows on the label and the bumper (setName).
// Two types (see sim.js ROBOT_TYPES): "tall", 29.5 in (under the 30 in limit, R107), and "low", 21.5 in, which fits
// under the 22.25 in TRENCH arm [manual 5.6; FE-2026 sheet 4]; the type wins over the description's own height.
// Cheap to draw: everything solid on a robot is one mesh with its colours (and how metallic each part is) per vertex, the
// turning parts too: the shader turns the intake roller, the launch wheels and the turrets (solidMaterial).
import * as THREE from "./three.js";
import { IN, ROBOT_FRAME, BUMPER_T, ROBOT_HALF, BALL_R, ROBOT_TYPES, TURRET_X, SHOOTER_X, SHOOTER_OUT, lookRow, lookExtra, modelOf, shooterOf } from "./sim.js";
import { rng, netTexture, clearMaterial, NET_CELL } from "./look.js";
import { machine2025, look2025 } from "./robots2025.js";
import { modelGeometry, castCheaply, sheetMaterial, movesAt } from "./models.js";

const BUMP_Z0 = 2.0 * IN, BUMP_Z1 = 7.0 * IN;
// a ghost (a robot not seen, see sim.js markShown): the share of their own opacity its hopper walls and its label keep
const GHOST_WALLS = 0.29, GHOST_LABEL = 0.62;
export const HOPPERS = {
  tall: { x0: -0.12, x1: 0.40, y0: -0.32, y1: 0.32, z0: 7.5 * IN, z1: 0.66 },
  low: { x0: -0.12, x1: 0.40, y0: -0.32, y1: 0.32, z0: 7.5 * IN, z1: 0.47 },
};

// the bumper's number: heavy white numerals on nothing, laid over the bumper's flat side
function numberTexture(text, w = 512, h = 84) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.clearRect(0, 0, w, h);
  g.fillStyle = g.strokeStyle = "#ffffff"; g.lineWidth = 5; g.lineJoin = "round";
  g.textAlign = "center"; g.textBaseline = "middle";
  g.font = `900 ${Math.round(h * 0.94)}px "Arial Black", "Helvetica Neue", Arial, sans-serif`;
  g.fillText(text, w / 2, h * 0.55, w * 0.9); g.strokeText(text, w / 2, h * 0.55, w * 0.9);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

// "#rrggbb" moved toward white by k (0..1), as the site's draw.js lighten
function lighten(hex, k) {
  const n = parseInt(hex.slice(1), 16);
  const f = (v) => Math.round(v + k * (255 - v));
  return `rgb(${f((n >> 16) & 255)},${f((n >> 8) & 255)},${f(n & 255)})`;
}
// The floating label above a robot. style (how sure the name is, see sim.js nameAt; the site's 2D map, draw.js
// drawLabel, draws the same three):
//   undefined | null | "C"  the label as always: filled in the alliance colour, white border (bg: that colour)
//   "P"  probable: dark fill, a thick border in the alliance colour (slightly lightened), the number in a lighter shade
//   "U"  unknown: dark fill, grey border, grey text (the caller passes the slot label, never the team number)
// Same canvas and outer size for all three, so the sprite does not change size. The P / U borders are thick enough to
// stay visible when the label is about 40 px wide on screen (1 px there is about 6.4 px of this canvas).
export function labelTexture(text, bg, style = null) {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 96;
  const g = c.getContext("2d");
  g.fillStyle = "rgba(0,0,0,0)"; g.clearRect(0, 0, 256, 96);
  if (style === "P" || style === "U") {
    // the outer edge where today's label's border ends (8 - 5 / 2 = 5.5 from the canvas edge); the stroke inside it
    const lw = style === "P" ? 16 : 11, o = 5.5 + lw / 2;
    g.fillStyle = style === "P" ? "rgba(28,29,32,0.9)" : "rgba(28,29,32,0.82)";
    g.beginPath(); g.roundRect(o, o, 256 - 2 * o, 96 - 2 * o, 24.5 - lw / 2); g.fill();
    // P border: the alliance colour a quarter of the way to white, so the dark bumper blue still stands out from the
    // dark fill and the carpet (the 2D map's slot colours are brighter than these)
    g.lineWidth = lw; g.strokeStyle = style === "P" ? lighten(bg, 0.25) : "rgba(160,164,172,0.8)"; g.stroke();
    g.fillStyle = style === "P" ? lighten(bg, 0.5) : "#a9adb5"; g.textAlign = "center"; g.textBaseline = "middle";
    g.font = `800 54px "Helvetica Neue", Arial, sans-serif`;
    g.fillText(text, 128, 51, 256 - 2 * o - lw - 12);
  } else {
    const r = 22;
    g.fillStyle = bg;
    g.beginPath(); g.roundRect(8, 8, 240, 80, r); g.fill();
    g.lineWidth = 5; g.strokeStyle = "rgba(255,255,255,0.9)"; g.stroke();
    g.fillStyle = "#fff"; g.textAlign = "center"; g.textBaseline = "middle";
    g.font = `800 58px "Helvetica Neue", Arial, sans-serif`;
    g.fillText(text, 128, 52, 220);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ------------------------------------------------------------------ the kit
// Triangles gathered straight into arrays (faster than one three.js geometry per part). Colours are linear [r, g, b];
// s is the surface: 0 cloth and rubber, about 0.4 plastic, 1 bare metal (see solidMaterial)
class Parts {
  constructor() { this.p = []; this.n = []; this.c = []; this.s = []; this.m = []; this.part = 0; }
  get count() { return this.s.length; }
  v(a, n, c, s) { this.p.push(a[0], a[1], a[2]); this.n.push(n[0], n[1], n[2]); this.c.push(c[0], c[1], c[2]); this.s.push(s); this.m.push(this.part); }
  // all of o, moved to (x, y, z) and, with back, first turned half round; part: which moving part it is (solidMaterial)
  put(o, part, x, y, z, back = false) {
    const k = back ? -1 : 1, P = o.p, N = o.n;
    for (let i = 0; i < o.count; i++) {
      const j = 3 * i;
      this.p.push(x + k * P[j], y + k * P[j + 1], z + P[j + 2]); this.n.push(k * N[j], k * N[j + 1], N[j + 2]);
      // One worn sector breaks the rotational symmetry of the rubber as the roller turns.
      const f = part >= 3 && o.s[i] < 0.4 && N[j + 2] > 0.85 ? 0.68 : 1;
      this.c.push(o.c[j] * f, o.c[j + 1] * f, o.c[j + 2] * f); this.s.push(o.s[i]); this.m.push(part);
    }
  }
  quad(a, b, c, d, col, s, two = false) {                 // corners anticlockwise seen from the front
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
    let n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    const k = 1 / (Math.hypot(...n) || 1); n = [n[0] * k, n[1] * k, n[2] * k];
    for (const q of [a, b, c, a, c, d]) this.v(q, n, col, s);
    if (two) this.quad(d, c, b, a, col, s);
  }
  box(x0, x1, y0, y1, z0, z1, col, s = 0.4) {             // no underside: never seen
    const A = [x0, y0, z0], B = [x1, y0, z0], C = [x1, y1, z0], D = [x0, y1, z0], E = [x0, y0, z1], F = [x1, y0, z1], G = [x1, y1, z1], H = [x0, y1, z1];
    this.quad(E, F, G, H, col, s); this.quad(A, B, F, E, col, s); this.quad(B, C, G, F, col, s); this.quad(C, D, H, G, col, s); this.quad(D, A, E, H, col, s);
  }
  frame(p, q) {                                           // two directions across the line p-q
    const d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], l = Math.hypot(...d) || 1; d[0] /= l; d[1] /= l; d[2] /= l;
    const r = Math.abs(d[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
    let u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]]; const k = Math.hypot(...u); u = u.map((x) => x / k);
    return [d, u, [u[1] * d[2] - u[2] * d[1], u[2] * d[0] - u[0] * d[2], u[0] * d[1] - u[1] * d[0]]];
  }
  tube(p, q, r, seg, col, s = 1, caps = true) {           // a round bar; seg 4 without smoothing is a square one (bar)
    const [d, u, w] = this.frame(p, q), at = (e, k) => { const t = (k * 2 * Math.PI) / seg, c = Math.cos(t), z = Math.sin(t), n = [u[0] * c + w[0] * z, u[1] * c + w[1] * z, u[2] * c + w[2] * z]; return [[e[0] + n[0] * r, e[1] + n[1] * r, e[2] + n[2] * r], n]; };
    const m = d.map((x) => -x);
    for (let k = 0; k < seg; k++) {
      const [a, na] = at(p, k), [b, nb] = at(p, k + 1), [c, nc] = at(q, k + 1), [e, ne] = at(q, k);
      this.v(a, na, col, s); this.v(c, nc, col, s); this.v(b, nb, col, s); this.v(a, na, col, s); this.v(e, ne, col, s); this.v(c, nc, col, s);
      if (caps) { this.v(p, m, col, s); this.v(a, m, col, s); this.v(b, m, col, s); this.v(q, d, col, s); this.v(c, d, col, s); this.v(e, d, col, s); }
    }
  }
  bar(p, q, w, col, s = 1, h = w) {                       // a square bar without end caps
    const [, u, t] = this.frame(p, q), o = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => [0, 1, 2].map((i) => (u[i] * a * w + t[i] * b * h) / 2));
    const at = (e, k) => [e[0] + o[k % 4][0], e[1] + o[k % 4][1], e[2] + o[k % 4][2]];
    for (let k = 0; k < 4; k++) this.quad(at(p, k), at(q, k), at(q, k + 1), at(p, k + 1), col, s);
  }
  plate(pts, y, t, col, s = 0.4) {                        // a flat plate in the x-z plane, pts convex and anticlockwise in (x, z)
    const a = y - t / 2, b = y + t / 2, N = pts.length;
    for (let i = 1; i < N - 1; i++) {
      for (const k of [0, i, i + 1]) this.v([pts[k][0], a, pts[k][1]], [0, -1, 0], col, s);
      for (const k of [0, i + 1, i]) this.v([pts[k][0], b, pts[k][1]], [0, 1, 0], col, s);
    }
    for (let i = 0; i < N; i++) { const [x0, z0] = pts[i], [x1, z1] = pts[(i + 1) % N]; this.quad([x0, a, z0], [x0, b, z0], [x1, b, z1], [x1, a, z1], col, s); }
  }
  wire(p, q, sag, col, r = 0.005) {
    let a = p;
    for (let k = 1; k <= 3; k++) { const u = k / 3, b = [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u - sag * 4 * u * (1 - u)]; this.tube(a, b, r, 3, col, 0.2, false); a = b; }
  }
  // a row of wheels on a shaft along y, centred at (x, y, z)
  row(x, y, z, half, r, n, w, seg, col, shaft, s = 0) {
    this.tube([x, y - half, z], [x, y + half, z], Math.min(0.01, r * 0.5), 5, shaft, 1, false);
    for (let k = 0; k < n; k++) { const c = y + (n > 1 ? (-1 + (2 * k) / (n - 1)) * (half - w) : 0); this.tube([x, c - w / 2, z], [x, c + w / 2, z], r, seg, Array.isArray(col[0]) ? col[k % col.length] : col, s); }
  }
  geometry(shade = null) {
    const g = new THREE.BufferGeometry(), P = this.p, C = this.c;
    if (shade) for (let i = 0; i < this.count; i++) { const k = shade(P[3 * i], P[3 * i + 1], P[3 * i + 2]); C[3 * i] *= k; C[3 * i + 1] *= k; C[3 * i + 2] *= k; }
    g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(this.n, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(C, 3));
    g.setAttribute("surf", new THREE.Float32BufferAttribute(this.s, 1));
    if (this.m.some((v) => v)) g.setAttribute("part", new THREE.Float32BufferAttribute(this.m, 1));
    return g;
  }
}

// Always drawn as a see-through material, also when fully solid: a robot that fades then never changes its place in the
// drawing order or its shader, which would show as a step. Robots are drawn before the field's clear sheets (renderOrder).
// the one material of everything solid on a robot: colour per vertex, and roughness and metalness from surf
// The moving parts are turned in the vertex shader, by the numbers in rig. part: 0 fixed; 1, 2 a turret's head; 3 the
// intake roller; 4 the launch wheels of a fixed shooter; 5, 6 those of a turret (they turn with its head too)
// A CAD model (useCad) has either a turret's head (part 1) or, with uMoves set, up to 15 groups each moved by its matrix
const TURN = `attribute float part;
      uniform vec2 uTur; uniform float uSpin, uRoll, uMoves; uniform vec4 uPiv; uniform vec3 uAx; uniform mat4 uMove[16];
      vec3 roll(vec3 p, float a) { float c = cos(a), s = sin(a); return vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x); }
      vec3 turn(vec3 p, float w) {                      // w: 1 a point, 0 a direction
        if (part < 0.5) return p;
        if (uMoves > 0.5) return (uMove[int(part + 0.5)] * vec4(p, w)).xyz;
        if (part > 2.5 && part < 3.5) { vec3 o = vec3(uAx.y, 0.0, uAx.z) * w; return roll(p - o, uRoll) + o; }
        bool second = (part > 1.5 && part < 2.5) || part > 5.5;
        vec2 q = second ? uPiv.zw : uPiv.xy;
        if (part > 3.5) { vec3 o = vec3(q.x, 0.0, uAx.x) * w; p = roll(p - o, uSpin) + o; }
        if (part < 2.5 || part > 4.5) { float a = second ? uTur.y : uTur.x, c = cos(a), s = sin(a); p.xy -= q * w; p.xy = vec2(c * p.x - s * p.y, s * p.x + c * p.y) + q * w; }
        return p;
      }`;
function solidMaterial(rig) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, transparent: true });
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, rig);
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>
      attribute float surf; varying float vSurf; varying float vWheel;
      ${TURN}`)
      .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\n  objectNormal = turn(objectNormal, 0.0);")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\n  transformed = turn(transformed, 1.0); vSurf = surf; vWheel = part > 3.5 ? 1.0 : 0.0;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vSurf; varying float vWheel; uniform float uGlow, uGrey;")
      .replace("#include <opaque_fragment>", `#include <opaque_fragment>
  gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(0.16 + 0.75 * dot(gl_FragColor.rgb, vec3(0.3, 0.59, 0.11))), uGrey);`)
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = mix(0.94, 0.30, vSurf);")
      .replace("#include <metalnessmap_fragment>", "float metalnessFactor = 0.65 * smoothstep(0.5, 1.0, vSurf);")
      .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n  totalEmissiveRadiance += vWheel * uGlow * vec3(1.0, 0.64, 0.011);");
  };
  m.customProgramCacheKey = () => "r3d-robot";
  return m;
}

// the shadow of a robot that fades: fewer and fewer of the shadow map's points are written (an ordered pattern, smoothed
// by the map's own filter), so the shadow thins out instead of going out
function shadowMaterial(rig) {
  return new THREE.ShaderMaterial({
    uniforms: { ...rig, uShade: { value: 1 } },
    vertexShader: `${TURN} void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(turn(position, 1.0), 1.0); }`,
    fragmentShader: `#include <packing>
      uniform float uShade;
      float b2(vec2 a) { a = floor(a); return fract(a.x / 2.0 + a.y * a.y * 0.75); }
      void main() {
        if (b2(gl_FragCoord.xy * 0.5) * 0.25 + b2(gl_FragCoord.xy) + 0.03 > uShade) discard;
        gl_FragColor = packDepthToRGBA(gl_FragCoord.z);
      }`,
  });
}

const lin = (hex) => new THREE.Color(hex).toArray();
const K = { tyre: lin(0x2c2d31), dark: lin(0x2f3136), core: lin(0x222428), alu: lin(0xc4c6ca), grey: lin(0x7f8287), motor: lin(0x27292d), white: lin(0xe4e4e0),
  belt: lin(0x2a2b2f), sheet: lin(0x36383d), rsl: [1.25, 0.3, 0.02], green: [0.1, 0.9, 0.35], wires: [0xb01a1a, 0x1b1c1e, 0xd0a81c, 0x1b1c1e, 0x2450a8, 0xb01a1a].map(lin) };

// ------------------------------------------------------------------ what a robot looks like
const unpack = (r) => {
  const [kind, spread, half, side, back, wall, rim, intake, ...c] = r;
  const [frame, trim, arm, roller, drive, drum, led] = c.map((h) => (h ? lin(`#${h}`).map((v) => 0.016 + 0.984 * v) : null));
  return { kind, spread: spread / 100, half: Math.min(0.31, Math.max(0.19, half / 100)), side, back, wall, rim: Math.min(1, Math.max(0.86, rim / 100)), intake, frame, trim, arm, roller, drive, drum, led };
};
const lookOf = (team, event) => ({ x: lookExtra(team), ...unpack(lookRow(team, event).slice(0, 15)), ...shooterOf(team, 30, event) });

// ------------------------------------------------------------------ one machine: { group, body }; rig: its moving parts
// L: its look; T: its height; hop: the hopper's box; fine: more round and more small parts (off in a phone-size view)
function buildMachine(L, T, hop, R, col, mats, rig, fine, shadows) {
  const g = new Parts(), H = ROBOT_HALF, F = ROBOT_FRAME / 2, seg = fine ? 10 : 7, wheelSeg = fine ? 10 : 6;
  // ---- bumpers: one padded section swept round a square with rounded corners
  {
    const rc = 0.05, cr = 0.02, a = BUMPER_T / 2, h = (BUMP_Z1 - BUMP_Z0) / 2, hc = H - a, zc = BUMP_Z0 + h, nc = fine ? 4 : 2, path = [], prof = [];
    for (let i = 0; i < 4; i++) for (let k = 0; k <= nc; k++) {
      const t = ((k / nc + i) * Math.PI) / 2, sx = [1, -1, -1, 1][i], sy = [1, 1, -1, -1][i], n = [Math.cos(t), Math.sin(t)];
      path.push([sx * (hc - rc) + n[0] * rc, sy * (hc - rc) + n[1] * rc, n[0], n[1]]);
    }
    for (let i = 0; i < 4; i++) for (const t of fine ? [0, 0.5, 1] : [0, 1]) {
      const q = ((t + i) * Math.PI) / 2, su = [1, -1, -1, 1][i], sw = [1, 1, -1, -1][i];
      prof.push([su * (a - cr) + cr * Math.cos(q), sw * (h - cr) + cr * Math.sin(q), Math.cos(q), Math.sin(q)]);
    }
    const at = (i, j) => { const [x, y, nx, ny] = path[i % path.length], [u, w, nu, nw] = prof[j % prof.length]; return [[x + nx * u, y + ny * u, zc + w], [nx * nu, ny * nu, nw]]; };
    for (let i = 0; i < path.length; i++) for (let j = 0; j < prof.length; j++) {
      const A = at(i, j), B = at(i + 1, j), C = at(i + 1, j + 1), D = at(i, j + 1);
      for (const [q, n] of [A, B, C, A, C, D]) g.v(q, n, col, 0.5);  // cloth, roughness 0.62
    }
  }
  // ---- drive base: rails, belly pan, four swerve modules (wheel, drive motors standing up at the back), battery, boards
  for (const s of [-1, 1]) {
    g.bar([-F, s * (F - 0.013), 0.105], [F, s * (F - 0.013), 0.105], 0.025, K.alu, 1, 0.05);
    g.bar([s * (F - 0.013), -F, 0.105], [s * (F - 0.013), F, 0.105], 0.025, K.alu, 1, 0.05);
    for (const t of [-1, 1]) {
      const x = s * 0.262, y = t * 0.262, a = R() * Math.PI, dx = -Math.sin(a) * 0.02, dy = Math.cos(a) * 0.02;
      g.tube([x - dx, y - dy, 0.05], [x + dx, y + dy, 0.05], 0.05, seg, K.tyre, 0);
      g.box(x - 0.06, x + 0.06, y - 0.06, y + 0.06, 0.075, 0.145, K.dark, 0.5);
      if (s < 0 || fine) { g.tube([x - 0.02, y, 0.145], [x - 0.02, y, s < 0 ? 0.215 : 0.178], 0.029, seg, K.motor, 0.7); }
      if (s < 0) g.tube([x - 0.02, y, 0.215], [x - 0.02, y, 0.226], 0.031, seg, L.drive, 1);
    }
  }
  g.box(-F + 0.03, F - 0.03, -F + 0.03, F - 0.03, 0.05, 0.06, K.dark, 0.3);
  g.box(-0.13, -0.05, -0.09, 0.09, 0.06, 0.15, K.motor, 0.4);
  if (L.k) return machine2025({ g, L, R, mats, fine, shadows, seg, Parts, K, lin, nameMesh });   // autoscout: 2025
  // ---- the mechanism tower at the back: x0 to x1, its cheeks at +-w, their tops at zt
  const x0 = -0.335, x1 = -0.135, w = L.turret ? Math.max(0.23, L.half) : L.half, zt = T - (L.turret ? 0.2 : 0.085), zm = 0.15 + (zt - 0.15) * 0.55;
  const fx = L.turret ? TURRET_X : SHOOTER_X, fz = T - 0.1, squat = zt < 0.4;
  if (L.kind === "b") {                                    // not known what it has: a closed cover with a lid, nothing showing
    const e = w + 0.02, z1 = T - 0.075, bevel = 0.05, xb = x0 - 0.005, xf = x1 + 0.01;
    g.plate([[xb, 0.16], [xf, 0.16], [xf, z1], [xb + bevel, z1], [xb, z1 - bevel]], e, 0.008, L.trim, 0.3);
    g.plate([[xb, 0.16], [xf, 0.16], [xf, z1], [xb + bevel, z1], [xb, z1 - bevel]], -e, 0.008, L.trim, 0.3);
    for (const [a, b, c, d] of [[xb, 0.16, xb, z1 - bevel], [xb, z1 - bevel, xb + bevel, z1], [xb + bevel, z1, xf, z1], [xf, z1, xf, 0.16]]) g.quad([a, e, b], [a, -e, b], [c, -e, d], [c, e, d], L.trim, 0.3, true);
    g.box(xb + bevel + 0.02, xf - 0.02, -e + 0.05, e - 0.05, z1, z1 + 0.006, L.frame, 0.3);
    g.tube([xb + 0.075, e - 0.03, z1], [xb + 0.075, e - 0.03, z1 + 0.012], 0.02, seg, K.motor, 0.4);
    g.tube([xb + 0.075, e - 0.03, z1 + 0.012], [xb + 0.075, e - 0.03, z1 + 0.046], 0.016, seg, K.rsl, 0);
  } else {
  g.box(x0 + 0.035, x1 - 0.03, -w + 0.03, w - 0.03, 0.14, zm + 0.03, K.core, 0.3);
  for (const s of [-1, 1]) {
    const y = s * w;
    if (L.side === "p") {
      g.plate([[x0, 0.15], [x1, 0.15], [x1 + 0.012, zm], [x1 - 0.045, zt + (L.turret ? 0 : 0.02)], [x0 + 0.05, zt + (L.turret ? 0 : 0.02)], [x0, zt - 0.09]], y, 0.01, L.frame, 0.45);
      g.box(x0 + 0.05, x0 + 0.13, y + s * 0.007 - 0.001, y + s * 0.007 + 0.001, zm - 0.02, zm + 0.03, K.white, 0.2);
      g.box(x0 + 0.045, x0 + 0.10, y + s * 0.007 - 0.001, y + s * 0.007 + 0.001, zm - 0.07, zm - 0.04, K.grey, 0.2);
    } else {
      for (const x of [x0 + 0.01, x1]) g.bar([x, y, 0.13], [x, y, zt], 0.022, L.frame, 1);
      g.bar([x0, y, zt], [x1 + 0.012, y, zt], 0.022, L.trim, 1);
      if (L.side === "t") {
        const n = fine ? 3 : 2;
        for (let k = 0; k < n; k++) { const a = 0.17 + ((zt - 0.17) * k) / n, b = 0.17 + ((zt - 0.17) * (k + 1)) / n; g.bar([x0 + 0.01, y, a], [x1, y, b], 0.011, L.trim, 1); g.bar([x0 + 0.01, y, b], [x1, y, a], 0.011, L.trim, 1); }
      } else if (L.side === "r") {
        const c = (x0 + x1) / 2 + 0.005;
        g.tube([c, y - 0.005, zm - 0.02], [c, y + 0.005, zm - 0.02], 0.098, fine ? 16 : 10, L.trim, 0.8);
        g.tube([c, y - 0.009, zm - 0.02], [c, y + 0.009, zm - 0.02], 0.07, fine ? 16 : 10, K.core, 0.3);
        g.tube([c, y - 0.013, zm - 0.02], [c, y + 0.013, zm - 0.02], 0.028, seg, L.drum, 0.8);
      } else {
        g.bar([x0 + 0.01, y, 0.16], [x1 + 0.03, y, zt - 0.03], 0.026, L.trim, 1, 0.014);
        g.bar([x1, y, 0.16], [x0 + 0.01, y, zm + 0.04], 0.014, L.frame, 0.7);
      }
    }
    // pulleys with their belt outside the cheek, a motor with its gearbox, wires
    const o = y + s * 0.02, px = x0 + 0.055;
    for (const [z, r] of squat ? [[0.2, 0.026], [zt - 0.05, 0.034]] : [[0.2, 0.026], [zm, 0.034], [zt - 0.05, 0.026]]) g.tube([px, o - 0.008, z], [px, o + 0.008, z], r, seg, r > 0.03 ? L.drum : K.grey, 0.8);
    for (const d of [-1, 1]) g.bar([px + d * 0.027, o, 0.2], [px + d * 0.027, o, zt - 0.05], 0.005, K.belt, 0.1, 0.012);
    const my = w < 0.27 ? o + s * 0.062 : y - s * 0.06, mz = s > 0 ? zm - 0.06 : zm + 0.035;
    g.tube([x1 - 0.05, y, mz], [x1 - 0.05, my, mz], 0.029, seg, K.motor, 0.7);
    g.tube([x1 - 0.05, my, mz], [x1 - 0.05, my + s * 0.006, mz], 0.022, seg, L.drive, 1);
    for (let k = 0; k < (fine ? 4 : 1); k++) g.wire([x0 + 0.03 + R() * 0.1, y + s * 0.012, 0.18 + R() * 0.08], [x0 + 0.05 + R() * 0.13, y + s * (0.012 + R() * 0.02), zt - 0.03 - R() * 0.12], 0.02 + R() * 0.03, K.wires[Math.floor(R() * 6)]);
  }
  g.bar([x0 + 0.01, -w, zt], [x0 + 0.01, w, zt], 0.022, L.frame, 1);
  g.bar([x0 + 0.01, -w, 0.16], [x0 + 0.01, w, 0.16], 0.022, L.frame, 1);
  g.bar([x1, -w, zt - 0.02], [x1, w, zt - 0.02], 0.018, L.trim, 1);
  // the feed rollers that lift the fuel to the shooter, facing the hopper
  for (const [k, z] of squat ? [[1, 0.27]] : [[0, 0.235], [1, zm + 0.045]]) g.row(x1 - 0.004, 0, z, w - 0.012, 0.026, fine ? 7 : 4, 0.03, wheelSeg, k ? [K.tyre, L.drum] : K.tyre, K.alu);
  // clutter, a little different on every robot: electronics on a plate, a radio, a camera on a bracket, cables
  {
    const s = R() < 0.5 ? -1 : 1, y = s * (w - 0.1), bx = x0 - 0.006;
    if (L.back !== "h") {
      g.box(bx - 0.004, bx + 0.004, y - 0.075, y + 0.075, 0.19, zm + 0.05, K.grey, 0.7);
      for (let k = 0; k < (fine ? 5 : 2); k++) { const a = y - 0.06 + R() * 0.07, z = 0.2 + R() * (zm - 0.2), c = [L.drive, K.motor, K.white, K.wires[0], K.dark][k]; g.box(bx - 0.018 - R() * 0.008, bx - 0.004, a, a + 0.03 + R() * 0.025, z, z + 0.02 + R() * 0.03, c, 0.35); }
    }
    g.box(x0 + 0.06, x0 + 0.13, -s * (w - 0.07) - 0.03, -s * (w - 0.07) + 0.03, zt - 0.0, zt + 0.016, K.white, 0.3);       // radio
    const cy = -s * Math.min(0.315, w + 0.05), cz = L.turret ? T - 0.1 : Math.min(zt - 0.02, T - 0.09);                                          // camera
    g.bar([x1 + 0.005, cy, 0.16], [x1 + 0.005, cy, cz], 0.014, K.alu, 1);
    g.box(x1 - 0.012, x1 + 0.024, cy - 0.036, cy + 0.036, cz, cz + 0.04, K.motor, 0.5);
    g.box(x1 + 0.024, x1 + 0.026, cy - 0.012, cy + 0.012, cz + 0.008, cz + 0.032, K.green, 0.2);
    // the orange signal light: on the tower's back corner, or on a post clear of the turret
    const rx = L.turret ? x1 + 0.005 : x0 + 0.05, ry = L.turret ? -cy : w - 0.035, rz = L.turret ? T - 0.055 : zt;
    if (L.turret) g.bar([rx, ry, 0.16], [rx, ry, rz], 0.014, K.alu, 1);
    g.tube([rx, ry, rz + 0.004], [rx, ry, rz + 0.016], 0.02, seg, K.motor, 0.4);
    g.tube([rx, ry, rz + 0.016], [rx, ry, rz + 0.05], 0.016, seg, K.rsl, 0);
    for (let k = 0; k < (fine ? 6 : 2); k++) { const a = -w + R() * 2 * w, b = Math.max(-w, Math.min(w, a + (R() - 0.5) * 0.4)); g.wire([x0 + 0.02 + R() * 0.03, a, zt - 0.02 - R() * 0.06], [x1 - 0.02 - R() * 0.05, b, zm + R() * 0.08], 0.03 + R() * 0.03, K.wires[Math.floor(R() * 6)]); }
    for (const t of [-1, 1]) {                             // the turning motors beside the drive motors, a gearbox on each side
      g.tube([-0.225, t * 0.215, 0.14], [-0.225, t * 0.215, 0.195], 0.022, seg, K.motor, 0.7);
      if (w < 0.29) g.box(x0 + 0.03, x0 + 0.1, t * (w + 0.03) - 0.012, t * (w + 0.03) + 0.012, 0.23, 0.29, L.drive, 0.8);
    }
  }
  // ---- its back
  if (L.back === "h") {                                    // a wide sheet or belt up the back and over the top
    const q = [[x0 - 0.008, 0.165], [x0 - 0.012, zt - 0.09], [x0 + 0.004, zt - 0.03], [x0 + 0.045, zt + 0.012], [x0 + 0.1, zt + 0.02]], e = w - 0.012;
    for (let k = 0; k < 4; k++) {
      const [a, b] = q[k], [c, d] = q[k + 1];
      g.quad([a, e, b], [a, -e, b], [c, -e, d], [c, e, d], K.sheet, 0.25, true);
      for (const s of [-1, 1]) g.bar([a - 0.003, s * w, b], [c - 0.003, s * w, d], 0.02, L.trim, 1);
    }
    g.box(x0 - 0.0145, x0 - 0.013, -e * 0.55, e * 0.2, zm - 0.03, zm + 0.02, K.grey, 0.3);
  } else {
    const thick = L.back === "x", n = squat ? 2 : 3;
    for (let k = 0; k < n; k++) {
      const z = 0.2 + ((zt - 0.05 - 0.2) * k) / (n - 1), r = thick ? 0.034 : 0.024;
      if (thick && k) g.tube([x0 + 0.005, -w + 0.02, z], [x0 + 0.005, w - 0.02, z], r, seg, L.drum, 0.35);
      else g.row(x0 + 0.012, 0, z, w - 0.012, r, fine ? 6 : 4, thick ? 0.05 : 0.035, wheelSeg, k % 2 ? [L.drum, K.tyre] : K.tyre, K.alu);
    }
    if (thick) for (const s of [-0.45, 0.4]) g.tube([x0 + 0.005, s * w - 0.02, zt - 0.05], [x0 + 0.005, s * w + 0.02, zt - 0.05], 0.036, seg, K.tyre, 0);
    if (fine) g.box(x0 + 0.02, x0 + 0.03, -0.09, 0.06, 0.2, zm - 0.03, K.grey, 0.5);
  }
  if (L.back === "p") for (const s of [-1, 1]) {           // printed panels along both sides, with plain blocks on them
    const y = s * 0.338, z = Math.min(zt, hop.z1 + 0.02), o = y + s * 0.0045;
    g.plate([[-0.34, 0.185], [0.04, 0.185], [0.1, z - 0.12], [0.02, z], [-0.34, z]], y, 0.006, K.sheet, 0.35);
    for (const [a, b, c, d, m] of [[-0.31, -0.2, z - 0.05, z - 0.025, K.white], [-0.17, -0.09, z - 0.06, z - 0.025, K.grey], [-0.3, -0.24, z - 0.12, z - 0.075, L.drive], [-0.2, -0.06, z - 0.11, z - 0.085, K.white], [-0.31, -0.16, z - 0.17, z - 0.15, K.white]])
      if (c > 0.2) g.box(a, b, o - 0.0008, o + 0.0008, c, d, m, 0.2);
    if (L.led) g.bar([-0.34, y, z + 0.006], [0.02, y, z + 0.006], 0.014, L.led.map((v) => v * 1.7), 0);
  }
  if (L.led && L.back !== "p") for (const s of [-1, 1]) g.bar([x0 - 0.004, s * w, 0.18], [x0 - 0.004, s * w, zt - 0.02], 0.012, L.led.map((v) => v * 1.7), 0);

  }

  // ---- the shooter: launch wheels on a shaft (they turn) under a curved hood. Fixed: over the tower, firing over the
  // hopper or, turned half round, out over the back. Turrets: a head on a ring that turns by itself, clear above the
  // tower (it sweeps a circle of 0.115 m about its pivot: inside the frame, the hopper and the low robots' height)
  if (L.kind === "n") g.box(x0 + 0.03, x1 + 0.02, -w + 0.02, w - 0.02, zt + 0.01, zt + 0.03, L.trim, 0.4);
  else if (L.kind !== "b") (L.turret ? L.lanes : [L.kind === "w" ? 0 : L.lanes[0]]).forEach((y0, q) => {
    const h = new Parts(), f = new Parts(), wide = L.kind === "w", hw = wide ? w - 0.02 : L.turret ? 0.074 : 0.078, ra = L.turret ? 0.085 : 0.093, arc = [];
    if (L.turret) {
      g.tube([fx, y0, zt - 0.012], [fx, y0, zt + 0.014], 0.108, fine ? 20 : 12, L.frame, 0.8);           // its ring, fixed
      h.tube([0, 0, zt + 0.014], [0, 0, zt + 0.03], 0.1, fine ? 20 : 12, L.drum, 0.8);                    // its turntable
      h.box(-0.05, 0.03, -0.045, 0.045, zt + 0.03, fz - 0.052, K.core, 0.3);
    }
    const n = fine ? 6 : 4;
    for (let k = 0; k <= n; k++) { const t = ((205 - (145 * k) / n) * Math.PI) / 180; arc.push([ra * Math.cos(t), fz + ra * Math.sin(t)]); }
    for (let k = 0; k < n; k++) {
      const [a, b] = arc[k], [c, d] = arc[k + 1];
      h.quad([a, hw, b], [a, -hw, b], [c, -hw, d], [c, hw, d], wide ? K.sheet : L.trim, 0.45, true);
      if (wide) for (const s of [-1, 0, 1]) h.bar([a, s * hw * 0.98, b], [c, s * hw * 0.98, d], 0.012, L.trim, 0.9);
    }
    const lo = L.turret ? zt + 0.03 : zt - 0.09, fr = L.turret ? 0.072 : 0.085;
    for (const s of [-1, 1]) h.plate([[-0.07, lo], [0.055, lo], [fr, fz + 0.01], [0.045, T - 0.012], [-0.045, T - 0.012], [-ra, fz]], s * (hw + 0.005), 0.007, L.turret ? L.trim : L.frame, 0.6);
    h.tube([0.05, -hw, fz + 0.052], [0.05, hw, fz + 0.052], 0.011, 6, K.alu, 1, false);
    // wheels: a pair for each lane of a wide roller, else spread along it
    if (wide && L.lanes.length > 1) { f.tube([0, -hw, 0], [0, hw, 0], 0.01, 5, K.alu, 1, false); for (const y of L.lanes) for (const [d, c] of [[-0.028, L.drum], [0.028, K.tyre]]) f.tube([0, y + d - 0.016, 0], [0, y + d + 0.016, 0], 0.05, seg + 2, c, 0.2); }
    else f.row(0, 0, 0, hw - 0.006, 0.05, wide ? (fine ? 7 : 5) : 2, wide ? 0.034 : 0.045, seg + 2, wide ? [L.drum, K.tyre] : K.tyre, K.alu, 0.2);
    const back = L.back180;
    g.put(h, L.turret ? 1 + q : 0, fx, y0, 0, back);
    g.put(f, L.turret ? 5 + q : 4, fx, y0, fz, back);
    rig.uPiv.value.setComponent(2 * q, fx); rig.uPiv.value.setComponent(2 * q + 1, y0);
  });

  // ---- the hopper over the front half: floor, posts, rim, and walls by kind
  const hx0 = hop.x0 + 0.005, hx1 = hop.x1 + 0.012, hy = hop.y1 + 0.014, hz0 = hop.z0 - 0.006, hz1 = hop.z0 + (hop.z1 - hop.z0) * L.rim;
  const cl = new Parts(), nt = new Parts(), uv = [];
  g.box(hx0, hx1, -hy, hy, hz0 - 0.006, hz0, K.dark, 0.35);
  for (const x of [0.02, 0.14, 0.26]) g.box(x - 0.012, x + 0.012, -hy + 0.02, hy - 0.02, hz0, hz0 + 0.002, K.grey, 0.4);
  const X = L.x || {}, sheet = X.box ? lin(`#${X.box}`) : K.sheet, light = sheet[1] > 0.3;     // autoscout: walls in the team's colour
  const sag = L.wall === "s" ? 0.045 : 0, rail = L.wall === "b" ? K.dark : L.arm;
  const walls = [[[hx0, hy], [hx1, hy]], [[hx1, hy], [hx1, -hy]], [[hx1, -hy], [hx0, -hy]]];
  for (const [x, y] of [[hx0, hy], [hx1, hy], [hx1, -hy], [hx0, -hy]]) g.bar([x, y, hz0], [x, y, hz1], 0.017, rail, 1);
  for (const [[ax, ay], [bx, by]] of walls) {
    const N = sag ? 4 : 1, z = (u) => hz1 - sag * 4 * u * (1 - u), nx = Math.sign(ay === by ? 0 : 1), ny = ay === by ? Math.sign(ay) : 0;
    for (let k = 0; k < N; k++) {
      const u = k / N, v = (k + 1) / N, a = [ax + (bx - ax) * u, ay + (by - ay) * u], b = [ax + (bx - ax) * v, ay + (by - ay) * v];
      if (sag) g.tube([...a, z(u)], [...b, z(v)], 0.006, 4, K.belt, 0.1, false); else g.bar([...a, z(u)], [...b, z(v)], 0.017, rail, 1);
      if (L.wall === "b" && X.stripe && ny) { const m = 9, q = lin(`#${X.stripe}`); for (let i = 0; i < m; i++) { const p = (e) => ax + ((bx - ax) * e) / m; g.quad([p(i + 1), by, hz0], [p(i), ay, hz0], [p(i), ay, hz1], [p(i + 1), by, hz1], i % 2 ? sheet : q, 0.42, true); } }
      else if (L.wall === "b") g.quad([...b, hz0], [...a, hz0], [...a, hz1], [...b, hz1], sheet, 0.42, true);
      else {
        const q = L.wall === "m" || L.wall === "s" ? nt : cl, l0 = Math.hypot(bx - ax, by - ay) * u, l1 = Math.hypot(bx - ax, by - ay) * v;
        q.quad([...b, hz0], [...a, hz0], [...a, z(u)], [...b, z(v)], K.white, 0);
        if (q === nt) for (const [s, t] of [[l1, 0], [l0, 0], [l0, z(u) - hz0], [l1, 0], [l0, z(u) - hz0], [l1, z(v) - hz0]]) uv.push(s / NET_CELL * 1.15, t / NET_CELL * 1.15);
      }
    }
    g.bar([ax, ay, hz0 + 0.012], [bx, by, hz0 + 0.012], 0.02, rail, 1, 0.024);
    if (X.cross && L.wall !== "b") { const q = lin(`#${X.cross}`); for (let i = 0; i < 2; i++) { const p = (e) => [ax + (bx - ax) * e, ay + (by - ay) * e]; g.bar([...p(i / 2), hz0], [...p((i + 1) / 2), hz1], 0.011, q, 0.5); g.bar([...p(i / 2), hz1], [...p((i + 1) / 2), hz0], 0.011, q, 0.5); } }   // autoscout
    else if (ny && L.wall !== "b") g.bar([ax, ay, ax < bx ? hz0 : hz0 + (hz1 - hz0) * 0.55], [bx, by, ax < bx ? hz0 + (hz1 - hz0) * 0.55 : hz0], 0.01, rail, 1);
    if (!X.name && !(X.stripe && ny) && (L.wall === "b" || (L.wall === "c" && ny && L.back !== "p" && fine))) {      // labels: plain blocks
      const m = L.wall === "b" ? 5 : 2;
      for (let k = 0; k < m; k++) {
        const len = Math.hypot(bx - ax, by - ay), c = (0.16 + (0.68 * k) / Math.max(1, m - 1)) * len, half = 0.018 + R() * 0.03, zz = hz0 + (hz1 - hz0) * (0.3 + R() * 0.45), hh = 0.008 + R() * 0.013, d = 0.004;
        const P = (t, h) => [ax + ((bx - ax) * t) / len + nx * d, ay + ((by - ay) * t) / len + ny * d, h];
        g.quad(P(c + half, zz - hh), P(c - half, zz - hh), P(c - half, zz + hh), P(c + half, zz + hh), k === 1 ? L.drive : light ? K.dark : K.white, 0.2);
      }
    }
  }
  if (L.wall === "s" || (L.wall === "m" && fine)) for (let k = 0; k < 5; k++) { const s = k % 2 ? 1 : -1, x = hx0 + 0.05 + R() * 0.3; g.wire([x, s * (hy + 0.004), hz1 - sag * 0.6], [x + 0.08 + R() * 0.08, s * (hy + 0.004), hz1 - 0.05 - R() * 0.08], 0.05, K.belt, 0.004); }

  // ---- the intake: arms from the hopper's sides to a roller over the front bumper (it turns)
  const inside = L.intake === "i", ix = inside ? 0.405 : 0.462, iz = inside ? 0.203 : 0.226, ro = new Parts(), rl = 0.318;
  if (L.intake === "c") ro.row(0, 0, 0, rl, 0.043, fine ? 13 : 8, 0.016, wheelSeg, L.roller, K.alu, 0.1);
  else if (inside) ro.row(0, 0, 0, rl - 0.02, 0.022, fine ? 7 : 4, 0.05, wheelSeg, L.roller, K.alu, 0.1);
  else if (L.intake === "a") { ro.tube([0, -rl, 0], [0, rl, 0], 0.03, seg, L.roller, 0.15); ro.row(0, 0, 0, rl, 0.034, 5, 0.014, wheelSeg, K.grey, K.alu, 0.3); }
  else ro.row(0, 0, 0, rl, 0.036, fine ? 9 : 6, 0.028, wheelSeg, [L.roller, K.tyre], K.alu, 0.05);
  if (!inside) for (const s of [-1, 1]) {
    const y = s * 0.352;
    if (L.intake === "w") g.plate([[0.13, hz0 + 0.03], [ix + 0.012, iz - 0.03], [ix + 0.03, iz + 0.02], [0.33, iz + 0.075], [0.14, hz0 + 0.12]], y, 0.01, L.arm, 0.5);
    else { g.bar([0.16, y, hz0 + 0.09], [ix, y, iz], 0.024, L.arm, 1, 0.014); g.bar([0.2, y, hz0 + 0.02], [ix, y, iz], 0.014, L.arm, 1); }
    g.tube([ix, y - s * 0.012, iz], [ix, y + s * 0.012, iz], 0.027, seg, K.grey, 0.8);
    if (L.intake === "o" && fine) g.wire([0.17, y, hz0 + 0.1], [ix - 0.03, y, iz + 0.02], 0.02, K.wires[Math.floor(R() * 6)]);
  }
  if (L.intake === "a") g.bar([ix + 0.03, -rl, iz - 0.02], [ix + 0.03, rl, iz - 0.02], 0.012, L.arm, 0.9, 0.034);
  if (L.intake === "h") {
    g.bar([ix + 0.034, -0.35, iz + 0.012], [ix + 0.034, 0.35, iz + 0.012], 0.014, K.alu, 1, 0.04);
    cl.quad([ix + 0.034, -0.35, iz + 0.03], [ix + 0.034, 0.35, iz + 0.03], [ix + 0.034, 0.35, iz + 0.14], [ix + 0.034, -0.35, iz + 0.14], K.white, 0);
  }

  g.put(ro, 3, ix, 0, iz);
  rig.uAx.value.set(fz, ix, iz);

  // ---- shadow casters: a few plain boxes inside the machine, drawn instead of all its parts in the shadow pass
  const shown = g.count;
  g.box(-H + 0.03, H - 0.03, -H + 0.03, H - 0.03, 0.08, 0.16, K.core);
  g.box(x0 + 0.03, x1 - 0.02, -w + 0.02, w - 0.02, 0.15, zt - 0.04, K.core);
  if (L.wall === "b") g.box(hx0, hx1 - 0.01, -hy + 0.01, hy - 0.01, 0.16, 0.3, K.core);

  const group = new THREE.Group();
  // inner parts are darker the deeper they sit
  const geo = g.geometry((x, y, z) => (z < 0.13 ? 1 : 1 - 0.5 * Math.min(1, Math.max(0, (0.37 - Math.max(Math.abs(x), Math.abs(y))) / 0.1)) * Math.min(1, Math.max(0, (T - 0.115 - z) / 0.22))));
  geo.setDrawRange(0, shown);
  const body = new THREE.Mesh(geo, mats.solid);
  body.castShadow = body.receiveShadow = shadows;
  body.customDepthMaterial = mats.shadow;
  body.renderOrder = -0.5;
  body.onBeforeShadow = () => geo.setDrawRange(shown, Infinity);
  body.onAfterShadow = () => geo.setDrawRange(0, shown);
  group.add(body);
  const extra = (parts, mat, order) => {
    if (!parts.count) return null;
    const m = new THREE.Mesh(parts.geometry(), mat);
    m.renderOrder = order;
    group.add(m);
    return m;
  };
  extra(cl, X.tint ? mats.tint(X.tint) : L.wall === "r" ? mats.rose() : mats.clear(), 3);
  if (X.name) group.add(nameMesh(X.name, X.nc, mats, [[hx1 + 0.012, 0, 1, 0, 2 * hy - 0.1], [(hx0 + hx1) / 2, hy + 0.012, 0, 1, hx1 - hx0 - 0.06], [(hx0 + hx1) / 2, -hy - 0.012, 0, -1, hx1 - hx0 - 0.06]].map(([x, y, nx, ny, w]) => ({ x, y, z: (hz0 + hz1) / 2, nx, ny, w, h: hz1 - hz0 - 0.12 }))));
  const net = extra(nt, nt.count ? mats.net() : null, 2);
  if (net) net.geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  return { group, body };
}

// autoscout: the robot's own name, as written on it (LOOKS name): flat on each of the places at (x, y, z), facing (nx, ny),
// no larger than w x h; up: written from the bottom up
function nameMesh(text, colour, mats, places, up = false) {
  const c = document.createElement("canvas"), g = c.getContext("2d"), font = `italic 800 84px "Helvetica Neue", Arial, sans-serif`;
  g.font = font; c.width = Math.ceil(g.measureText(text).width) + 24; c.height = 104;
  g.font = font; g.fillStyle = `#${colour || "f4f4f2"}`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, c.width / 2, 56);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  const pos = [], uv = [], nor = [], as = c.width / c.height;
  for (const { x, y, z, nx, ny, w, h } of places) {
    const l = up ? Math.min(h, w * as) : Math.min(w, h * as), s = l / as, tx = -ny, ty = nx;       // tx, ty: to the reader's right
    const P = (a, b) => (up ? [x - tx * b * s / 2, y - ty * b * s / 2, z + (a * l) / 2] : [x + (tx * a * l) / 2, y + (ty * a * l) / 2, z + (b * s) / 2]);
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { pos.push(...P(a, b)); nor.push(nx, ny, 0); uv.push((a + 1) / 2, (b + 1) / 2); }
  }
  const ge = new THREE.BufferGeometry();
  ge.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); ge.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); ge.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  const m = new THREE.Mesh(ge, mats.text(new THREE.MeshLambertMaterial({ map: t, transparent: true, depthWrite: false })));
  m.renderOrder = 4;
  return m;
}

// opts: shadows; fine: false for a phone-size view (fewer sides and small parts); netMap: the net's texture, shared by
// all robots of a replay (made here when not given)
export function buildRobot(slot, team, alliance, type = "tall", { shadows = true, fine = true, netMap = null, event = "", game = 2026 } = {}) {
  const hop = HOPPERS[type] || HOPPERS.tall, TOP = game === 2025 ? 0.98 : ROBOT_TYPES[type].height, H = ROBOT_HALF;
  const col = alliance === "red" ? [0.55, 0.018, 0.026] : [0.011, 0.062, 0.29];
  const css = alliance === "red" ? "#c81d2b" : "#1d4fc4";
  const root = new THREE.Group();     // position + heading
  const body = new THREE.Group();     // tilt on bumps
  root.add(body);
  // materials: one set per robot (each robot fades on its own)
  const rig = { uTur: { value: new THREE.Vector2() }, uSpin: { value: 0 }, uRoll: { value: 0 }, uGlow: { value: 0 }, uGrey: { value: 0 }, uPiv: { value: new THREE.Vector4() }, uAx: { value: new THREE.Vector3() },
    uMoves: { value: 0 }, uMove: { value: Array.from({ length: 16 }, () => new THREE.Matrix4()) } };
  const solid = solidMaterial(rig);
  const once = (make) => { let m = null; const f = (a) => m || (m = make(a)); f.peek = () => m; return f; };
  const mats = {
    solid, shadow: shadowMaterial(rig),
    clear: once(() => clearMaterial({ color: 0xe2ecf5, face: 0.13, edge: 0.42 })),
    rose: once(() => clearMaterial({ color: 0xf08a94, face: 0.24, edge: 0.4 })),
    tint: once((c) => clearMaterial({ color: new THREE.Color(`#${c}`).multiplyScalar(1.5), face: 0.52, edge: 0.3 })),   // autoscout: smoked or coloured sheet
    text: once((m) => m),                                                                                              // autoscout: the robot's own name
    net: once(() => new THREE.MeshBasicMaterial({ map: netMap || (netMap = netTexture()), transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true })),
  };
  const numTex = { team: numberTexture(String(team || slot)) };
  const numMat = new THREE.MeshLambertMaterial({ map: numTex.team, emissive: 0xffffff, emissiveIntensity: 0.28, transparent: true, depthWrite: false });
  // team numbers on all four sides
  let numbers;
  {
    const w = H - 0.052, h = 0.061, z = (BUMP_Z0 + BUMP_Z1) / 2, pos = [], nor = [], uv = [], o = H + 0.0015;
    for (const [nx, ny] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const P = (u, v) => [nx * o - ny * u * w, ny * o + nx * u * w, z + v * h];
      for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { pos.push(...P(u, v)); nor.push(nx, ny, 0); uv.push((u + 1) / 2, (v + 1) / 2); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    const m = new THREE.Mesh(g, numMat);
    m.renderOrder = 1;
    body.add(m); numbers = m;
  }
  const look = game === 2025 ? { ...look2025(team, lin), lanes: [0], turret: false } : lookOf(+team || 0, event), machine = buildMachine(look, TOP, hop, rng(77 + (game === 2025 || modelOf(team, event) === "described" ? +team : 0)), col, mats, rig, fine, shadows);
  body.add(machine.group);
  if (machine.lift) machine.lift(0);
  // shooting flash at the outlet of the lane or head that fires (flashAt)
  const flash = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.12, 24), new THREE.MeshBasicMaterial({ color: 0xffe14a, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
  flash.rotation.set(0, Math.PI / 2, 0, "ZYX");
  body.add(flash);
  // label above (sprite)
  const lab = new THREE.Sprite(new THREE.SpriteMaterial({ map: labelTexture(String(team || slot), css), depthTest: false, transparent: true }));
  lab.scale.set(0.5, 0.19, 1);
  lab.position.set(0, 0, TOP + 0.33);
  lab.renderOrder = 10;
  root.add(lab);
  // selection ring on the floor
  const ring = new THREE.Mesh(new THREE.RingGeometry(H * 1.38, H * 1.55, 48), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85, depthWrite: false }));
  ring.position.z = 0.006;
  ring.visible = false;
  root.add(ring);
  // not seen: a dashed outline of the robot's box in a light shade of the alliance colour, shown only on the ghost, so
  // it can be found on the field without selecting it and does not read as a live robot (light enough to stand out on the
  // grey carpet; lines are one pixel wide at
  // any size, so they stay crisp in a small view where the faint body alone blends into the field)
  const boxG = new THREE.BoxGeometry(2 * H, 2 * H, TOP - BUMP_Z0);
  const outline = new THREE.LineSegments(new THREE.EdgesGeometry(boxG),
    new THREE.LineDashedMaterial({ color: new THREE.Color(lighten(css, 0.72)), dashSize: 0.13, gapSize: 0.05, transparent: true, opacity: 0, depthWrite: false, toneMapped: false, fog: false }));
  boxG.dispose();
  outline.computeLineDistances();
  outline.position.z = (TOP + BUMP_Z0) / 2;
  outline.renderOrder = 9;
  outline.visible = false;
  root.add(outline);

  // the label's textures by name state (sim.js nameAt): "C" is today's label (also for null: a match without name
  // states), "P" / "U" are made on first use and kept. The one on the sprite is freed with the scene (replay.js
  // disposeScene); disposeLabels() frees the others
  // The team's own robot from CAD (models.js) in place of the machine built above
  let cad = null, meshes = machine.meshes || [machine.body], sheet = null;
  function useCad(model) {
    if (cad) return;
    cad = model; meshes = [];
    solid.side = THREE.DoubleSide; solid.forceSinglePass = true; solid.needsUpdate = true;       // its sheets have one side only
    const paint = { a11a11: new THREE.Color().setRGB(...col).getHexString() };
    machine.group.removeFromParent();
    machine.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
    for (const q of model.meshes) {
      const clear = q.name === "clear", g = modelGeometry(q, { recolour: paint, deep: 0.8, coarse: !fine });
      if (!g.attributes.part) g.setAttribute("part", new THREE.BufferAttribute(new Float32Array(q.V), 1));
      const o = new THREE.Mesh(g, clear ? sheet = sheetMaterial() : solid);
      o.renderOrder = clear ? 3 : -0.5;
      if (!clear) { o.castShadow = o.receiveShadow = shadows; o.customDepthMaterial = mats.shadow; castCheaply(o, q); meshes.push(o); }
      if (model.moves) o.frustumCulled = false;                                   // the lift goes out of the box it was baked in
      body.add(o);
    }
    if (model.pivot) rig.uPiv.value.set(model.pivot[0], model.pivot[1], 0, 0);
    if (model.moves && model.moves.length) rig.uMoves.value = 1;
    // the numbers where this robot's bumper has them
    if (model.nums.length) {
      const pos = [], nor = [], uv = [], b = model.bumper || [-H, -H, 0, H, H, 0];
      for (const [x, y, z, nx, ny] of model.nums) {
        const l = Math.min(0.72, 0.9 * (Math.abs(nx) > 0.7 ? b[4] - b[1] : b[3] - b[0])) / 2, h = (l * 84) / 512, k = 0.003;
        for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { pos.push(x + nx * k - ny * u * l, y + ny * k + nx * u * l, z + v * h); nor.push(nx, ny, 0); uv.push((u + 1) / 2, (v + 1) / 2); }
      }
      const g = numbers.geometry;
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
      g.computeBoundingSphere();
    }
    const [x0, y0] = model.lo, [x1, y1, z1] = model.hi;
    outline.geometry.dispose();
    const bx = new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - BUMP_Z0);
    outline.geometry = new THREE.EdgesGeometry(bx); bx.dispose(); outline.computeLineDistances();
    outline.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z1 + BUMP_Z0) / 2);
    lab.position.z = z1 + 0.33;
    lift(0);
  }
  function lift(z) {
    if (!cad) { if (machine.lift) machine.lift(z); return; }
    if (cad.moves) movesAt(cad, z, rig.uMove.value);
  }
  const labTex = { C: lab.material.map };
  const labText = { C: String(team || slot), P: String(team || slot), U: slot };
  // the bumper's number follows the label: the team number, or the slot label while the name is unknown. Both textures are
  // kept, the slot one made on first use
  let bumpKey = "team";
  let nameState = null, nameKey = "C";
  return {
    slot, team, alliance, type, root, body, label: lab, ring, flash,
    lift, useCad,                            // lift: 2025 only
    get hopper() { return cad && cad.bins && cad.bins.length ? cad.bins[0] : null; },     // the CAD's room for FUEL
    // Absolute angles, so a seek and continuous playback give the same picture.
    move(turrets, spin, roll, glow) {
      if (turrets) rig.uTur.value.set(turrets[0], turrets[1] || 0);
      rig.uSpin.value = spin % (2 * Math.PI); rig.uRoll.value = roll % (2 * Math.PI);
      rig.uGlow.value = glow;
    },
    flashAt(lane, opacity) {
      const y = look.lanes[lane] || 0, a = look.turret ? (lane ? rig.uTur.value.y : rig.uTur.value.x) : look.back180 ? Math.PI : 0, r = SHOOTER_OUT + 0.04;
      if (cad && cad.exit) {
        const e = cad.exit;
        if (cad.pivot) { flash.position.set(cad.pivot[0] + (e[0] + 0.12) * Math.cos(a), cad.pivot[1] + (e[0] + 0.12) * Math.sin(a), e[1]); flash.rotation.z = a; }
        else flash.position.set(e[0], e[1], e[2]);
      } else flash.position.set((look.turret ? TURRET_X : SHOOTER_X) + r * Math.cos(a), y + (look.turret ? r * Math.sin(a) : 0), TOP - 0.03);
      flash.rotation.z = a;
      flash.visible = true; flash.material.opacity = opacity;
    },
    // how solid it is drawn: sol, gho and vis of its pose (sim.js markShown), all eased there. Numbers only: nothing is
    // rebuilt, re-sorted or switched while it shows. Returns how much of a shade it throws (0..1)
    setShown(sol, gho, vis) {
      const op = sol * vis, firm = Math.min(1, Math.max(0, (sol - 0.3) / 0.7)), shade = firm * vis;
      solid.opacity = op;
      rig.uGrey.value = gho;                  // autoscout: grey while no camera sees it
      numMat.opacity = Math.min(1, sol * 1.5) * vis;
      const walls = (GHOST_WALLS + (1 - GHOST_WALLS) * firm) * vis;
      if (mats.text.peek()) mats.text.peek().opacity = op;
      for (const q of [mats.clear, mats.rose, mats.tint]) if (q.peek()) q.peek().uniforms.uFade.value = walls;
      if (mats.net.peek()) mats.net.peek().opacity = walls;
      lab.material.opacity = (GHOST_LABEL + (1 - GHOST_LABEL) * firm) * vis;
      outline.visible = gho * vis > 0.01;
      outline.material.opacity = gho * vis;
      body.visible = op > 0.004;
      if (sheet) sheet.uniforms.uFade.value = walls;
      for (const m of meshes) m.castShadow = shadows && shade > 0.03;
      mats.shadow.uniforms.uShade.value = shade;
      return shade;
    },
    // state: "C" | "P" | "U" | null (null: the label as always)
    setName(state) {
      nameState = state === "C" || state === "P" || state === "U" ? state : null;
      const k = nameState === "P" || nameState === "U" ? nameState : "C";
      if (k === nameKey) return;
      nameKey = k;
      if (!labTex[k]) labTex[k] = labelTexture(labText[k], css, k);
      lab.material.map = labTex[k];
      const bk = k === "U" && String(team || slot) !== slot ? "slot" : "team";
      if (bk !== bumpKey) {
        bumpKey = bk;
        if (!numTex[bk]) numTex[bk] = numberTexture(slot);
        numMat.map = numTex[bk];
      }
    },
    // what the label shows now: { state, text } (state null: as always); bumper: the text on the model's bumper
    nameShown() { return { state: nameState, text: labText[nameKey], bumper: bumpKey === "slot" ? slot : String(team || slot) }; },
    // what the scene does not hold at the end: the textures of the other name states, the shadow's material
    disposeLabels() {
      mats.shadow.dispose();
      for (const t of Object.values(labTex)) if (t !== lab.material.map) t.dispose();
      for (const t of Object.values(numTex)) if (t !== numMat.map) t.dispose();
    },
  };
}

// local hopper slots for carried fuel, in the order they fill (as many as the robot type carries): a loose heap, fixed by
// the seed so that it never changes. Each layer starts as rows pushed about at random and is filled in a random order;
// then the balls settle: pushed apart where they overlap, kept inside the walls, pulled down
// room: a CAD model's own hopper [x0, x1, y0, y1, z0, z1]
export function hopperSlots(type = "tall", seed = 1, max = ROBOT_TYPES[type].drawn || ROBOT_TYPES[type].cap, room = null) {
  const h = room ? { x0: room[0], x1: room[1], y0: room[2], y1: room[3], z0: room[4], z1: room[5] } : HOPPERS[type] || HOPPERS.tall, R = rng(4242 + seed * 77), r = BALL_R, D = 2 * r * 0.96, out = [];   // foam gives a little
  const lx = h.x1 - h.x0 - 2 * r, ly = h.y1 - h.y0 - 2 * r, nx = 3, ny = 4;
  for (let k = 0; out.length < max; k++) {
    const layer = [], sx = k % 2 ? 0.14 : -0.14, sy = (k >> 1) % 2 ? -0.12 : 0.12;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) layer.push([R(), h.x0 + r + lx * ((i + 0.5 + sx) / nx * 1.24 - 0.12) + (R() - 0.5) * 0.09,
      h.y0 + r + ly * ((j + 0.5 + sy) / ny * 1.2 - 0.1) + (R() - 0.5) * 0.09, h.z0 + r + k * 0.108 + R() * 0.035]);
    layer.sort((a, b) => a[0] - b[0]);
    for (const b of layer) if (out.length < max) out.push([b[1], b[2], b[3]]);
  }
  const keep = (v, a, b) => Math.max(a, Math.min(b, v));
  for (let it = 0; it < 60; it++) {
    for (const b of out) b[2] -= it < 45 ? 0.003 : 0;
    for (let i = 0; i < out.length; i++) for (let j = 0; j < i; j++) {
      const a = out[i], b = out[j], x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2], q = x * x + y * y + z * z;
      if (q >= D * D || q < 1e-9) continue;
      const d = Math.sqrt(q), m = (0.5 * (D - d)) / d;
      a[0] += x * m; a[1] += y * m; a[2] += z * m; b[0] -= x * m; b[1] -= y * m; b[2] -= z * m;
    }
    for (const b of out) { b[0] = keep(b[0], h.x0 + r, h.x1 - r); b[1] = keep(b[1], h.y0 + r, h.y1 - r); b[2] = Math.max(b[2], h.z0 + r); }
  }
  return out;
}
