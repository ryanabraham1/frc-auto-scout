// The 2025 REEFSCAPE field from primitives, for the replay. Field frame in metres, x = 0 at the blue wall, z up.
// Dimensions: the 2025 game manual section 5, as laid out in the user's own simulator (FRC-3d-sim). Where the CORAL sits
// on a branch is autoscout's own reading (autoscout/vision/field3d.py LEVEL_TIP, reef3d.py): the spots its cameras look
// at to see a CORAL land, so a replayed CORAL is where the software saw it. No FIRST artwork or CAD.
import * as THREE from "./three.js";
import * as LK from "./look.js";
import { peopleGeometry } from "./people.js";
import { mergeByMaterial, COLORS, CARPET } from "./field.js";
import { addField } from "./models.js";

const IN = 0.0254;
export const L25 = 17.548, W25 = 8.052;
const L = L25, W = W25;
export const REEF = { blue: [4.489, 4.026], red: [13.059, 4.026] };
const APOTHEM = (65.5 / 2) * IN, HALF = 6.47 * IN, TILT = (35 * Math.PI) / 180;
const SPOT = { L4: [0.76, 1.83], L3: [0.83, 1.21], L2: [0.83, 0.81], L1: [0.72, 0.52] };   // m from the REEF's middle, height
export const CORAL_LEN = 11.875 * IN, CORAL_R = 2.25 * IN, ALGAE_R = 8.125 * IN;
export const NET_Z = 76 * IN, NET_W = 48 * IN, NET_L = 144 * IN;
const flip = (al, x, y) => (al === "blue" ? [x, y] : [L - x, W - y]);
export const netAt = (al) => flip(al, L / 2, W - 72 * IN - 0.2);
export const processorAt = (al) => flip(al, 6.0, 0);
export const cageAt = (al, n) => flip(al, L / 2, W / 2 + [127.375, 84.375, 41.5][n - 1] * IN);

/** Where a CORAL rests: { p: [x, y, z] its middle, axis: its direction, n: out of the REEF's face }. */
export function branchAt(al, letter, level) {
  const i = "ABCDEFGHIJKL".indexOf(letter), [cx, cy] = REEF[al], [r, z] = SPOT[level] || SPOT.L1;
  const a = (al === "blue" ? Math.PI : 0) + (Math.floor(i / 2) * Math.PI) / 3, n = [Math.cos(a), Math.sin(a)], t = [-n[1], n[0]], s = (i % 2 ? 1 : -1) * HALF;
  const axis = level === "L4" ? [0, 0, 1] : level === "L1" ? [t[0], t[1], 0] : [n[0] * Math.cos(TILT), n[1] * Math.cos(TILT), Math.sin(TILT)];
  return { p: [cx + n[0] * r + t[0] * s, cy + n[1] * r + t[1] * s, z], axis, n };
}

/** The same shape as sim.js makeGeo() gives for 2026, as far as the engine reads it. */
export function makeGeo2025() {
  const span = (y) => ({ y0: y - 0.92, y1: y + 0.92, yc: y }), st = [W / 2 + 1.85, W / 2, W / 2 - 1.85];
  return {
    L, W, cx: L / 2, cy: W / 2, hub: { red: REEF.red, blue: REEF.blue }, HUB_HALF: APOTHEM, bumps: [],
    zb: { blue_alliance_zone: [0, 5.6], red_alliance_zone: [L - 5.6, L] }, ownZone: { blue: [0, L / 2], red: [L / 2, L] },
    outpost: { red: { x: L, y: W - 0.6 }, blue: { x: 0, y: 0.6 } }, toNeutral: { blue: 1, red: -1 },
    stations: { blue: { 1: span(st[0]), 2: span(st[1]), 3: span(st[2]) }, red: { 1: span(st[2]), 2: span(st[1]), 3: span(st[0]) } },
    groundZ: () => 0, wallX: (al) => (al === "blue" ? 0 : L), inOwnZone: () => true,
    inHub: (x, y, m = 0) => ["red", "blue"].find((al) => Math.hypot(x - REEF[al][0], y - REEF[al][1]) < APOTHEM + m) || null,
  };
}

export function buildField2025(geo, { small = false } = {}) {
  const root = new THREE.Group(), refs = { dsSign: { red: {}, blue: {} }, dsSignAspect: 0.41 / 0.19 }, contacts = [], people = [], shapes = new THREE.Group();
  const Std = (o) => new THREE.MeshStandardMaterial({ vertexColors: true, ...o });
  const MT = new THREE.MeshLambertMaterial({ map: LK.atlasTexture(), vertexColors: true }), GL = Std({ roughness: 0.55, metalness: 0 }), ME = Std({ roughness: 0.32, metalness: 0.72 });
  const clear = LK.clearMaterial(), net = new THREE.MeshBasicMaterial({ map: LK.netTexture(), transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
  const sf = (m, c) => ({ m, c: new THREE.Color(c).toArray() });
  const M = { alu: sf(ME, 0xd2d4d8), steel: sf(ME, 0x94979c), dark: sf(MT, 0x33353b), black: sf(MT, 0x1f2024), white: sf(MT, 0xefefeb), grey: sf(GL, 0x6c7178), branch: sf(GL, 0x9b6fc4),
    red: sf(GL, COLORS.red), blue: sf(GL, COLORS.blue), lineRed: sf(MT, 0xc4262e), lineBlue: sf(MT, 0x2359c8), art: sf(MT, 0xffffff) };
  const line = { red: M.lineRed, blue: M.lineBlue };
  // drawn beside the CAD too (the rest is what the model replaces, showCad): prints, tape and tags, signs, nets, cages
  const keeps = new Set([M.art, M.white, M.lineRed, M.lineBlue]);
  let keep = false;
  const add = (g, s, x = 0, y = 0, z = 0) => {
    let mat = s;
    const parent = keep || keeps.has(s) || s.isMeshBasicMaterial ? root : shapes;
    if (s.m) {
      mat = s.m;
      const n = g.attributes.position.count, c = new Float32Array(n * 3), uv = g.attributes.uv;
      for (let i = 0; i < n; i++) { c.set(s.c, i * 3); if (mat === MT && uv && !g.userData.atlas) uv.setXY(i, ...LK.ATLAS.white); }
      g.setAttribute("color", new THREE.BufferAttribute(c, 3));
    }
    const o = new THREE.Mesh(g, mat);
    o.position.set(x, y, z);
    o.castShadow = o.receiveShadow = !mat.transparent;
    parent.add(o);
    return o;
  };
  const box = (x, y, z, dx, dy, dz, s, yaw = 0) => { const o = add(new THREE.BoxGeometry(dx, dy, dz), s, x, y, z); o.rotation.z = yaw; return o; };
  const pole = (p, q, r, s, seg = 8) => {
    const a = new THREE.Vector3(...p), b = new THREE.Vector3(...q), o = add(new THREE.CylinderGeometry(r, r, a.distanceTo(b), seg), s, (a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
    o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.sub(a).normalize());
    return o;
  };
  const panel = (w, h, s, x, y, z, nx, ny, rect = null) => {
    const g = new THREE.PlaneGeometry(w, h), uv = g.attributes.uv;
    if (rect) { for (let i = 0; i < 4; i++) uv.setXY(i, uv.getX(i) ? rect[2] : rect[0], uv.getY(i) ? rect[3] : rect[1]); g.userData.atlas = true; }
    const o = add(g, s, x, y, z);
    o.up.set(0, 0, 1); o.lookAt(x + nx, y + ny, z);
    return o;
  };
  const tape = (p, q, w, s, z = 0.003) => { keep = true; const o = add(new THREE.PlaneGeometry(Math.hypot(q[0] - p[0], q[1] - p[1]), w), s, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, z); keep = false; o.rotation.z = Math.atan2(q[1] - p[1], q[0] - p[0]); };
  const tag = (id, x, y, z, yaw) => {
    const nx = Math.cos(yaw), ny = Math.sin(yaw);
    panel(10.5 * IN, 10.5 * IN, M.white, x + nx * 0.006, y + ny * 0.006, z, nx, ny);
    panel(8.125 * IN, 8.125 * IN, M.art, x + nx * 0.01, y + ny * 0.01, z, nx, ny, LK.ATLAS.tag(id));
  };

  tape([L / 2, 0], [L / 2, W], 2 * IN, M.white, 0.004);
  // guardrails between the CORAL STATIONS' corners, open at each PROCESSOR
  for (const y of [0, W]) {
    const o = y ? 1 : -1, px = y ? L - 6 : 6;
    for (const [a, b] of [[1.7, px - 0.36], [px + 0.36, L - 1.7]]) {
      const len = b - a, x = (a + b) / 2;
      box(x, y + o * 0.02, 0.025, len, 0.036, 0.05, M.alu);
      pole([a, y + o * 0.022, 0.49], [b, y + o * 0.022, 0.49], 0.02, M.alu);
      add(new THREE.PlaneGeometry(len, 0.42), clear, x, y + o * 0.02, 0.255).rotation.x = Math.PI / 2;
      for (let k = 0, n = Math.round(len / 1.8); k <= n; k++) box(a + (len * k) / n, y + o * 0.024, 0.245, 0.04, 0.04, 0.49, M.alu);
    }
    contacts.push([1.7, Math.min(y, y + o * 0.04), L - 1.7, Math.max(y, y + o * 0.04), 0.16, 0.5]);
  }

  // the match timer on both walls (refs.timer(text) redraws it when it changes)
  const tc = document.createElement("canvas"), tg = tc.getContext("2d");
  tc.width = 128; tc.height = 57;
  const tex = new THREE.CanvasTexture(tc), timerMat = new THREE.MeshBasicMaterial({ map: tex });
  tex.colorSpace = THREE.SRGBColorSpace;
  let shown = null;
  refs.timer = (text) => {
    if (text === shown) return false;
    shown = text;
    tg.fillStyle = "#08080a"; tg.fillRect(0, 0, 128, 57);
    tg.fillStyle = "#f2f6ff"; tg.font = "bold 42px system-ui, sans-serif"; tg.textAlign = "center"; tg.textBaseline = "middle";
    tg.fillText(text, 64, 31, 120);
    tex.needsUpdate = true;
    return true;
  };
  refs.timer("");

  for (const al of ["blue", "red"]) {
    const o = al === "blue" ? 1 : -1, P = (x, y) => flip(al, x, y), dir = (a) => (al === "blue" ? a : a + Math.PI), wx = al === "blue" ? 0 : L;
    // ---- alliance wall: three stations between the corners
    for (const n of [1, 2, 3]) {
      const y = geo.stations[al][n].yc, w = 1.85;
      box(wx - o * 0.025, y, 0.467, 0.05, w, 0.934, M.alu);
      panel(w - 0.06, 0.16, M.art, wx + o * 0.004, y, 1.01, o, 0, LK.ATLAS.sponsor);
      panel(w, 1.05, clear, wx - o * 0.01, y, 1.459, o, 0);
      box(wx - o * 0.03, y, 1.965, 0.06, w, 0.038, M.alu);
      box(wx - o * 0.2, y, 0.92, 0.31, 1.75, 0.025, M.alu);
      for (const s of [-1, 1]) box(wx - o * 0.03, y + (s * w) / 2, 0.99, 0.06, 0.05, 1.984, M.alu);
      const mat = new THREE.MeshBasicMaterial({ color: 0x111111 }), sy = y + o * 0.5;
      keep = true;
      box(wx - o * 0.045, sy, 1.835, 0.05, 0.41, 0.19, M.black);
      panel(0.39, 0.175, mat, wx - o * 0.012, sy, 1.835, o, 0);
      refs.dsSign[al][n] = mat;
      if (n === 2) { box(wx - o * 0.045, y - o * 0.5, 1.835, 0.05, 0.41, 0.19, M.black); panel(0.39, 0.175, timerMat, wx - o * 0.012, y - o * 0.5, 1.835, o, 0); }
      keep = false;
      for (const s of [-1, 1]) {
        const u = -0.74 + 0.03 * ((n + (s > 0)) % 3), x = wx + o * u, v = y + s * (0.46 + 0.05 * ((n * 2 + (s > 0)) % 3));
        people.push({ x, y: v, yaw: dir(0), alliance: al, team: n + (al === "red" ? 3 : 0), pose: (n + (s > 0)) % 3 ? "pad" : "sticks", reach: 0.36 });
        contacts.push([x - 0.09, v - 0.13, x + 0.09, v + 0.13, 0.2, 0.55]);
      }
    }
    contacts.push(al === "blue" ? [-0.06, 1.25, 0, W - 1.25, 0.5, 0.6] : [L, 1.25, L + 0.06, W - 1.25, 0.5, 0.6]);
    // ---- CORAL STATIONS: a wall across each corner with a 76 x 7 in mouth 37.5 in up, a chute behind it
    for (const s of [0, 1]) {
      const [mx, my] = P(0.85, s ? W - 0.625 : 0.625), yaw = dir(s ? -Math.atan2(1.7, 1.25) : Math.atan2(1.7, 1.25)), nx = Math.cos(yaw), ny = Math.sin(yaw), len = Math.hypot(1.7, 1.25);
      const at = (d, z, w, t, h, m) => box(mx + nx * d, my + ny * d, z, t, w, h, m, yaw), lo = 37.5 * IN, hi = lo + 7 * IN;
      at(-0.03, 0.05, len, 0.06, 0.1, M.alu); at(-0.03, lo - 0.02, len, 0.06, 0.04, M[al]); at(-0.03, hi + 0.02, len, 0.06, 0.04, M[al]); at(-0.03, 1.965, len, 0.06, 0.038, M.alu);
      panel(len, lo - 0.14, clear, mx - nx * 0.02, my - ny * 0.02, (lo + 0.06) / 2, nx, ny);
      panel(len, 1.94 - hi, clear, mx - nx * 0.02, my - ny * 0.02, (hi + 1.98) / 2, nx, ny);
      for (const k of [-1, 1]) { const px = mx - ny * k * (len / 2 - 0.03), py = my + nx * k * (len / 2 - 0.03); box(px - nx * 0.03, py - ny * 0.03, 0.99, 0.06, 0.06, 1.98, M.alu, yaw); }
      const slope = new THREE.BoxGeometry(0.9, 76 * IN, 0.02), c = add(slope, M.grey, mx - nx * 0.33, my - ny * 0.33, lo + 0.37);
      c.rotation.set(0, (50 * Math.PI) / 180, yaw, "ZYX");
      tag(al === "blue" ? (s ? 13 : 12) : s ? 1 : 2, mx, my, 1.486, yaw);
      const hx = mx - nx * 0.95, hy = my - ny * 0.95;
      people.push({ x: hx, y: hy, yaw, alliance: al, team: s + (al === "red" ? 7 : 0), pose: "pad", reach: 0.36 });
      contacts.push([hx - 0.09, hy - 0.13, hx + 0.09, hy + 0.13, 0.2, 0.55]);
    }
    // ---- starting line, CORAL marks
    const xs = 144 * IN + APOTHEM + 88 * IN;
    tape(P(xs, 0), P(xs, W), 2 * IN, M.black);
    for (const dy of [-72, 0, 72]) { const c = P(48 * IN, W / 2 + dy * IN); tape([c[0] - 0.06, c[1]], [c[0] + 0.06, c[1]], 0.02, M.black); tape([c[0], c[1] - 0.06], [c[0], c[1] + 0.06], 0.02, M.black); }
    // ---- REEF: hexagonal base, the L1 trough round it, twelve pipes with three branches each
    const [cx, cy] = REEF[al], hex = (r0, r1, z0, z1, m, open = false) => { const g = new THREE.CylinderGeometry(r1, r0, z1 - z0, 6, 1, open); g.rotateX(Math.PI / 2); g.rotateZ(Math.PI / 6 - Math.PI / 2); return add(g, m, cx, cy, (z0 + z1) / 2); };
    const R = APOTHEM / Math.cos(Math.PI / 6);
    hex(R, R, 0, 0.3, M.dark); hex(R, R, 0.3, 0.318, M[al]);
    hex(R - 0.27, R - 0.27, 0.318, 0.5, M[al]); hex(R - 0.33, R - 0.33, 0.5, 0.52, M.grey);
    for (let f = 0; f < 6; f++) {
      const a = (al === "blue" ? Math.PI : 0) + (f * Math.PI) / 3, nx = Math.cos(a), ny = Math.sin(a), side = 2 * APOTHEM * Math.tan(Math.PI / 6);
      box(cx + nx * (APOTHEM - 0.012), cy + ny * (APOTHEM - 0.012), 0.388, 0.024, side, 0.14, M.alu, a);       // the trough's lip
      const z = 93.5 / 2 * IN, zs = z * Math.tan(Math.PI / 6);
      tape([cx + nx * z + ny * zs, cy + ny * z - nx * zs], [cx + nx * z - ny * zs, cy + ny * z + nx * zs], 2 * IN, line[al]);
      tag((al === "blue" ? [18, 17, 22, 21, 20, 19] : [7, 8, 9, 10, 11, 6])[f], cx + nx * APOTHEM, cy + ny * APOTHEM, 0.2, a);
      for (const k of [0, 1]) {
        const letter = "ABCDEFGHIJKL"[f * 2 + k], tip = (lv, r, zz) => { const q = branchAt(al, letter, lv); const d = r - SPOT[lv][0]; return [q.p[0] + q.n[0] * d, q.p[1] + q.n[1] * d, zz]; };
        const r0 = 0.53;
        pole(tip("L2", r0, 0.35), tip("L2", r0, 1.5), 0.021, M.branch);
        for (const lv of ["L2", "L3"]) pole(tip(lv, r0, SPOT[lv][1] - Math.tan(TILT) * (SPOT[lv][0] - r0)), tip(lv, SPOT[lv][0] + 0.07, SPOT[lv][1] + 0.07 * Math.tan(TILT)), 0.021, M.branch);
        pole(tip("L4", r0, 1.5), tip("L4", SPOT.L4[0], 1.62), 0.021, M.branch); pole(tip("L4", SPOT.L4[0], 1.61), tip("L4", SPOT.L4[0], SPOT.L4[1] + 0.02), 0.021, M.branch);
      }
    }
    contacts.push([cx - 0.75, cy - 0.75, cx + 0.75, cy + 0.75, 0.6, 0.75]);
    // ---- PROCESSOR
    const [px, py] = processorAt(al), pn = al === "blue" ? 1 : -1;
    for (const s of [-1, 1]) box(px + s * 0.42, py - pn * 0.05, 0.6, 0.12, 0.16, 1.2, M[al]);
    box(px, py - pn * 0.05, 0.94, 0.72, 0.16, 0.5, M[al]); box(px, py - pn * 0.05, 0.09, 0.72, 0.1, 0.18, M.dark); box(px, py - pn * 0.3, 0.43, 0.72, 0.02, 0.5, M.black);
    tag(al === "blue" ? 16 : 3, px, py + pn * 0.032, 1.0, (pn * Math.PI) / 2);
    // ---- NET, cages, the zone under them
    const [qx, qy] = netAt(al), y0 = qy - NET_L / 2, y1 = qy + NET_L / 2, x0 = qx - NET_W / 2, x1 = qx + NET_W / 2, H = 0.42;
    const sheet = (w, h, x, y, z, rot) => { const g = new THREE.PlaneGeometry(w, h), uv = g.attributes.uv; for (let i = 0; i < 4; i++) uv.setXY(i, (uv.getX(i) * w) / LK.NET_CELL / 1.6, (uv.getY(i) * h) / LK.NET_CELL / 1.6); add(g, net, x, y, z).rotation.set(...rot); };
    sheet(NET_W, NET_L, qx, qy, NET_Z - 0.03, [0, 0, 0]);
    for (const x of [x0, x1]) { sheet(NET_L, H, x, qy, NET_Z + H / 2, [Math.PI / 2, Math.PI / 2, 0]); for (const z of [NET_Z, NET_Z + H]) pole([x, y0, z], [x, y1, z], 0.016, M[al]); }
    for (const y of [y0, y1]) { sheet(NET_W, H, qx, y, NET_Z + H / 2, [Math.PI / 2, 0, 0]); for (const z of [NET_Z, NET_Z + H]) pole([x0, y, z], [x1, y, z], 0.016, M[al]); for (const x of [x0, x1]) pole([x, y, NET_Z - 0.1], [x, y, NET_Z + H], 0.016, M.alu); }
    const d = 23 * IN, z0 = al === "blue" ? W / 2 : 0.02, z1 = al === "blue" ? W - 0.02 : W / 2;
    for (const [p, q] of [[[L / 2 - d, z0], [L / 2 - d, z1]], [[L / 2 + d, z0], [L / 2 + d, z1]], [[L / 2 - d, z0 + 0.03], [L / 2 + d, z0 + 0.03]], [[L / 2 - d, z1 - 0.03], [L / 2 + d, z1 - 0.03]]]) tape(p, q, 2 * IN, line[al], 0.005);
    keep = true;
    for (const n of [1, 2, 3]) {
      const [gx, gy] = cageAt(al, n), b = 0.42, h = 24 * IN, q = 3.4 * IN;
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) pole([gx + sx * q, gy + sy * q, b], [gx + sx * q, gy + sy * q, b + h], 0.014, M[al], 6);
      for (const z of [b, b + h]) box(gx, gy, z, 2 * q + 0.03, 2 * q + 0.03, 0.025, M[al]);
      pole([gx, gy, b + h], [gx, gy, 62 * IN], 0.006, M.black, 5);
    }
    keep = false;
    for (const s of [-1, 1]) tag(s < 0 ? (al === "blue" ? 14 : 15) : al === "blue" ? 4 : 5, L / 2 + s * 0.46, cageAt(al, 2)[1], 1.88, s < 0 ? Math.PI : 0);
  }
  // ---- the BARGE's truss: two beams on three pairs of legs
  for (const y of [-0.22, W / 2, W + 0.22]) {
    for (const s of [-1, 1]) pole([L / 2 + s * 0.3, y, 0], [L / 2 + s * 0.3, y, 1.75], 0.045, M.alu);
    for (let z = 0.15; z < 1.5; z += 0.36) { pole([L / 2 - 0.3, y, z], [L / 2 + 0.3, y, z + 0.36], 0.018, M.alu, 6); }
    contacts.push([L / 2 - 0.34, y - 0.05, L / 2 + 0.34, y + 0.05, 0.18, 0.5]);
  }
  for (const s of [-1, 1]) {
    for (const z of [1.6, 1.84]) pole([L / 2 + s * 0.4, -0.3, z], [L / 2 + s * 0.4, W + 0.3, z], 0.024, M.alu);
    for (let k = 0; k < 22; k++) { const a = -0.3 + (k * (W + 0.6)) / 22, b = a + (W + 0.6) / 22; pole([L / 2 + s * 0.4, a, k % 2 ? 1.84 : 1.6], [L / 2 + s * 0.4, b, k % 2 ? 1.6 : 1.84], 0.011, M.alu, 5); }
  }

  mergeByMaterial(root); mergeByMaterial(shapes);
  for (const o of [...root.children, ...shapes.children]) {                       // upright faces a little darker toward the floor, as the 2026 field
    const c = o.geometry.attributes.color, n = o.geometry.attributes.normal, p = o.geometry.attributes.position;
    if (c) for (let i = 0; i < c.count; i++) if (n.getZ(i) < 0.5) { const k = 0.68 + 0.32 * Math.min(1, p.getZ(i) / 0.6); c.setXYZ(i, c.getX(i) * k, c.getY(i) * k, c.getZ(i) * k); }
  }
  const crowd = new THREE.Mesh(peopleGeometry(people, !small), new THREE.MeshLambertMaterial({ vertexColors: true }));
  crowd.receiveShadow = true;
  const cs = [(L - CARPET.x) / 2, (W - CARPET.y) / 2, (L + CARPET.x) / 2, (W + CARPET.y) / 2], carpet = new THREE.Mesh(new THREE.PlaneGeometry(CARPET.x, CARPET.y), LK.carpetMaterial(cs, contacts));
  carpet.position.set(L / 2, W / 2, 0);
  carpet.receiveShadow = true;
  root.add(crowd, carpet, LK.hallFloor(cs, 13), LK.stands(cs), shapes);
  const showCad = (model) => { const made = addField(root, model, { clear }); shapes.removeFromParent(); for (const o of shapes.children) o.geometry.dispose(); return made; };
  return { root, refs, showCad };
}
