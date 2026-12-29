// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// The REBUILT (FRC 2026) field built from primitives. Field frame (metres) is used directly as the world frame:
// x from the blue alliance wall (0) to the red wall (16.541), y across the field (0 = the far guardrail for a
// broadcast camera that has red on its left, the near one with red on its right), z up.
// Footprints come from the project's field.json (= src/frc_vision_scout/field_geometry.py);
// heights and shapes from the 2026 game manual section 5, the official field drawings (2026 Field Dimension Drawings:
// FE-2026 rev B sheets 4-6, HUB GE-26300 sheets 1-4, TRENCH GE-26200), the Field Manual (3.4.4.2: signs, lights, timer)
// and the project's Blender model of the same field (experiments/synthetic/field_model.py, whose sources are listed in
// its README); anything marked "est." is estimated. What the simulated fuel touches (physics.js colliders()) is drawn
// where the simulation has it, also where the model differs: the bumps' section and the trenches' base (notes there).
//
// Drawn cheaply: every opaque piece belongs to one of four shared materials (matte with the graphics atlas, gloss paint,
// metal, diamond plate) and carries its colour per vertex, so the whole static field is a handful of draw calls
// (mergeByMaterial). Textures, light and clear plastic: look.js.
import * as THREE from "./three.js";
import { IN } from "./sim.js";
import * as LK from "./look.js";
import { HUB_IN } from "./physics.js";
import { peopleGeometry } from "./people.js";
import { addField } from "./models.js";

export const COLORS = { red: 0xb01f20, blue: 0x0c56a6, redDark: 0x6e1a22, blueDark: 0x1a2f6e, fuel: 0xf3ea1e };
export const CARPET = { x: 888 * IN, y: 360 * IN };        // two rolls, past the field's ends and sides [FE-2026-01]

// AprilTags [WPILib 2026-rebuilt-welded.json, as field_geometry.TAGS]: id: [x, y, z, yaw deg]
const TAGS = {
  1: [11.87798, 7.424776, 0.889, 180], 2: [11.915419, 4.63804, 1.12395, 90], 3: [11.311865, 4.390238, 1.12395, 180],
  4: [11.311865, 4.034638, 1.12395, 180], 5: [11.915419, 3.431235, 1.12395, 270], 6: [11.87798, 0.6445, 0.889, 180],
  7: [11.952884, 0.6445, 0.889, 0], 8: [12.271019, 3.431235, 1.12395, 270], 9: [12.519177, 3.679038, 1.12395, 0],
  10: [12.519177, 4.034638, 1.12395, 0], 11: [12.271019, 4.63804, 1.12395, 90], 12: [11.952884, 7.424776, 0.889, 0],
  13: [16.533317, 7.403313, 0.55245, 180], 14: [16.533317, 6.971513, 0.55245, 180], 15: [16.532962, 4.323563, 0.55245, 180],
  16: [16.532962, 3.891763, 0.55245, 180], 17: [4.663084, 0.6445, 0.889, 0], 18: [4.625619, 3.431235, 1.12395, 270],
  19: [5.229174, 3.679038, 1.12395, 0], 20: [5.229174, 4.034638, 1.12395, 0], 21: [4.625619, 4.63804, 1.12395, 90],
  22: [4.663084, 7.424776, 0.889, 0], 23: [4.58818, 7.424776, 0.889, 180], 24: [4.270019, 4.63804, 1.12395, 90],
  25: [4.021861, 4.390238, 1.12395, 180], 26: [4.021861, 4.034638, 1.12395, 180], 27: [4.270019, 3.431235, 1.12395, 270],
  28: [4.58818, 0.6445, 0.889, 180], 29: [0.007747, 0.665963, 0.55245, 0], 30: [0.007747, 1.097763, 0.55245, 0],
  31: [0.008077, 3.745713, 0.55245, 0], 32: [0.008077, 4.177513, 0.55245, 0],
};

export function buildField(geo, opts = {}) {
  const { L, W } = geo;
  const root = new THREE.Group();
  const shapes = new THREE.Group();                    // what the CAD model replaces (showCad)
  const refs = { hubRim: {}, hubGlow: {}, hubPanels: {} };
  const shadow = opts.shadows !== false;

  // ---------------------------------------------------------------- materials
  const Std = (o) => new THREE.MeshStandardMaterial({ vertexColors: true, ...o });
  const MT = new THREE.MeshLambertMaterial({ map: LK.atlasTexture(), vertexColors: true });      // matte, and the graphics
  const GL = Std({ roughness: 0.6, metalness: 0 });                                            // powder coat, HDPE
  const ME = Std({ roughness: 0.31, metalness: 0.74 });                                         // aluminium, steel
  const DP = Std({ roughness: 0.19, metalness: 0.83, map: LK.diamondTexture() });                // diamond plate
  const clear = LK.clearMaterial();
  const net = new THREE.MeshBasicMaterial({ map: LK.netTexture(), transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
  // a surface: a shared material and a colour (hex, or [r, g, b] linear, above 1 for a lit lamp)
  const sf = (m, c) => ({ m, c: Array.isArray(c) ? c : new THREE.Color(c).toArray() });
  const M = {
    alu: sf(ME, 0xd2d4d8), steel: sf(ME, 0x94979c), dark: sf(MT, 0x404248), black: sf(MT, 0x39393f),
    white: sf(MT, 0xeeeeec), hdpe: sf(GL, 0xdcdcd8), plate: sf(DP, 0xf1f2f4), skirt: sf(ME, 0x8b8e93), art: sf(MT, 0xffffff),
    seam: sf(MT, 0x2c2b30), staging: sf(MT, 0x66656b), line: sf(MT, 0xefefeb),
    red: sf(GL, COLORS.red), blue: sf(GL, COLORS.blue),
    lineRed: sf(MT, 0xc4262e), lineBlue: sf(MT, 0x2359c8),
    lampRed: sf(MT, [1.7, 0.13, 0.1]), lampBlue: sf(MT, [0.12, 0.36, 1.9]), lampOff: sf(MT, 0x7a4a12), sign: sf(MT, 0x3c3e43),
  };
  const lamp = { red: M.lampRed, blue: M.lampBlue }, lineOf = { red: M.lineRed, blue: M.lineBlue };

  // drawn beside the CAD too: tape, prints and tags, the diamond plate, signs, lamps and nets
  const keeps = new Set([M.line, M.lineRed, M.lineBlue, M.seam, M.staging, M.art, M.plate, M.sign, M.lampRed, M.lampBlue, M.lampOff]);
  const add = (geom, s, x, y, z, parent = null) => {
    let mat = s;
    parent = parent || (keeps.has(s) || s.isMeshBasicMaterial ? root : shapes);
    if (s.m) {
      mat = s.m;
      const n = geom.attributes.position.count, c = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) c.set(s.c, i * 3);
      geom.setAttribute("color", new THREE.BufferAttribute(c, 3));
      if (mat === MT && !geom.userData.atlas) { const uv = geom.attributes.uv; for (let i = 0; i < n; i++) uv.setXY(i, ...LK.ATLAS.white); }
    }
    const m = new THREE.Mesh(geom, mat);
    m.position.set(x, y, z);
    m.castShadow = shadow && !mat.transparent; m.receiveShadow = shadow && !mat.transparent;
    parent.add(m);
    return m;
  };
  // box by extents (in any order)
  const boxX = (x0, x1, y0, y1, z0, z1, mat, parent = null) =>
    add(new THREE.BoxGeometry(Math.abs(x1 - x0), Math.abs(y1 - y0), Math.abs(z1 - z0)), mat, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, parent);
  // a w x h panel at (x, y, z) facing (nx, ny, 0); rect: its part of the atlas
  const plane = (w, h, mat, x, y, z, nx, ny, rect = null) => {
    const g = new THREE.PlaneGeometry(w, h);
    if (rect) {
      const uv = g.attributes.uv;
      for (let i = 0; i < 4; i++) uv.setXY(i, uv.getX(i) ? rect[2] : rect[0], uv.getY(i) ? rect[3] : rect[1]);
      g.userData.atlas = true;
    }
    const m = add(g, mat, x, y, z);
    m.up.set(0, 0, 1);
    m.lookAt(x + nx, y + ny, z);
    return m;
  };
  const pole = (p, q, r, mat, seg = 8) => {          // a round tube between two points
    const a = new THREE.Vector3(...p), b = new THREE.Vector3(...q), len = a.distanceTo(b);
    const m = add(new THREE.CylinderGeometry(r, r, len, seg), mat, (a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    return m;
  };
  // The alliance ends are laid out once, in the blue layout (u from the own alliance wall into the field, v from the
  // guardrail at the OUTPOST), and placed for red half a turn about the field's centre, as the real field is
  const end = (a) => {
    const X = (u) => (a === "blue" ? u : L - u), Y = (v) => (a === "blue" ? v : W - v), o = a === "blue" ? 1 : -1;
    return { X, Y, o,
      box: (u0, u1, v0, v1, z0, z1, mat) => boxX(X(u0), X(u1), Y(v0), Y(v1), z0, z1, mat),
      face: (w, h, mat, u, v, z, rect) => plane(w, h, mat, X(u), Y(v), z, o, 0, rect),              // faces the field
      pole: (p, q, r, mat, seg) => pole([X(p[0]), Y(p[1]), p[2]], [X(q[0]), Y(q[1]), q[2]], r, mat, seg) };
  };
  const people = [];                                   // the drive teams and human players: people.js
  const contacts = [];                                 // where the carpet is darkened: [x0, y0, x1, y1, reach, strength]

  // ---------------------------------------------------------------- tape on the carpet [5.3]
  const tape = (x0, x1, y0, y1, s, z = 0.003) => add(new THREE.PlaneGeometry(x1 - x0, y1 - y0), s, (x0 + x1) / 2, (y0 + y1) / 2, z);
  const tw = 2 * IN, zb = geo.zb;
  tape((L - CARPET.x) / 2, (L + CARPET.x) / 2, W / 2 - 1.5 * IN, W / 2 + 1.5 * IN, M.seam, 0.002);   // the rolls' seam, 3 in black [FE-2026 sheet 2]
  for (const s of [-1, 1]) tape(geo.cx + s * 40 * IN - tw / 2, geo.cx + s * 40 * IN + tw / 2, 0, W, M.staging);  // FUEL staging lines [Field Manual 3.13]; autoscout: faint, the wide shots of 2026cmptx and 2026cc show none
  tape(geo.cx - tw / 2, geo.cx + tw / 2, 0, W, M.line, 0.004);                       // CENTER LINE [5.3]
  tape(zb.blue_alliance_zone[1] - tw, zb.blue_alliance_zone[1], 0, W, M.lineBlue);   // ALLIANCE ZONE / starting line
  tape(zb.red_alliance_zone[0], zb.red_alliance_zone[0] + tw, 0, W, M.lineRed);
  for (const x of [-25 * IN, L + 25 * IN]) tape(x - tw / 2, x + tw / 2, 0, W, M.line);  // HUMAN STARTING LINES, behind the walls

  // ---------------------------------------------------------------- guardrails [5.2]: 20 in, clear panels between a
  // round top tube and a bottom channel; posts about 72 in apart (scaled off FE-2026 sheet 3), their feet outside
  const GR = 20 * IN, NP = Math.round(L / (72 * IN));
  for (const y of [0, W]) {
    const o = y === 0 ? -1 : 1;
    boxX(0, L, y + o * 0.004, y + o * 0.04, 0, 2 * IN, M.alu);
    pole([0, y, GR - 0.005], [L, y, GR - 0.005], 0.02, M.alu, 8);      // autoscout: measured on 2026cmptx's wide shot, the arm's end and its foot below too
    const p = add(new THREE.PlaneGeometry(L, GR - 0.09), clear, L / 2, y + o * 0.02, GR / 2);
    p.rotation.x = Math.PI / 2;
    for (let i = 0; i <= NP; i++) {
      const x = Math.min(L - 0.02, Math.max(0.02, (i * L) / NP));
      boxX(x - 0.02, x + 0.02, y + o * 0.004, y + o * 0.044, 0, GR - 0.02, M.alu);
      boxX(x - 0.025, x + 0.025, y + o * 0.044, y + o * 0.42, 0, 0.03, M.alu);
    }
    contacts.push([0, Math.min(y, y + o * 0.04), L, Math.max(y, y + o * 0.04), 0.16, 0.5]);
  }

  // ---------------------------------------------------------------- alliance walls and driver stations [5.9]
  // Along each wall, from the OUTPOST end: OUTPOST, DRIVER STATION 3, TOWER WALL, DRIVER STATION 2, DRIVER STATION 1
  // (manual Figure 5-14). Station middles from the clear sheets in the field CAD, as field_model.STATIONS; each is 72 in
  // wide. A 36.8 in diamond plate base, a clear sheet and a top rail, its top 78.1 in up (field_model.WALL_TOP); a 70 x
  // 6 in sponsor panel with its top at 42.9 in; on the drivers' side a 69 x 12.25 in shelf on top of the plate.
  // Under the top rail, on the drivers' side of the clear sheet [Field Manual 3.4.4.2, figures 3-10 to 3-12; sizes and
  // places scaled off those figures, field_model.team_signs]: the team sign at the drivers' left end, 16 x 7.5 in, its
  // middle 20 in from the station's, top edge 76 in; the light stack at the station's middle (two alliance lamps over
  // the amber stop lamp, dark in play); at station 2 the match timer, as the sign but at the other end, beside the tower.
  // Drivers' left is +v in the blue layout, so the half turn puts it right on both walls.
  const DS_BASE = 36.8 * IN, DS_TOP = 1.984, SPON0 = 36.9 * IN, SPON1 = 42.9 * IN, SHELF_W = 69 * IN, SHELF_D = 12.25 * IN;
  const STATIONS = { 1: 7.114, 2: 5.2855, 3: 2.206 }, HALF = 36 * IN, OUT_W = 49.84 * IN;
  const SIGN_W = 0.41, SIGN_H = 0.19, SIGN_OFF = 0.5, SIGN_TOP = 1.93, STACK = 0.08, STACK_H = 0.22;
  refs.dsSign = { red: {}, blue: {} };
  refs.dsSignAspect = (SIGN_W - 0.02) / (SIGN_H - 0.015);
  // the timer's digits: one small picture for both walls, redrawn only when the time changes (refs.timer(text); it
  // returns whether it was)
  const tc = document.createElement("canvas"), tg = tc.getContext("2d");
  tc.width = 128; tc.height = 57;
  const timerTex = new THREE.CanvasTexture(tc), timerMat = new THREE.MeshBasicMaterial({ map: timerTex });
  timerTex.colorSpace = THREE.SRGBColorSpace;
  let timerText = null;
  refs.timer = (text) => {
    if (text === timerText) return false;
    timerText = text;
    tg.fillStyle = "#08080a"; tg.fillRect(0, 0, 128, 57);
    tg.fillStyle = "#f2f6ff"; tg.font = "bold 42px system-ui, sans-serif"; tg.textAlign = "center"; tg.textBaseline = "middle";
    tg.fillText(text, 64, 31, 120);
    timerTex.needsUpdate = true;
    return true;
  };
  refs.timer("");
  for (const a of ["blue", "red"]) {
    const E = end(a);
    const post = (v) => E.box(0, -0.06, v - 0.025, v + 0.025, 0, DS_TOP, M.alu);
    for (const n of [1, 2, 3]) {
      const v = STATIONS[n], v0 = v - HALF, v1 = v + HALF;
      const pl = E.box(-0.004, -0.05, v0, v1, 0, DS_BASE, M.plate), uv = pl.geometry.attributes.uv, ps = pl.geometry.attributes.position;
      for (let i = 0; i < uv.count; i++) uv.setXY(i, ps.getY(i) / 0.11, ps.getZ(i) / 0.11);
      E.face(70 * IN, SPON1 - SPON0, M.art, 0.003, v, (SPON0 + SPON1) / 2, LK.ATLAS.sponsor);
      E.face(2 * HALF, DS_TOP - DS_BASE, clear, -0.01, v, (DS_BASE + DS_TOP) / 2);
      E.box(0, -0.06, v0, v1, DS_TOP - 1.5 * IN, DS_TOP, M.alu);                                // top rail
      // shelf and its two supports, on the drivers' side
      E.box(-0.05, -0.05 - SHELF_D, v - SHELF_W / 2, v + SHELF_W / 2, DS_BASE - 1 * IN, DS_BASE, M.alu);
      for (const s of [-1, 1]) E.box(-0.05, -0.05 - SHELF_D, v + s * 31.5 * IN - 0.015, v + s * 31.5 * IN + 0.015, 0.1, DS_BASE - 1 * IN, M.steel);
      // team sign: the FIELD-facing side shows the team number (texture set by the page)
      const zs = SIGN_TOP - SIGN_H / 2;
      E.box(-0.017, -0.065, v + SIGN_OFF - SIGN_W / 2, v + SIGN_OFF + SIGN_W / 2, SIGN_TOP - SIGN_H, SIGN_TOP, M.sign);
      const signMat = new THREE.MeshBasicMaterial({ color: 0x111111 });
      E.face(SIGN_W - 0.02, SIGN_H - 0.015, signMat, -0.0145, v + SIGN_OFF, zs);
      refs.dsSign[a][n] = signMat;
      if (n === 2) {
        E.box(-0.017, -0.065, v - SIGN_OFF - SIGN_W / 2, v - SIGN_OFF + SIGN_W / 2, SIGN_TOP - SIGN_H, SIGN_TOP, M.sign);
        E.face(SIGN_W - 0.02, SIGN_H - 0.015, timerMat, -0.0145, v - SIGN_OFF, zs);
      }
      const z0 = SIGN_TOP + 0.02 - STACK_H, seg = (STACK_H - 0.02) / 3, r = STACK / 2;
      const lampAt = (k, rr, h0, h1, m, seg2 = 12) => E.pole([-0.04, v, z0 + k * seg + h0], [-0.04, v, z0 + k * seg + h1], rr, m, seg2);
      for (let k = 0; k < 3; k++) { lampAt(k, r * 0.92, 0.006, seg - 0.006, k ? lamp[a] : M.lampOff); lampAt(k, r, -0.004, 0.006, M.sign); }     // round lamps between dark rings
      lampAt(3, r, -0.006, 0.006, M.sign);
      // two of the drive team, standing behind the shelf; the driver-station camera looks out between them
      for (const s of [-1, 1]) person(E, a, -0.74 + 0.03 * ((n + (s > 0)) % 3), v + s * (0.46 + 0.05 * ((n * 2 + (s > 0)) % 3)), n + (a === "red" ? 3 : 0), (n + (s > 0) + (a === "red")) % 3 ? "pad" : "sticks", 0.36);
    }
    for (const v of [0.025, OUT_W + 0.0128, STATIONS[3] + HALF, STATIONS[2] - HALF, STATIONS[1] - HALF, W - 0.025]) post(v);
    contacts.push(a === "blue" ? [-0.06, 0, 0, W, 0.5, 0.6] : [L, 0, L + 0.06, W, 0.5, 0.6]);
  }
  function person(E, alliance, u, v, team, pose, reach) {
    const x = E.X(u), y = E.Y(v);
    people.push({ x, y, yaw: alliance === "blue" ? 0 : Math.PI, alliance, team, pose, reach });
    contacts.push([x - 0.09, y - 0.13, x + 0.09, y + 0.13, 0.2, 0.55]);
  }

  // ---------------------------------------------------------------- hubs [5.4; drawing GE-26300 sheets 1-4]
  // Body 47 x 47 x 49.75 in; hexagonal opening, top edge 72.000 in, 41.93 in across the flats (outside), corners toward
  // the alliance wall and the neutral zone; net frame 58.41 in wide, top bar 120.36 in high and 10.26 in behind the
  // neutral-zone face; AprilTags at 44.25 in (WPILib poses below). Sides (facing the guardrails): black panels with the
  // teal graphic (38 x 24 in, 11.4 to 35.4 in up, field_model.HUB_ART); alliance-wall face and neutral-zone face: black
  // band with the tags over clear polycarbonate. The funnel's throat is 0.34 m in radius (the Blender model's reading of
  // the field CAD, shot_sim.THROAT_R). The sloped panels round the top are the light diffusers.
  // Estimated (scaled from the drawings, no dimension given): roof (47 -> 40 in square, 49.75 -> 57 in), net loop at 65
  // in, exits (four 8.5 x 7 in openings in a band 30-39.5 in high on the neutral-zone face), the poles' exact ends.
  const HUB = 47 * IN, BODY_H = 49.75 * IN, TOP_H = 72 * IN, FLATS = 41.93 * IN, THROAT = 0.34 / Math.cos(Math.PI / 6);
  const ROOF_H = 57 * IN, ROOF_TOP = 40 * IN, NET_W = 58.41 * IN, NET_TOP = 120.36 * IN, NET_BACK = 10.26 * IN, LOOP_Z = 65 * IN;
  const EXIT_Z0 = 30 * IN, EXIT_Z1 = 39.5 * IN, SKIRT = 4 * IN;
  const hexR = (flats) => flats / Math.sqrt(3);          // circumradius of a hexagon from its across-flats size
  const hexTube = (r1, r0, h) => { const g = new THREE.CylinderGeometry(r1, r0, h, 6, 1, true); g.rotateX(Math.PI / 2); g.rotateZ(Math.PI / 6); return g; };
  for (const a of ["blue", "red"]) {
    const [hx, hy] = geo.hub[a], sg = geo.toNeutral[a], H2 = HUB / 2;
    contacts.push([hx - H2, hy - H2, hx + H2, hy + H2, 0.55, 0.75]);
    // base skirt and corner posts
    boxX(hx - H2, hx + H2, hy - H2, hy + H2, 0, SKIRT, M.skirt);
    for (const dx of [-1, 1]) for (const dy of [-1, 1]) {
      const px = hx + dx * (H2 - 0.75 * IN), py = hy + dy * (H2 - 0.75 * IN);
      boxX(px - 0.75 * IN, px + 0.75 * IN, py - 0.75 * IN, py + 0.75 * IN, SKIRT, BODY_H, M.steel);
    }
    // sides (guardrail-facing): black walls with the teal graphic
    for (const dy of [-1, 1]) {
      boxX(hx - H2, hx + H2, hy + dy * (H2 - 0.4 * IN), hy + dy * H2, SKIRT, BODY_H, M.black);
      plane(0.96, 0.61, M.art, hx + dy * 0.011, hy + dy * (H2 + 0.004), 0.595, 0, dy, LK.ATLAS.hub);
    }
    // alliance-wall face and neutral-zone face: black band (tags) over clear polycarbonate
    for (const dx of [-1, 1]) {
      const fx = hx + dx * H2, back = dx === sg;
      boxX(fx - dx * 0.4 * IN, fx, hy - H2, hy + H2, EXIT_Z1, BODY_H, M.black);
      if (back) {
        // the four exits: openings in a black strip over the ramp's white lip (flush with the face, as the CAD's); the
        // balls come out through them
        boxX(fx - dx * 0.4 * IN, fx, hy - H2, hy + H2, EXIT_Z0 - 1 * IN, EXIT_Z0, M.white);
        for (let k = 0; k < 4; k++) {
          const ey = hy + (k - 1.5) * 10.5 * IN;
          if (k < 3) boxX(fx - dx * 0.4 * IN, fx, ey + 4.25 * IN, ey + 6.25 * IN, EXIT_Z0, EXIT_Z1, M.black);
        }
        boxX(fx - dx * 0.4 * IN, fx, hy - H2, hy - 15.25 * IN - 4.75 * IN, EXIT_Z0, EXIT_Z1, M.black);
        boxX(fx - dx * 0.4 * IN, fx, hy + 15.25 * IN + 4.75 * IN, hy + H2, EXIT_Z0, EXIT_Z1, M.black);
      }
      const z1 = back ? EXIT_Z0 - 1 * IN : EXIT_Z1;
      plane(HUB - 2 * IN, z1 - SKIRT, clear, fx + dx * 0.002, hy, (SKIRT + z1) / 2, dx, 0);
      // internal frame seen through the clear panel
      for (const z of [14 * IN, 26 * IN]) boxX(fx - dx * 2 * IN, fx - dx * 1 * IN, hy - H2 + 0.02, hy + H2 - 0.02, z, z + 1.2 * IN, M.steel);
    }
    boxX(hx - H2 + 0.03, hx + H2 - 0.03, hy - H2 + 0.03, hy + H2 - 0.03, SKIRT, SKIRT + 0.01, M.dark);
    // inside, the way a ball takes (physics.js HUB_IN, the surfaces it rolls on): the chute's two walls under the
    // throat, the white ramp down to the exits, the plate and the driven roller over its lower end, the lanes' dividers
    {
      const Q = HUB_IN, slab = (u0, z0, u1, z1, half, t, mat) => {      // its upper face runs from (u0, z0) to (u1, z1)
        const len = Math.hypot(u1 - u0, z1 - z0), nu = -(z1 - z0) / len, nz = (u1 - u0) / len;
        const m = add(new THREE.BoxGeometry(len, 2 * half, t), mat, hx + sg * ((u0 + u1) / 2 - (nu * t) / 2), hy, (z0 + z1) / 2 - (nz * t) / 2);
        m.rotation.y = -sg * Math.atan2(z1 - z0, u1 - u0);
      };
      for (let k = 0; k < 3; k++) slab(...Q.RAMP[k], ...Q.RAMP[k + 1], Q.SIDE + 0.02, 0.012, M.hdpe);
      const [c0, c1] = Q.CHUTE, zl = Q.LID[1] + Q.LID_SLOPE * (c1 - Q.LID[0]);
      boxX(hx + sg * (c0 - 0.008), hx + sg * c0, hy - Q.SIDE, hy + Q.SIDE, Q.CHUTE_Z, Q.THROAT_Z - 0.03, M.hdpe);
      boxX(hx + sg * c1, hx + sg * (c1 + 0.008), hy - Q.SIDE, hy + Q.SIDE, zl, Q.THROAT_Z - 0.03, M.hdpe);
      slab(Q.LID[0], Q.LID[1], c1, zl, Q.SIDE, 0.008, M.dark);
      pole([hx + sg * 0.33, hy - Q.SIDE, 1.062], [hx + sg * 0.33, hy + Q.SIDE, 1.062], 0.032, M.dark, 10);
      for (const v of [-0.267, 0, 0.267]) boxX(hx + sg * 0.44, hx + sg * (H2 - 0.012), hy + v - 0.006, hy + v + 0.006, 0.772, 0.9, M.dark);
    }
    // the light diffusers (the four sloped panels, and the rim): milky white, tinted and lit while this hub counts
    // (replay.js updateScene sets hubRim, hubPanels and hubGlow every frame)
    const lit = new THREE.MeshLambertMaterial({ color: 0xc9ccd0, emissive: a === "red" ? 0xffc4bd : 0xb4e2ff, emissiveIntensity: 0 });
    refs.hubRim[a] = lit;
    const roof = new THREE.CylinderGeometry(ROOF_TOP / Math.SQRT2, HUB / Math.SQRT2, ROOF_H - BODY_H, 4, 1, true).toNonIndexed();
    roof.computeVertexNormals(); roof.rotateX(Math.PI / 2); roof.rotateZ(Math.PI / 4);
    add(roof, lit, hx, hy, (BODY_H + ROOF_H) / 2);
    add(new THREE.TorusGeometry(hexR(FLATS), 0.45 * IN, 5, 6), lit, hx, hy, TOP_H, root);
    // the flat top round the funnel and the funnel's throat, seen from above
    const top = new THREE.MeshLambertMaterial({ color: 0xb9bcc1, emissive: a === "red" ? 0xff2a22 : 0x1c62ff, emissiveIntensity: 0, side: THREE.DoubleSide });
    refs.hubPanels[a] = top;
    const sh = new THREE.Shape(), q = ROOF_TOP / 2, hole = new THREE.Path();
    sh.moveTo(-q, -q); sh.lineTo(q, -q); sh.lineTo(q, q); sh.lineTo(-q, q);
    for (let k = 0; k <= 6; k++) { const t = (k * Math.PI) / 3; hole[k ? "lineTo" : "moveTo"](THROAT * Math.cos(t), THROAT * Math.sin(t)); }
    sh.holes.push(hole);
    add(new THREE.ShapeGeometry(sh), top, hx, hy, ROOF_H + 0.002);
    add(hexTube(THROAT, THROAT, ROOF_H - HUB_IN.COLLAR_Z), top, hx, hy, (ROOF_H + HUB_IN.COLLAR_Z) / 2);      // the collar under the throat: a real hole
    // the clear hexagonal funnel up to the opening (corners toward the walls); it fills with the light when lit
    const funnel = LK.clearMaterial({ face: 0.07, edge: 0.4, tint: a === "red" ? 0xff4a3c : 0x3f86ff });
    refs.hubGlow[a] = funnel;
    const fg = hexTube(hexR(FLATS), THROAT, TOP_H - ROOF_H).toNonIndexed();
    fg.computeVertexNormals();
    add(fg, funnel, hx, hy, (ROOF_H + TOP_H) / 2);
    // net frame on the neutral-zone side: long poles from the body's sides to the top bar, short braces, the loop
    const xr = hx + sg * (H2 + NET_BACK), yN = NET_W / 2, R = 0.7 * IN, x7 = hx + sg * 7.3 * IN;
    for (const dy of [-1, 1]) {
      const y = hy + dy * yN;
      boxX(hx - sg * 12 * IN, hx + sg * H2, y - dy * 5.7 * IN, y, BODY_H, BODY_H + 2 * IN, M.steel);      // side frame
      pole([hx + sg * 1 * IN, y, BODY_H + 1 * IN], [xr, y, NET_TOP], R, M.steel);                       // long pole
      pole([hx + sg * 19.5 * IN, y, BODY_H + 1 * IN], [hx + sg * 28 * IN, y, 103 * IN], R, M.steel);     // short pole
      pole([x7, y, LOOP_Z], [xr, y, LOOP_Z], R, M.steel);                                               // loop arm
    }
    pole([xr, hy - yN, NET_TOP], [xr, hy + yN, NET_TOP], R, M.steel);                                   // top bar
    pole([xr, hy - yN, LOOP_Z], [xr, hy + yN, LOOP_Z], R, M.steel);                                     // loop, back
    // the net: one sheet across the back, one down each side under the long pole; uv in cells
    const sheet = (P, uv) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(P.flat(), 3));
      g.setAttribute("uv", new THREE.Float32BufferAttribute(uv.flat().map((v) => v / LK.NET_CELL), 2));
      g.computeVertexNormals();
      add(g, net, 0, 0, 0);
    };
    const nh = NET_TOP - LOOP_Z, nd = Math.abs(xr - x7);
    const A = [xr, hy - yN, LOOP_Z], B = [xr, hy + yN, LOOP_Z], C = [xr, hy + yN, NET_TOP], D = [xr, hy - yN, NET_TOP];
    sheet([A, B, C, A, C, D], [[0, 0], [NET_W, 0], [NET_W, nh], [0, 0], [NET_W, nh], [0, nh]]);
    for (const dy of [-1, 1]) { const y = hy + dy * yN; sheet([[x7, y, LOOP_Z], [xr, y, LOOP_Z], [xr, y, NET_TOP]], [[0, 0], [nd, 0], [nd, nh]]); }
  }

  // a prism from an outline in (along the field, z), centred on xc, from y0 to y1
  const prism = (pts, xc, y0, y1, mat) => {
    const g = new THREE.ExtrudeGeometry(new THREE.Shape(pts.map(([u, z]) => new THREE.Vector2(u, z))), { depth: y1 - y0, bevelEnabled: false });
    g.rotateX(Math.PI / 2);
    return add(g, mat, xc, y1, 0);
  };
  // ---------------------------------------------------------------- bumps [5.5]: 73 x 44.4 x 6.513 in, 15 deg ramps of
  // alliance-coloured HDPE, grey steel ends. The section is the one the simulation rolls balls and robots over
  // (geo.groundZ: up to 6.513 in within 20 in, a 4.4 in flat top); the real one [GE-26100 sheet 2] is a sharp ridge at
  // 6.56 in with a 0.61 in lip at its foot, at most 0.6 in from it
  for (const b of geo.bumps) {
    const d = (b.x1 - b.x0) / 2, h = geo.BUMP_H, r = geo.BUMP_RUN, xc = (b.x0 + b.x1) / 2;
    prism([[-d, 0], [d, 0], [d - r, h], [r - d, h]], xc, b.y0 + 0.004, b.y1 - 0.004, M[b.alliance]);
    contacts.push([b.x0, b.y0, b.x1, b.y1, 0.2, 0.45]);
  }

  // ---------------------------------------------------------------- trenches [5.6; FE-2026 sheets 4-6, GE-26200 to 26225]
  // One arm across the lane from the guardrail to a base at the bump: 22.25 in clear underneath, 50.34 in from the
  // guardrail to the base (welded field), the base 12.00 in wide, a steel box with sloped ends in the alliance colour.
  // The arm lies on the base; the AprilTags stand back to back on a grey mount on the arm (tag centre 35.00 in high,
  // 24.97 in from the base; the panels' top is the 40.25 in overall height). Fixed arm with black bracket plates on the
  // scoring-table side (y = 0), hinged arm with a grey pivot on the other [GE-26202, GE-26201].
  // Drawn as the simulation has it (physics.js): both arms 5.8 in wide (the drawings: fixed 6, hinged 4), the base's
  // ledge 6.5 in up at its ends (the CAD: 8.5). Its post under the arm at the guardrail is drawn where the real foot is
  const TR_CLR = 22.25 * IN, ARM_W = 5.8 * IN, ARM_D = 4 * IN, POST_W = 12 * IN, LANE = 50.34 * IN, TAG_Z = 35 * IN;
  for (const e of geo.field.elements.filter((k) => k.kind === "trench")) {
    const xs = e.poly.map((p) => p[0]), ys = e.poly.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), xc = (x0 + x1) / 2, hb = (x1 - x0) / 2, hr = 5 * IN;
    const fixed = Math.min(...ys) < 0.1, gy = fixed ? 0 : W, dir = fixed ? 1 : -1;
    const yA = gy + dir * LANE, yB = gy + dir * (LANE + POST_W), ya = Math.min(yA, yB), yb = Math.max(yA, yB), ym = (yA + yB) / 2;
    const mat = M[e.alliance];
    prism([[-hb, 0], [hb, 0], [hb, 6.5 * IN], [hr, 19.84 * IN], [hr, TR_CLR], [-hr, TR_CLR], [-hr, 19.84 * IN], [-hb, 6.5 * IN]], xc, ya, yb, mat);
    boxX(xc - ARM_W / 2, xc + ARM_W / 2, gy - dir * 0.16, yB, TR_CLR, TR_CLR + ARM_D, mat);   // autoscout: its end is outside the guardrail
    if (fixed) for (const s of [-1, 1]) boxX(xc + s * ARM_W / 2, xc + s * (ARM_W / 2 + 0.006), ya + 0.01, yb - 0.01, TR_CLR - 4 * IN, TR_CLR + ARM_D, M.black);
    else boxX(xc - 3 * IN, xc + 3 * IN, ym - 4 * IN, ym + 4 * IN, TR_CLR + ARM_D, TR_CLR + ARM_D + 3 * IN, M.steel);
    const nz = xc < L / 2 ? 1 : -1;                         // its foot, outside too, on the neutral zone's side of the arm
    boxX(xc + (nz * ARM_W) / 2, xc + nz * (ARM_W / 2 + 0.07), gy - dir * 0.15, gy - dir * 0.09, 0, TR_CLR + 0.135, M.alu);
    // the grey tag mount and the two panels, back to back (tags themselves: WPILib poses below)
    const ty = gy + dir * (LANE - 24.97 * IN);
    boxX(xc - 1.18 * IN, xc + 1.18 * IN, ty - 0.11, ty + 0.11, TR_CLR + ARM_D, TAG_Z + 2 * IN, M.steel);
    for (const s of [-1, 1]) boxX(xc + s * 1.2 * IN, xc + s * 1.475 * IN, ty - 5 * IN, ty + 5 * IN, TAG_Z - 5 * IN, TAG_Z + 5 * IN, M.white);
    contacts.push([x0, ya, x1, yb, 0.3, 0.6]);
  }

  // ---------------------------------------------------------------- towers [5.8; GE-26500]: a black base plate, two
  // uprights and three rungs in the alliance colour, a grey support from each upright back to the wall (35 to 43 in up),
  // and the TOWER WALL: black, level with the alliance wall's face, the teal graphic on its upper half (40 x 33 in, top
  // edge 76 in, field_model.TOWER_ART), an aluminium top rail at 78.25 in
  const UPR_H = 72.1 * IN, RUNGS = [27, 45, 63].map((v) => v * IN), RUNG_R = 1.66 / 2 * IN;
  for (const a of ["blue", "red"]) {
    const tb = geo.towerBox[a], E = end(a), o = E.o, wallX = E.X(0);
    const up = geo.field.tower_uprights[a], yc = (tb.y0 + tb.y1) / 2;
    boxX(wallX, wallX + o * 45.18 * IN, yc - 19.5 * IN, yc + 19.5 * IN, 0, 0.25 * IN, M.black);
    boxX(wallX + o * 0.001, wallX - o * 0.02, tb.y0 + 0.02, tb.y1 - 0.02, 0.01, 78.25 * IN - 0.03, M.black);
    boxX(wallX, wallX - o * 0.06, tb.y0, tb.y1, 78.25 * IN - 0.04, 78.25 * IN, M.alu);
    plane(1.01, 0.85, M.art, wallX + o * 0.004, yc, 1.92 - 0.425, o, 0, LK.ATLAS.tower);
    for (const k of ["near", "far"]) {
      const [ux, uy] = up[k];
      boxX(ux - 1.75 * IN, ux + 1.75 * IN, uy - 0.75 * IN, uy + 0.75 * IN, 0.25 * IN, UPR_H, M[a]);
      boxX(wallX, ux, uy - 0.02, uy + 0.02, 38 * IN, 40.5 * IN, M.alu);
    }
    const span = Math.abs(up.near[1] - up.far[1]) + 1.5 * IN + 2 * 5.875 * IN;
    for (const z of RUNGS) add(new THREE.CylinderGeometry(RUNG_R, RUNG_R, span, 10), M[a], up.near[0], (up.near[1] + up.far[1]) / 2, z);
    contacts.push([Math.min(wallX, wallX + o * 45.18 * IN), yc - 19.5 * IN, Math.max(wallX, wallX + o * 45.18 * IN), yc + 19.5 * IN, 0.1, 0.35]);
  }

  // ---------------------------------------------------------------- depots [5.7]: 42 x 27 in, 3 x 1.125 in barriers
  for (const a of ["blue", "red"]) {
    const b = geo.depotBox[a], h = 1.125 * IN, t = 3 * IN, inner = a === "blue" ? b.x1 : b.x0, o = a === "blue" ? -1 : 1;
    boxX(b.x0, b.x1, b.y0, b.y0 + t, 0, h, M[a]);
    boxX(b.x0, b.x1, b.y1 - t, b.y1, 0, h, M[a]);
    boxX(inner, inner + o * t, b.y0 + t, b.y1 - t, 0, h, M[a]);
    contacts.push([b.x0, b.y0, b.x1, b.y1, 0.08, 0.3]);
  }

  // ---------------------------------------------------------------- outposts [5.9.2; GE-26000]: a clear corner wall in
  // an aluminium frame, as high as the stations', with the CORRAL opening (32 x 7 in, bottom 1.88 in, a pipe in its
  // middle) and the CHUTE opening (31.8 x 7 in, bottom 28.1 in); behind it the clear chute, rising 15 degrees away from
  // the field, and the corral, 35.8 x 37.6 in of floor inside 8.13 in clear walls. Chute length est.
  refs.chute = {};
  for (const a of ["blue", "red"]) {
    const op = geo.outpost[a], out = a === "blue" ? -1 : 1, E = end(a), v = E.Y(op.y), x = op.x;
    const bar = (z0, z1) => E.box(0, -0.045, 0, OUT_W, z0, z1, M.alu);
    bar(0, 1.88 * IN); bar(8.88 * IN, 8.88 * IN + 0.04); bar(28.13 * IN - 0.04, 28.13 * IN); bar(35.13 * IN, 35.13 * IN + 0.04); bar(DS_TOP - 1.5 * IN, DS_TOP);
    for (const [z0, z1] of [[8.88 * IN + 0.04, 28.13 * IN - 0.04], [35.13 * IN + 0.04, DS_TOP - 1.5 * IN]]) E.face(OUT_W, z1 - z0, clear, -0.012, OUT_W / 2, (z0 + z1) / 2);
    for (const s of [-1, 1]) for (const [z0, z1] of [[1.88 * IN, 8.88 * IN], [28.13 * IN, 35.13 * IN]]) {      // beside the openings
      const vo = v + s * 16 * IN, ve = s < 0 ? 0 : OUT_W;
      if (Math.abs(ve - vo) > 0.03) E.box(0, -0.03, Math.min(vo, ve), Math.max(vo, ve), z0, z1, M.alu);
    }
    E.pole([-0.02, v, 1.88 * IN], [-0.02, v, 8.88 * IN], RUNG_R, M.alu);
    for (const y of [13, 14].map((id) => W - TAGS[id][1])) E.face(0.34, 0.42, M.black, 0.002, y, 21.75 * IN);   // dark plates behind the two tags
    const len = 0.95, ang = (15 * Math.PI) / 180, cw = 31.8 * IN / 2, at = (d, dz = 0) => [-(0.07 + d * Math.cos(ang)), 28.1 * IN + d * Math.sin(ang) - 0.004 + dz];
    const [ua, za] = at(0), [ub, zb1] = at(len), roof = 6.1 * IN / Math.cos(ang);
    for (const dz of [0, roof]) {                                                                  // chute floor and top
      const g = new THREE.PlaneGeometry(len, 2 * cw);
      add(g, clear, E.X((ua + ub) / 2), op.y, (za + zb1) / 2 + dz).rotation.y = -out * ang;
      for (const s of [-1, 1]) E.pole([0, v + s * cw, 28.1 * IN + dz], [ub, v + s * cw, zb1 + dz], 0.011, M.alu, 6);
    }
    for (const s of [-1, 1]) {
      const g = new THREE.PlaneGeometry(len, 6.1 * IN), m = add(g, clear, E.X((ua + ub) / 2), E.Y(v + s * cw), (za + zb1) / 2 + roof / 2);
      m.rotation.set(Math.PI / 2, 0, 0); m.rotation.z = out * ang;
      E.box(ub - 0.02, ub + 0.02, v + s * cw - 0.015, v + s * cw + 0.015, 0, zb1 + roof, M.alu);           // legs at its far end
    }
    const kw = 35.8 * IN / 2, kd = 37.6 * IN, kh = 8.13 * IN;                                      // corral
    E.face(2 * kw, kh, clear, -kd, v, kh / 2);
    for (const s of [-1, 1]) { plane(kd, kh, clear, E.X(-kd / 2), E.Y(v + s * kw), kh / 2, 0, 1); E.box(-0.05, -kd, v + s * kw - 0.006, v + s * kw + 0.006, kh - 0.012, kh, M.alu); }
    E.box(-kd - 0.006, -kd + 0.006, v - kw, v + kw, kh - 0.012, kh, M.alu);
    refs.chute[a] = { x, y: op.y, out, ang, z0: 28.1 * IN };
    person(E, a, -1.43, v + 0.08, a === "red" ? 7 : 0, "chute", 0.38);                               // the human player, at the chute's far end
  }

  // ---------------------------------------------------------------- AprilTags: 8.125 in tags on 10.5 in white panels
  const e = 5.25 * IN, f = e - 0.014, board = new THREE.Shape();
  board.moveTo(-f, -e);
  board.lineTo(f, -e); board.quadraticCurveTo(e, -e, e, -f);
  board.lineTo(e, f); board.quadraticCurveTo(e, e, f, e);
  board.lineTo(-f, e); board.quadraticCurveTo(-e, e, -e, f);
  board.lineTo(-e, -f); board.quadraticCurveTo(-e, -e, -f, -e);
  const blank = new THREE.ShapeGeometry(board, 3);
  for (const [id, [x, y, z, yaw]] of Object.entries(TAGS)) {
    const nx = Math.round(Math.cos((yaw * Math.PI) / 180)), ny = Math.round(Math.sin((yaw * Math.PI) / 180));
    const m = add(blank, M.art, x + nx * 0.004, y + ny * 0.004, z);
    m.up.set(0, 0, 1); m.lookAt(x + nx, y + ny, z);
    plane(8.125 * IN, 8.125 * IN, M.art, x + nx * 0.007, y + ny * 0.007, z, nx, ny, LK.ATLAS.tag(+id));
  }

  mergeByMaterial(root);
  mergeByMaterial(shapes);
  // upright faces darken a little toward the floor (baked into the colours: soft shading for nothing per frame)
  for (const m of [...root.children, ...shapes.children]) {
    const c = m.geometry.attributes.color, n = m.geometry.attributes.normal, p = m.geometry.attributes.position;
    if (!c) continue;
    for (let i = 0; i < c.count; i++) if (n.getZ(i) < 0.5) {
      const k = 0.68 + 0.32 * Math.min(1, p.getZ(i) / 0.6);
      c.setXYZ(i, c.getX(i) * k, c.getY(i) * k, c.getZ(i) * k);
    }
  }

  // the people: one still mesh; they cast no shadow of their own (the carpet is darkened at their feet)
  const crowd = new THREE.Mesh(peopleGeometry(people, !opts.small), new THREE.MeshLambertMaterial({ vertexColors: true }));
  crowd.receiveShadow = shadow;
  root.add(crowd);

  // ---------------------------------------------------------------- the carpet and the hall floor round it
  const cs = [(L - CARPET.x) / 2, (W - CARPET.y) / 2, (L + CARPET.x) / 2, (W + CARPET.y) / 2];
  const carpet = new THREE.Mesh(new THREE.PlaneGeometry(CARPET.x, CARPET.y), LK.carpetMaterial(cs, contacts));
  carpet.position.set(L / 2, W / 2, 0);
  carpet.receiveShadow = shadow;
  root.add(carpet, LK.hallFloor(cs, 13), LK.stands(cs), shapes);
  // the CAD model (models.js) in place of the shapes built above
  const showCad = (model) => {
    const own = {};
    for (const k of ["hubRim", "hubPanels", "hubGlow"]) for (const a of ["blue", "red"]) own[`${k}.${a}`] = refs[k][a];
    const made = addField(root, model, { clear, own });
    shapes.removeFromParent();
    for (const m of shapes.children) m.geometry.dispose();
    return made;
  };
  return { root, refs, showCad };
}

// Merge the static meshes under `root` into one mesh per material (and shadow flags), in root's local frame.
// Meshes (or groups) with userData.dyn are left alone.
export function mergeByMaterial(root) {
  root.updateMatrixWorld(true);
  const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const groups = new Map(), remove = [];
  root.traverse((o) => {
    if (!o.isMesh || o === root) return;
    for (let p = o; p && p !== root; p = p.parent) if (p.userData.dyn) return;
    const key = `${o.material.uuid}|${o.castShadow}|${o.receiveShadow}|${o.renderOrder}`;
    if (!groups.has(key)) groups.set(key, { mat: o.material, cast: o.castShadow, recv: o.receiveShadow, ro: o.renderOrder, geoms: [] });
    const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
    g.applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, o.matrixWorld));
    groups.get(key).geoms.push(g);
    remove.push(o);
  });
  for (const o of remove) o.parent.remove(o);
  for (const { mat, cast, recv, ro, geoms } of groups.values()) {
    const names = ["position", "normal", "uv"];
    if (mat.vertexColors) names.push("color");
    const n = geoms.reduce((s, g) => s + g.attributes.position.count, 0);
    const out = new THREE.BufferGeometry();
    for (const nm of names) {
      const size = nm === "uv" ? 2 : 3, arr = new Float32Array(n * size);
      let off = 0;
      for (const g of geoms) {
        const a = g.attributes[nm];
        if (a) arr.set(a.array.subarray(0, a.count * size), off);
        off += g.attributes.position.count * size;
      }
      out.setAttribute(nm, new THREE.BufferAttribute(arr, size));
    }
    out.computeBoundingSphere();
    const m = new THREE.Mesh(out, mat);
    m.castShadow = cast; m.receiveShadow = recv; m.renderOrder = ro;
    root.add(m);
  }
}
