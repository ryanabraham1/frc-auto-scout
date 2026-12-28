// The 2025 REEFSCAPE machines, on the drive base and bumpers of robots.js: five archetypes built from one kit of parts. An
// elevator, a long arm that turns up and extends, a short tower, a tipping tray and a fixed ramp, each with the team's
// own proportions, colours and extra parts from its row in ourlooks.js (LOOKS_2025). A resemblance, not a model of the
// real robot. The scoring head goes to the height its CORAL was credited at (lift); how high it really was between
// scores is not known. A team without a row gets the plain elevator.
import * as THREE from "./three.js";
import { ROBOT_FRAME, ROBOT_HALF } from "./sim.js";
import { LOOK_2025, LOOKS_2025 } from "./ourlooks.js";

const HEAD_LOW = 0.42, HEAD_REACH = 1.55, ELEVATOR_TRAVEL = 0.78;

/** the team's row over the defaults, colours read; k is always set, which is how robots.js knows a 2025 machine */
export function look2025(team, lin) {
  const L = { ...LOOK_2025, ...LOOKS_2025[+team] }, c = (v) => (typeof v === "string" ? lin(`#${v}`).map((q) => 0.014 + 0.986 * q) : v);
  for (const k of ["c", "t", "hc", "wc", "side", "deck", "led", "low", "post", "chain"]) if (L[k]) L[k] = c(L[k]);
  if (L.fun) L.fun = [L.fun[0], c(L.fun[1]), c(L.fun[2])];
  if (L.gi) L.gi = L.gi.map(c);
  L.drive = L.t;
  return L;
}

export function machine2025({ g, L, R, mats, fine, shadows, seg, Parts, K, lin, nameMesh }) {
  const H = ROBOT_HALF, F = ROBOT_FRAME / 2, group = new THREE.Group(), cl = new Parts(), wseg = fine ? 10 : 7;
  const { w, h, y: y0, c, t } = L, xe = L.x, glow = (v) => v.map((q) => q * 1.7), ys = L.one ? [y0 - 0.05, y0 + 0.05] : [y0 - w, y0 + w];
  const lattice = (p, a, b, z0, z1, half, col) => {        // zigzag between the bars of a truss post, from z0 to z1
    const n = Math.max(3, Math.round((z1 - z0) / 0.1));
    for (let k = 0; k < n; k++) { const u = z0 + ((z1 - z0) * k) / n, v = z0 + ((z1 - z0) * (k + 1)) / n, s = k % 2 ? 1 : -1; p.bar([a - s * half, b, u], [a + s * half, b, v], 0.011, col, 0.9); }
  };
  const sheet = (p, a, b, q, d, col) => p.quad(a, b, q, d, col, 0.35, true);

  // ---- on the frame: battery side, boards, the drive's wires, coloured corner plates, a low front panel
  g.box(-0.31, -0.17, -0.17, 0.02, 0.06, 0.1, K.dark, 0.4); g.box(-0.3, -0.2, 0.06, 0.14, 0.06, 0.13, K.white, 0.3);
  g.box(0.1, 0.2, 0.04, 0.16, 0.06, 0.1, K.dark, 0.5); g.box(0.12, 0.2, -0.16, -0.06, 0.06, 0.12, K.motor, 0.5);
  if (fine) for (let k = 0; k < 8; k++) { const a = -0.28 + R() * 0.5, b = -0.24 + R() * 0.48; g.wire([a, b, 0.11], [a + (R() - 0.5) * 0.24, b + (R() - 0.5) * 0.24, 0.12 + R() * 0.05], 0.02, K.wires[Math.floor(R() * 6)]); }
  if (L.deck) for (const s of [-1, 1]) for (const q of [-1, 1]) { const a = s * (F - 0.005), b = q * (F - 0.005); g.box(Math.min(a, a - s * 0.14), Math.max(a, a - s * 0.14), Math.min(b, b - q * 0.14), Math.max(b, b - q * 0.14), 0.15, 0.158, L.deck, 0.35); }
  if (L.low) { g.box(F - 0.03, F - 0.018, -0.27, 0.27, 0.14, 0.34, L.low, 0.4); if (fine) for (let k = 0; k < 4; k++) g.box(F - 0.019, F - 0.0165, -0.22 + k * 0.12, -0.15 + k * 0.12, 0.2 + (k % 2) * 0.05, 0.225 + (k % 2) * 0.05, L.low[1] > 0.3 ? K.dark : K.white, 0.2); }
  g.tube([-0.28, -0.24, 0.15], [-0.28, -0.24, 0.165], 0.02, seg, K.motor, 0.4); g.tube([-0.28, -0.24, 0.165], [-0.28, -0.24, 0.2], 0.016, seg, K.rsl, 0);

  // ---- the folded floor intake behind: two arms and two rows of rollers
  if (L.gi) {
    const [a, b] = L.gi;
    for (const s of [-1, 1]) { g.plate([[-0.27, 0.15], [-0.21, 0.15], [-0.3, 0.42], [-0.4, 0.56], [-0.44, 0.52], [-0.36, 0.38]].reverse(), s * 0.29, 0.012, a, 0.6); g.tube([-0.24, s * 0.27, 0.17], [-0.24, s * 0.31, 0.17], 0.035, seg, K.motor, 0.6); }
    for (const [x, z] of [[-0.4, 0.52], [-0.33, 0.4]]) g.row(x, 0, z, 0.285, 0.034, fine ? 9 : 5, 0.034, wseg, b, K.alu, 0.1);
    g.bar([-0.27, -0.29, 0.27], [-0.27, 0.29, 0.27], 0.02, a, 0.8);
  }

  // ---- the part that goes up and the head on it, about their own heights
  const st = new Parts(), hd = new Parts(), moving = L.k === "elev" || L.k === "arm";
  const wheels = (p, x, z, half) => p.row(x, 0, z, half, 0.034, 3, 0.03, wseg, L.wc, K.alu, 0.1);
  const tube = (p, x) => {                                 // two cheeks and the rollers that hold a CORAL between them
    for (const s of [-1, 1]) p.plate([[x, -0.1], [x + 0.23, -0.05], [x + 0.28, 0.03], [x + 0.13, 0.1], [x, 0.09]], s * 0.092, 0.01, L.hc, 0.55);
    p.box(x, x + 0.03, -0.1, 0.1, -0.09, 0.08, K.dark, 0.5); wheels(p, x + 0.19, 0.058, 0.09); wheels(p, x + 0.17, -0.07, 0.09);
    p.tube([x + 0.05, 0.1, 0.02], [x + 0.05, 0.16, 0.02], 0.028, seg, K.motor, 0.7);
  };
  const claw = (p, x) => {                                 // a curved jaw with wheels at its tips, for CORAL and ALGAE
    const arc = [[0, 0.02], [0.05, 0.13], [0.15, 0.19], [0.26, 0.17], [0.31, 0.1]];
    for (const s of [-1, 1]) for (const [n, m] of [[1, 1], [-1, 0.8]]) for (let k = 0; k < 4; k++) { const [a, b] = arc[k], [q, d] = arc[k + 1]; p.bar([x + a * m, s * 0.1, b * n], [x + q * m, s * 0.1, d * n], 0.05, L.hc, 0.5, 0.012); }
    wheels(p, x + 0.3, 0.1, 0.13); wheels(p, x + 0.22, -0.12, 0.13); wheels(p, x + 0.12, 0.13, 0.13);
    p.box(x - 0.02, x + 0.03, -0.09, 0.09, -0.06, 0.07, K.dark, 0.5);
  };

  if (L.k === "elev") {
    const lean = L.a ? 0.17 : 0, wt = L.a ? w * 0.8 : w, top = y0 - 0;
    const at = (s, z) => (L.one ? ys[s > 0 ? 1 : 0] : top + s * (w + (wt - w) * (z / h)));
    for (const s of [-1, 1]) {
      const pw = L.truss ? 0.02 : L.one ? 0.04 : 0.042;
      if (L.a) { g.bar([xe + lean, at(s, 0.1), 0.1], [xe + 0.02, at(s, h), h], 0.034, c, 1); g.bar([xe - lean - 0.04, at(s, 0.1), 0.1], [xe - 0.02, at(s, h), h], 0.034, c, 1); g.bar([xe + lean * 0.5, at(s, 0.5), h * 0.5], [xe - lean * 0.6, at(s, 0.5), h * 0.5], 0.02, c, 1); }
      else if (L.truss) { for (const d of [-0.045, 0.045]) g.bar([xe + d, at(s, 0), 0.08], [xe + d, at(s, h), h], pw, c, 0.9); lattice(g, xe, at(s, h), 0.12, h - 0.02, 0.045, t); }
      else g.bar([xe, at(s, 0), 0.08], [xe, at(s, h), h], pw, c, 0.9, 0.05);
      if (!L.a && !L.one) g.bar([-0.3, at(s, 0), 0.12], [xe - 0.02, at(s, 0), h * 0.6], 0.022, c, 1);
      g.tube([xe - 0.07, at(s, 0) - s * 0.03, 0.17], [xe - 0.07, at(s, 0) - s * 0.11, 0.17], 0.032, seg, K.motor, 0.7);
      if (L.side && (!L.one || s > 0)) {
        const y = at(s, 0) + s * 0.034, d = L.a ? lean : 0.075;
        g.plate([[xe - d - 0.02, 0.13], [xe + d, 0.13], [xe + 0.05, h - 0.02], [xe - 0.06, h - 0.02]], y, 0.007, L.side, 0.4);
      }
      if (L.led) g.bar([xe + (L.a ? lean : 0.032), at(s, 0) - s * 0.012, 0.16], [xe + 0.034, at(s, h) - s * 0.012, h - 0.06], 0.014, glow(L.led), 0);
      if (L.chain) {                                       // the cable chain: up beside the mast and over in a loop
        const q = Array.isArray(L.chain) ? L.chain : K.motor, y = at(s, 0) + s * 0.035, z = h * 0.82, x = xe - 0.055;
        if (s > 0 || w > 0.2) { g.bar([x, y, 0.16], [x, y, z], 0.03, q, 0.15, 0.02); for (let k = 0; k < 5; k++) { const a = (k * Math.PI) / 5, b = ((k + 1) * Math.PI) / 5, r = 0.045; g.bar([x + r - r * Math.cos(a), y, z + r * Math.sin(a)], [x + r - r * Math.cos(b), y, z + r * Math.sin(b)], 0.03, q, 0.15, 0.02); } g.bar([x + 0.09, y, z], [x + 0.09, y, z * 0.55], 0.03, q, 0.15, 0.02); }
      }
    }
    if (L.one) { g.box(xe - 0.05, xe + 0.05, y0 - 0.055, y0 + 0.055, h - 0.04, h + 0.01, K.dark, 0.5); g.bar([-0.3, y0, 0.12], [xe - 0.02, y0, h * 0.55], 0.024, K.alu, 1); }
    else { g.bar([xe, at(-1, h), h], [xe, at(1, h), h], 0.034, c, 0.9); if (L.truss) { g.bar([xe, at(-1, h), h - 0.07], [xe, at(1, h), h - 0.07], 0.018, t, 0.9); for (let k = 0; k < 6; k++) { const a = -w + (2 * w * k) / 6, b = -w + (2 * w * (k + 1)) / 6; g.bar([xe, a, k % 2 ? h : h - 0.07], [xe, b, k % 2 ? h - 0.07 : h], 0.011, t, 0.9); } } }
    g.bar([xe, at(-1, 0), 0.1], [xe, at(1, 0), 0.1], 0.03, c, 0.9);

    // the funnel the CORAL slides down, behind the mast
    if (L.fun) {
      const [kind, col, art] = L.fun, clear = kind === "clear", p = clear ? cl : g, q = clear ? K.white : col, W = Math.max(0.24, Math.min(0.33, w + 0.09)), xb = xe - 0.05;
      if (kind === "big") {                                // tall opaque cheeks out over the back
        for (const s of [-1, 1]) {
          const y = y0 + s * (w + 0.03);
          g.plate([[xb, 0.52], [xb, h], [-F - 0.05, h - 0.04], [-F - 0.05, h - 0.2]].reverse(), y, 0.008, q, 0.35);
          g.plate([[xb, 0.16], [xb, 0.5], [-0.27, 0.62], [-0.3, 0.16]].reverse(), y, 0.008, q, 0.35);
          if (art) for (let k = 0; k < (fine ? 7 : 4); k++) { const a = xb - 0.03 - k * 0.032, z = 0.6 + k * 0.02, e = 0.05 + R() * 0.1; g.box(a - 0.02, a, y + s * 0.005 - 0.001, y + s * 0.005 + 0.001, z, Math.min(h - 0.05, z + e), art, 0.2); }
        }
        sheet(g, [xb, -w, 0.52], [xb, w, 0.52], [-F - 0.05, w, h - 0.2], [-F - 0.05, -w, h - 0.2], q);
      } else if (kind === "board") {                       // one curved board over the back
        const a = [[-0.33, 0.17], [-0.36, 0.45], [-0.32, 0.7], [-0.2, 0.88], [xb, 0.94]];
        for (let k = 0; k < 4; k++) sheet(g, [a[k][0], -0.2, a[k][1]], [a[k][0], 0.2, a[k][1]], [a[k + 1][0], 0.2, a[k + 1][1]], [a[k + 1][0], -0.2, a[k + 1][1]], q);
        for (let k = 0; k < 4; k++) g.box(-0.366 + k * 0.004, -0.362 + k * 0.004, -0.1 + k * 0.05, -0.07 + k * 0.05, 0.3, 0.4 + (k % 2) * 0.05, K.dark, 0.2);
      } else {                                             // a chute between two cheeks, open at the back
        const z0 = 0.5, z1 = Math.min(h, 0.92), xo = -F - 0.03;
        sheet(p, [xb, -W * 0.7, z0], [xb, W * 0.7, z0], [xo, W, z1 - 0.1], [xo, -W, z1 - 0.1], q);
        for (const s of [-1, 1]) { sheet(p, [xb, s * W * 0.7, z0], [xo, s * W, z1 - 0.1], [xo, s * W, z1 + 0.03], [xb, s * W * 0.8, z1 - 0.12], q); g.bar([xo, s * W, z1 - 0.1], [xb, s * W * 0.7, z0], 0.012, clear ? K.alu : q, 0.7); g.bar([-0.27, s * W * 0.9, 0.12], [-0.27, s * W * 0.9, z1 - 0.2], 0.022, K.alu, 1); }
        g.bar([xo, -W, z1 - 0.1], [xo, W, z1 - 0.1], 0.014, clear ? K.alu : q, 0.7);
      }
    }
    if (L.post) {                                          // a second, short post with a wheeled jaw on it
      g.bar([-0.02, -0.17, 0.1], [-0.02, -0.17, 0.62], 0.055, c, 0.9);
      for (const s of [-1, 1]) for (const k of [0, 1, 2]) { const x = -0.02 + s * (0.05 + k * 0.035), z = 0.64 + k * 0.085; g.tube([x, -0.2, z], [x, -0.14, z], 0.04, wseg, L.post, 0.1); if (k) g.bar([x - s * 0.035, -0.17, z - 0.085], [x, -0.17, z], 0.03, K.grey, 0.8); }
    }
    // the stage inside the mast, then the head on its carriage
    const e = xe + 0.012, i = L.one ? 0.028 : wt - 0.04;
    for (const s of [-1, 1]) { st.bar([e, y0 + s * i, 0.13], [e, y0 + s * i, h - 0.02], 0.03, t, 0.9, 0.022); if (L.truss) lattice(st, e, y0 + s * i, 0.16, h - 0.05, 0.02, t); }
    st.bar([e, y0 - i, h - 0.03], [e, y0 + i, h - 0.03], 0.025, t, 0.9); st.bar([e, y0 - i, 0.15], [e, y0 + i, 0.15], 0.025, t, 0.9);
    const hx = xe + 0.03;
    if (!L.one) hd.box(hx - 0.005, hx + 0.012, -Math.max(0.1, i), Math.max(0.1, i), -0.1, 0.08, K.dark, 0.5);
    if (L.head === "arm") {                                // a long arm from the top of the carriage down to the head
      hd.box(xe - 0.03, xe + 0.05, y0 - 0.05, y0 + 0.05, 0.4, 0.54, K.dark, 0.5);
      hd.bar([xe + 0.01, y0 - 0.02, 0.5], [0.13, 0.06, 0.06], 0.075, L.hc, 0.4, 0.04); hd.tube([xe + 0.01, y0 - 0.06, 0.5], [xe + 0.01, y0 + 0.05, 0.5], 0.05, seg, L.hc, 0.5);
      tube(hd, 0.05);
    } else (L.head === "claw" ? claw : tube)(hd, hx + 0.01);
    if (L.one && L.head !== "arm") hd.bar([hx, y0, 0], [hx + 0.02, 0, 0], 0.05, L.hc, 0.7);
  } else if (L.k === "arm") {
    // a turntable of plates at the back; the arm itself is a box beam of length 1 along x, stretched to the height asked
    for (const s of [-1, 1]) { g.plate([[-0.32, 0.13], [0.06, 0.13], [-0.1, 0.4], [-0.22, 0.42]], s * 0.17, 0.012, K.dark, 0.5); g.tube([-0.17, s * 0.176, 0.34], [-0.17, s * 0.2, 0.34], 0.085, fine ? 18 : 10, L.led ? L.c : K.grey, 0.8); if (L.led) g.bar([-0.08, s * 0.18, 0.16], [-0.12, s * 0.18, 0.38], 0.016, glow(L.led), 0); }
    for (const s of [-1, 1]) for (const z of [-0.045, 0.045]) st.bar([0, s * 0.1, z], [1, s * 0.1, z], L.truss ? 0.022 : 0.034, c, 0.7);
    for (let k = 0; k < 9; k++) { const a = k / 9, b = (k + 1) / 9, q = k % 2 ? 1 : -1; for (const s of [-1, 1]) st.bar([a, s * 0.1, -0.045 * q], [b, s * 0.1, 0.045 * q], 0.012, L.truss ? c : t, 0.7); st.bar([a, -0.1 * q, 0.045], [b, 0.1 * q, 0.045], 0.012, L.truss ? c : t, 0.7); }
    if (!L.truss) st.box(0.02, 0.6, -0.085, 0.085, -0.04, 0.05, t, 0.4);
    tube(hd, -0.04);
  } else if (L.k === "tower") {
    if (L.box) for (const s of [-1, 1]) { g.plate([[-0.02, 0.12], [0.27, 0.12], [0.27, h], [-0.02, h]], s * w, 0.012, c, 0.35); for (let k = 0; k < 6; k++) g.tube([0.03 + (k % 2) * 0.17, s * (w + 0.007), 0.2 + (k >> 1) * 0.18], [0.03 + (k % 2) * 0.17, s * (w + 0.012), 0.2 + (k >> 1) * 0.18], 0.028, seg, K.dark, 0.3); }
    else for (const s of [-1, 1]) for (const x of [0.02, 0.16]) g.bar([x, s * w, 0.1], [x + 0.02, s * w, h - 0.08], 0.03, c, 1);
    g.box(0.0, 0.2, -w + 0.02, w - 0.02, 0.12, h * 0.55, K.dark, 0.4);
    for (const [x, z] of [[0.24, h - 0.05], [0.08, h - 0.02], [0.24, h - 0.2]]) g.row(x, 0, z, w + 0.06, 0.042, L.box ? 5 : 3, 0.05, wseg, L.wc, K.alu, 0.1);
    if (!L.box) { g.row(0.18, 0, 0.3, 0.1, 0.036, 3, 0.03, wseg, L.hc, K.alu, 0.1); for (const s of [-1, 1]) g.bar([0.06, s * 0.1, h - 0.05], [0.22, s * 0.15, h + 0.12], 0.016, c, 1); }
  } else if (L.k === "tray") {
    const zf = h - 0.1, xf = 0.36, xr = -0.3, W = 0.28, p = L.box ? g : cl, q = L.box ? c : K.white, post = L.box ? K.dark : K.alu;
    for (const s of [-1, 1]) { for (const x of [-0.24, 0.2]) g.bar([x, s * W, 0.1], [x, s * W, zf], 0.026, post, 1); sheet(p, [xr, s * W, h + 0.04], [xf, s * W, zf - 0.06], [xf, s * W, zf + 0.06], [xr, s * W, h + 0.18], q); g.bar([xr, s * W, h + 0.04], [xf, s * W, zf - 0.06], 0.016, post, 1); if (L.box) g.plate([[-0.25, 0.2], [0.1, 0.2], [0.22, zf - 0.08], [-0.25, h]], s * (W + 0.01), 0.008, c, 0.4); }
    sheet(p, [xr, -W, h + 0.04], [xr, W, h + 0.04], [xf, W, zf - 0.06], [xf, -W, zf - 0.06], q);
    g.row(xf + 0.01, 0, zf + 0.0, W + 0.02, 0.045, 8, 0.045, wseg, [L.wc, K.tyre], K.alu, 0.1);
    for (const x of [xr, 0.2]) g.bar([x, -W, x < 0 ? h + 0.04 : zf - 0.02], [x, W, x < 0 ? h + 0.04 : zf - 0.02], 0.02, post, 1);
  } else {                                                 // ramp: plywood cheeks and a curved slide down to the front
    for (const s of [-1, 1]) g.plate([[-0.28, 0.14], [0.02, 0.14], [0.02, h], [-0.28, h]], s * 0.26, 0.014, c, 0.15);
    const a = [[-0.3, h], [-0.16, h - 0.1], [0, h - 0.26], [0.2, h - 0.38], [0.34, h - 0.42]];
    for (let k = 0; k < 4; k++) sheet(g, [a[k][0], -0.25, a[k][1]], [a[k][0], 0.25, a[k][1]], [a[k + 1][0], 0.25, a[k + 1][1]], [a[k + 1][0], -0.25, a[k + 1][1]], c.map((v) => v * 0.8));
    for (const s of [-1, 1]) g.bar([0.28, s * 0.22, 0.1], [0.28, s * 0.22, h - 0.42], 0.03, K.alu, 1);
    for (const z of [0.3, 0.4, 0.5]) g.box(0.0, 0.026, -0.24, 0.24, z, z + 0.025, lin("#2f6be0"), 0.2);
  }

  // ---- shadows from a few plain boxes, as the 2026 machines
  const shown = g.count;
  g.box(-H + 0.03, H - 0.03, -H + 0.03, H - 0.03, 0.08, 0.16, K.core);
  if (L.k === "elev") for (const y of ys) g.box(xe - 0.04, xe + 0.04, y - 0.025, y + 0.025, 0.16, h, K.core);
  else if (L.k !== "arm") g.box(-0.2, 0.25, -0.2, 0.2, 0.3, h, K.core);
  const geo = g.geometry(); geo.setDrawRange(0, shown);
  const mesh = (ge) => { const m = new THREE.Mesh(ge, mats.solid); m.castShadow = m.receiveShadow = shadows; m.customDepthMaterial = mats.shadow; m.renderOrder = -0.5; group.add(m); return m; };
  const body = mesh(geo), meshes = [body];
  body.onBeforeShadow = () => geo.setDrawRange(shown, Infinity); body.onAfterShadow = () => geo.setDrawRange(0, shown);
  if (cl.count) { const m = new THREE.Mesh(cl.geometry(), mats.clear()); m.renderOrder = 3; group.add(m); }
  if (L.name) {
    const y = L.one ? y0 + 0.05 + 0.039 : y0 + w + 0.039, z = h * 0.6, q = { x: xe - 0.005, z, w: 0.1, h: h * 0.68 };
    group.add(nameMesh(L.name, L.nc, mats, L.one ? [{ ...q, y, nx: 0, ny: 1 }] : [{ ...q, y, nx: 0, ny: 1 }, { ...q, y: -y, nx: 0, ny: -1 }], true));
  }
  if (!moving) return { group, body, meshes, lift() {} };
  const stage = mesh(st.geometry()), head = mesh(hd.geometry());
  meshes.push(stage, head);
  return { group, body, meshes, lift(z) {
    const up = Math.min(HEAD_REACH, Math.max(0, z - HEAD_LOW));
    if (L.k === "elev") { stage.position.z = Math.max(0, up / HEAD_REACH) * ELEVATOR_TRAVEL; head.position.z = HEAD_LOW + up; return; }
    // the arm: pivot at (-0.17, 0.34); laid forward and up a little when down, turned up and drawn out when scoring
    const u = Math.min(1, up / 0.5), hx = 0.24 - 0.08 * u, hz = (HEAD_LOW + 0.2) * (1 - u) + (HEAD_LOW + up) * u, dx = hx + 0.17, dz = hz - 0.34, l = Math.hypot(dx, dz);
    stage.position.set(-0.17, 0, 0.34); stage.rotation.y = -Math.atan2(dz, dx); stage.scale.x = l; head.position.set(hx, 0, hz);
  } };
}
