// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// Simple ball physics for the fuel on the field (SIMULATED, not measured: the software does not track balls).
//
// Run once for the whole match inside simulate() (in a worker, sim-worker.js), on a fixed timestep (SUB steps per video
// frame), never during playback. Each ball keeps a list of keyframes [frame, x, y, z] written at every video frame while
// it moves; the view interpolates between them. So the ball state at time t is the same however the timeline gets there
// (play, jump, scrub back).
//
// What it does: gravity, bounces on the carpet and the bumps with energy loss, rolling with resistance until the ball
// rests (sleeps), the slope of the bump ramps, collisions with the perimeter, hub bodies, funnels and nets, trench
// posts and arms, tower uprights and depot barriers, kinematic robots (bumper box up to the robot's height: the robot
// follows its measured track; a ball takes the bumper's velocity at the contact point, turn rate included, and never
// moves the robot), and a cheap ball-to-ball separation with an equal-mass bounce.
// The constants are estimates for a 5.91 in foam ball on carpet. E_FLOOR, GRIP_FLOOR and the sideways spread out of a hub
// (OUT_SPREAD) follow five balls read off one broadcast by eye (2026onnob_sf7m1, behind the red hub), fitted with gravity
// through that camera: rough numbers, not a calibration. The others were chosen to look right.

export const PHYS = {
  SUB: 4,              // steps per video frame: 30 fps x 4 = 120 Hz
  E_FLOOR: 0.7,        // bounce on the carpet: share of vertical speed kept (0.47 to 1.0 in the video, 0.7 where clearest)
  GRIP_FLOOR: 0.62,    // share of horizontal speed kept at the first bounce on the carpet, which sets the ball spinning
  KEEP_FLOOR: 0.9,     // and at the ones after it, when it already rolls along (est.)
  MIN_BOUNCE: 0.35,    // m/s: slower vertical impacts do not bounce, the ball just rolls
  ROLL_DECEL: 0.35,    // m/s^2 rolling resistance of foam on carpet (the video: 0.15 to 0.6, the same from 0.3 to 2 m/s)
  ROLL_DAMP: 0,        // 1/s speed-proportional loss while rolling (none seen in the video)
  E_WALL: 0.5,         // guardrails, alliance walls (est.)
  E_FIELD: 0.4,        // hub body and funnel, trench, tower, depot barrier (est.)
  E_NET: 0.1,          // hub net (est.)
  E_BUMPER: 0.3,       // robot bumpers (est.)
  E_BALL: 0.5,         // ball on ball (est.)
  SLEEP_V: 0.06,       // m/s: a rolling ball slower than this on flat carpet comes to rest
  SLOP: 0.003,         // m: ball-on-ball overlap ignored when the balls are not closing in
  VMAX: 9,             // m/s cap on any ball
  ROBOT_VMAX: 6,       // m/s cap on the robot speed passed to a ball (measured tracks can jump)
  ROBOT_WMAX: 8,       // rad/s cap on the robot turn rate passed to a ball
};

const IN = 0.0254;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

// static colliders from the field model (same numbers as field.js)
function colliders(geo, R) {
  const { L, W } = geo;
  const boxes = [];
  const box = (x0, x1, y0, y1, z0, z1, e = PHYS.E_FIELD) =>
    boxes.push({ x0: Math.min(x0, x1), x1: Math.max(x0, x1), y0: Math.min(y0, y1), y1: Math.max(y0, y1), z0, z1, e });
  // trenches: base along the bump edge, the post, the arm across the lane (22.25 in clear underneath)
  const TR_CLR = 22.25 * IN, ARM_W = 5.8 * IN, ARM_D = 4 * IN, POST_W = 12 * IN, LANE = 50.34 * IN;
  for (const e of geo.field.elements.filter((q) => q.kind === "trench")) {
    const xs = e.poly.map((p) => p[0]), ys = e.poly.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), xc = (x0 + x1) / 2;
    const far = Math.min(...ys) < 0.1, gy = far ? 0 : W, dir = far ? 1 : -1;
    const yA = gy + dir * LANE, yB = gy + dir * (LANE + POST_W);
    box(x0, x1, yA, yB, 0, 6.5 * IN);
    box(xc - 5 * IN, xc + 5 * IN, yA, yB, 0, TR_CLR + ARM_D);
    box(xc - ARM_W / 2, xc + ARM_W / 2, gy, yA, TR_CLR, TR_CLR + ARM_D);
    box(xc - 2 * IN, xc + 2 * IN, gy, gy + dir * 2.5 * IN, 0, TR_CLR);
  }
  // tower uprights
  for (const a of ["blue", "red"]) for (const k of ["near", "far"]) {
    const [ux, uy] = geo.field.tower_uprights[a][k];
    box(ux - 1.75 * IN, ux + 1.75 * IN, uy - 0.75 * IN, uy + 0.75 * IN, 0, 72.1 * IN);
  }
  // depot barriers (1.125 in high: a fast ball hops over them)
  for (const a of ["blue", "red"]) {
    const b = geo.depotBox[a], h = 1.125 * IN, t = 3 * IN, inner = a === "blue" ? b.x1 : b.x0, o = a === "blue" ? -1 : 1;
    box(b.x0, b.x1, b.y0, b.y0 + t, 0, h);
    box(b.x0, b.x1, b.y1 - t, b.y1, 0, h);
    box(inner, inner + o * t, b.y0, b.y1, 0, h);
  }
  // hubs: body (47 in square up to the roof, 57 in), hexagonal funnel up to the 72 in opening (treated as a cylinder
  // through its corners), the net 10.26 in behind the neutral-zone face from 65 to 120.36 in, 58.41 in wide
  const hubs = ["red", "blue"].map((al) => {
    const [hx, hy] = geo.hub[al], sg = geo.toNeutral[al];
    return { al, hx, hy, H: (47 * IN) / 2, roof: 57 * IN, top: 72 * IN, rf: (41.93 * IN) / Math.sqrt(3),
      netX: hx + sg * ((47 * IN) / 2 + 10.26 * IN), netW: (58.41 * IN) / 2, net0: 65 * IN, net1: 120.36 * IN };
  });
  return { boxes, hubs, L, W, R };
}

// ---- the floor's memory
// Everything the time steps touch lies in flat typed arrays, one record per ball, found by the ball's id:
//   F  8 numbers a ball: x, y, z, vx, vy, vz, part (share of the frame its first step covers), time of its last keyframe
//   Q  8 whole numbers: cell, next and previous ball in that cell, flags (AWAKE | TOUCHED | LAUNCHED), bounces,
//      the robot that touched it last and when, the frame it was last put back inside a wall
//   A, T, V  lists of ball ids: awake (moving), touched since the last keyframe, moved in the step just made
//   LF, LI   log of new keyframes, [frame, x, y, z] and the ball's id, handed to the balls when somebody reads them
//   head, tail  first and last ball of each grid cell (in the order they came in: it decides who bounces first)
//   KIND, BOX, ROB  what a ball in that cell can meet: 1 = a bump ramp; one bit a box or hub; one bit a robot (each frame)
//   RB 32 numbers a robot, C counters, X the first places where a ball was lifted out of the carpet
// Most cells are open carpet, so most balls skip bumps, robots and field pieces with three look-ups.
const FS = 8, X_ = 0, Y_ = 1, Z_ = 2, VX = 3, VY = 4, VZ = 5, PART = 6, LAST = 7;
const QS = 8, CEL = 0, NXT = 1, PRV = 2, FLG = 3, BNC = 4, BY = 5, BYF = 6, CLF = 7;
const AWAKE = 1, TOUCHED = 2, LAUNCHED = 4;
const NA = 0, NT = 1, NV = 2, NL = 3, SHOVES = 4, BOUNCED = 5, BOUNCES = 6, CWALL = 7, CFLOOR = 8, HITS = 9, MOST = 10, NX = 11;
const RS = 32, NEVER = -1e9, CELL = 0.2;

// Math.hypot of two numbers, as Chrome works it out (to the last digit), without the slow call
const hyp = (a, b) => {
  a = Math.abs(a); b = Math.abs(b);
  const m = a > b ? a : b;
  if (m === 0) return 0;
  a /= m; b /= m;
  return Math.sqrt(a * a + b * b) * m;
};

// The time steps of one frame on that memory. K: the fixed numbers and field pieces
function floorCore(M, K) {
  const { R, L, W, hw, dtFull, GX, GY, bumps, nBump, boxes, nBox, hubs, H, rf, ROOF, TOP, net0, net1, netW, BUMP_H, BUMP_RUN } = K;
  const { SUB, E_FLOOR, GRIP_FLOOR, KEEP_FLOOR, MIN_BOUNCE, ROLL_DECEL, E_WALL, E_FIELD, E_NET, E_BUMPER, E_BALL, SLEEP_V, SLOP, VMAX } = PHYS;
  const G = 9.81, R2 = 4 * R * R, V2 = VMAX * VMAX * 0.999, HB = nBox;
  const { F, Q, A, T, V, LF, LI, head, tail, KIND, BOX, ROB, RB, C, X } = M;
  let curF = 0;

  const edge = (g, n) => (g < 0 ? 0 : g > n ? n : g);
  const cellOf = (x, y) => edge(((x + 2) / CELL) | 0, GX - 1) + GX * edge(((y + 2) / CELL) | 0, GY - 1);
  const ground = (x, y) => {
    let z = 0;
    for (let k = 0; k < nBump; k += 4) {
      if (x <= bumps[k] || x >= bumps[k + 1] || y <= bumps[k + 2] || y >= bumps[k + 3]) continue;
      const a = x - bumps[k], b = bumps[k + 1] - x, d = (a < b ? a : b) / BUMP_RUN, h = BUMP_H * (d < 1 ? d : 1);
      if (h > z) z = h;
    }
    return z;
  };
  const put = (q, c) => {
    const o = Q[q + CEL], n = Q[q + NXT], p = Q[q + PRV], i = q / QS;
    if (p >= 0) Q[p * QS + NXT] = n; else head[o] = n;
    if (n >= 0) Q[n * QS + PRV] = p; else tail[o] = p;
    const t = tail[c];
    Q[q + CEL] = c; Q[q + NXT] = -1; Q[q + PRV] = t; tail[c] = i;
    if (t >= 0) Q[t * QS + NXT] = i; else head[c] = i;
  };
  const log = (i, f) => {
    const n = C[NL]++, p = i * FS, l = n * 4;
    LI[n] = i; LF[l] = f; LF[l + 1] = F[p]; LF[l + 2] = F[p + Y_]; LF[l + 3] = F[p + Z_]; F[p + LAST] = f;
  };
  const wake = (i) => {
    const q = i * QS, g = Q[q + FLG];
    A[C[NA]++] = i;
    if (!(g & TOUCHED)) T[C[NT]++] = i;
    Q[q + FLG] = g | AWAKE | TOUCHED;
    if (F[i * FS + LAST] < curF) log(i, curF);
  };
  // relative normal velocity against a surface moving at (ux, uy)
  const bounceN = (p, nx, ny, nz, e, ux, uy) => {
    const vn = (F[p + VX] - ux) * nx + (F[p + VY] - uy) * ny + F[p + VZ] * nz;
    if (vn < 0) { const j = (1 + e) * vn; F[p + VX] -= j * nx; F[p + VY] -= j * ny; F[p + VZ] -= j * nz; }
  };
  // a ball whose centre got past a wall (a robot track hugging or crossing the wall pushed it there): counted once per
  // ball and frame, then put back inside
  const past = (q) => { if (Q[q + CLF] !== curF) { Q[q + CLF] = curF; C[CWALL]++; } };
  function statics(p, q) {
    // perimeter: guardrails and alliance walls (treated as tall enough to keep every ball in)
    let x = F[p], y = F[p + Y_], z = F[p + Z_];
    if (x < R) { if (x < 0) past(q); F[p] = x = R; if (F[p + VX] < 0) F[p + VX] = -F[p + VX] * E_WALL; }
    else if (x > L - R) { if (x > L) past(q); F[p] = x = L - R; if (F[p + VX] > 0) F[p + VX] = -F[p + VX] * E_WALL; }
    if (y < R) { if (y < 0) past(q); F[p + Y_] = y = R; if (F[p + VY] < 0) F[p + VY] = -F[p + VY] * E_WALL; }
    else if (y > W - R) { if (y > W) past(q); F[p + Y_] = y = W - R; if (F[p + VY] > 0) F[p + VY] = -F[p + VY] * E_WALL; }
    let m = BOX[cellOf(x, y)];
    // boxes: sphere against box, pushed out along the closest point's normal
    for (let k = 0; m !== 0 && k < nBox; k++) {
      if (!(m & (1 << k))) continue;
      const o = k * 7, x0 = boxes[o], x1 = boxes[o + 1], y0 = boxes[o + 2], y1 = boxes[o + 3], z0 = boxes[o + 4], z1 = boxes[o + 5];
      if (x < x0 - R || x > x1 + R || y < y0 - R || y > y1 + R || z < z0 - R || z > z1 + R) continue;
      const cx = x < x0 ? x0 : x > x1 ? x1 : x, cy = y < y0 ? y0 : y > y1 ? y1 : y, cz = z < z0 ? z0 : z > z1 ? z1 : z;
      let dx = x - cx, dy = y - cy, dz = z - cz;
      const d = Math.hypot(dx, dy, dz);
      if (d >= R) continue;
      if (d < 1e-9) {
        // centre inside: out through the nearest face
        let b = x - x0, s = 0;
        if (x1 - x < b) { b = x1 - x; s = 1; }
        if (y - y0 < b) { b = y - y0; s = 2; }
        if (y1 - y < b) { b = y1 - y; s = 3; }
        if (z0 > 0.001 && z - z0 < b) { b = z - z0; s = 4; }
        if (z1 - z < b) { b = z1 - z; s = 5; }
        dx = s === 0 ? -1 : s === 1 ? 1 : 0; dy = s === 2 ? -1 : s === 3 ? 1 : 0; dz = s === 4 ? -1 : s === 5 ? 1 : 0;
        x += dx * (b + R); y += dy * (b + R); z += dz * (b + R);
      } else {
        dx /= d; dy /= d; dz /= d;
        x = cx + dx * R; y = cy + dy * R; z = cz + dz * R;
      }
      F[p] = x; F[p + Y_] = y; F[p + Z_] = z;
      bounceN(p, dx, dy, dz, boxes[o + 6], 0, 0);
      m = BOX[cellOf(x, y)];                                       // it may stand in another cell now
    }
    // hubs: body and funnel push sideways (so nothing rests on a hub or hangs in its funnel); the net
    for (let k = 0; m >> HB !== 0 && k < 2; k++) {
      if (!(m & (1 << (HB + k)))) continue;
      const hx = hubs[k * 3], hy = hubs[k * 3 + 1], netX = hubs[k * 3 + 2], dx = x - hx, dy = y - hy;
      if (Math.abs(dx) > 1.2 || Math.abs(dy) > 1.2) continue;
      if (z - R < ROOF) {
        const px = H + R - Math.abs(dx), py = H + R - Math.abs(dy);
        if (px > 0 && py > 0) {
          if (px < py) { const s = dx < 0 ? -1 : 1; F[p] = x = hx + s * (H + R); if (F[p + VX] * s < 0) F[p + VX] = -F[p + VX] * E_FIELD; }
          else { const s = dy < 0 ? -1 : 1; F[p + Y_] = y = hy + s * (H + R); if (F[p + VY] * s < 0) F[p + VY] = -F[p + VY] * E_FIELD; }
        }
      } else if (z - R < TOP) {
        const r = hyp(dx, dy);
        if (r < rf + R) {
          const nx = r > 1e-6 ? dx / r : 1, ny = r > 1e-6 ? dy / r : 0;
          F[p] = x = hx + nx * (rf + R); F[p + Y_] = y = hy + ny * (rf + R);
          bounceN(p, nx, ny, 0, E_FIELD, 0, 0);
        }
      }
      if (Math.abs(y - hy) < netW && z > net0 && z < net1 && Math.abs(x - netX) < R) {
        const s = F[p + VX] > 0 ? -1 : 1;
        F[p] = x = netX + s * R;
        bounceN(p, s, 0, 0, E_NET, 0, 0);
      }
    }
  }
  // robots: kinematic boxes (bumper square, up to the robot's height) following the measured tracks. r: the robot, k: the step
  function robotHit(p, r, k) {
    const s0 = r + 12 + k * 4, X0 = RB[s0], Y0 = RB[s0 + 1], ex = F[p] - X0, ey = F[p + Y_] - Y0;
    if (ex > 0.75 || ex < -0.75 || ey > 0.75 || ey < -0.75 || F[p + Z_] - R > RB[r + 7]) return false;
    const c = RB[s0 + 2], s = RB[s0 + 3], lx = ex * c + ey * s, ly = -ex * s + ey * c, ax = Math.abs(lx), ay = Math.abs(ly);
    if (ax > hw + R || ay > hw + R) return false;
    const qx = lx < -hw ? -hw : lx > hw ? hw : lx, qy = ly < -hw ? -hw : ly > hw ? hw : ly;
    let nlx = lx - qx, nly = ly - qy, px, py;
    const d = hyp(nlx, nly);
    if (d >= R) return false;
    if (d < 1e-9) {
      // inside the footprint (the robot drove onto it): out through the nearest side
      if (hw - ax < hw - ay) { nlx = lx < 0 ? -1 : 1; nly = 0; px = nlx * (hw + R); py = ly; }
      else { nly = ly < 0 ? -1 : 1; nlx = 0; px = lx; py = nly * (hw + R); }
    } else { nlx /= d; nly /= d; px = qx + nlx * R; py = qy + nly * R; }
    F[p] = X0 + px * c - py * s; F[p + Y_] = Y0 + px * s + py * c;
    const nx = nlx * c - nly * s, ny = nlx * s + nly * c;
    // the bumper's velocity at the contact point: robot velocity plus turn rate x lever arm
    const bx = qx * c - qy * s, by = qx * s + qy * c, ux = RB[r + 4] - RB[r + 6] * by, uy = RB[r + 5] + RB[r + 6] * bx;
    bounceN(p, nx, ny, 0, E_BUMPER, ux, uy);
    // a little of the bumper's sideways motion is passed on (friction)
    const tx = -ny, ty = nx, vt = (F[p + VX] - ux) * tx + (F[p + VY] - uy) * ty;
    F[p + VX] -= 0.3 * vt * tx; F[p + VY] -= 0.3 * vt * ty;
    return true;
  }

  function step(f, nr) {
    curF = f;
    const gr = (v, n) => edge(((v + 2) / CELL) | 0, n - 1);
    for (let j = 0; j < nr; j++) {
      // a ball a robot is about to touch wakes up: only if the swept bumper box gets near it
      const r = j * RS, x0 = RB[r], y0 = RB[r + 1], x1 = RB[r + 2], y1 = RB[r + 3], go = RB[r + 9], zt = RB[r + 7];
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, far = hw * 1.5 + R + go, lim = hw * 1.42 + R + go + 0.02;
      const a0 = Math.max(0, Math.floor((mx - far + 2) / CELL)), a1 = Math.min(GX - 1, Math.floor((mx + far + 2) / CELL));
      const b0 = Math.max(0, Math.floor((my - far + 2) / CELL)), b1 = Math.min(GY - 1, Math.floor((my + far + 2) / CELL));
      for (let gx = a0; gx <= a1; gx++) for (let gy = b0; gy <= b1; gy++)
        for (let i = head[gx + GX * gy]; i >= 0; i = Q[i * QS + NXT]) {
          const p = i * FS;
          if (!(Q[i * QS + FLG] & AWAKE) && F[p + Z_] - R <= zt && hyp(F[p] - x0, F[p + Y_] - y0) < lim) wake(i);
        }
      // the cells it can reach a ball in during this frame
      const c0 = gr((x0 < x1 ? x0 : x1) - 0.751, GX), c1 = gr((x0 > x1 ? x0 : x1) + 0.751, GX);
      const d0 = gr((y0 < y1 ? y0 : y1) - 0.751, GY), d1 = gr((y0 > y1 ? y0 : y1) + 0.751, GY);
      for (let gy = d0; gy <= d1; gy++) for (let c = c0 + GX * gy; c <= c1 + GX * gy; c++) ROB[c] |= 1 << j;
    }
    for (let k = 0; k < SUB; k++) {
      for (let a = 0, n = C[NA]; a < n; a++) {
        const i = A[a], p = i * FS, q = i * QS, dt = F[p + PART] * dtFull;
        let vx = F[p + VX], vy = F[p + VY], vz = F[p + VZ] - G * dt;
        const x = F[p] + vx * dt, y = F[p + Y_] + vy * dt;
        let z = F[p + Z_] + vz * dt, c = cellOf(x, y);
        const bump = KIND[c] !== 0, zg = bump ? R + ground(x, y) : R;
        if (z < zg) {
          if (z < zg - R) { C[CFLOOR]++; if (C[NX] < 40) { const o = 5 * C[NX]++; X[o] = f; X[o + 1] = x; X[o + 2] = y; X[o + 3] = z; X[o + 4] = zg; } }
          z = zg;
          if (vz < -MIN_BOUNCE) {
            const keep = Q[q + BNC] ? KEEP_FLOOR : GRIP_FLOOR;
            vz = -vz * E_FLOOR; vx *= keep; vy *= keep;
            C[BOUNCES]++;
            if (++Q[q + BNC] === 1 && Q[q + FLG] & LAUNCHED) C[BOUNCED]++;
          } else vz = 0;
        }
        if (z <= zg + 1e-4 && vz === 0) {
          // rolling: down the bump ramps, against the carpet's resistance
          if (bump) {
            vx -= (5 / 7) * G * ((ground(x + 0.02, y) - ground(x - 0.02, y)) / 0.04) * dt;
            vy -= (5 / 7) * G * ((ground(x, y + 0.02) - ground(x, y - 0.02)) / 0.04) * dt;
          }
          const v = hyp(vx, vy), dec = ROLL_DECEL * dt;
          if (v <= dec) { vx = 0; vy = 0; } else { const s = 1 - dec / v; vx *= s; vy *= s; }
        }
        F[p] = x; F[p + Y_] = y; F[p + Z_] = z; F[p + VX] = vx; F[p + VY] = vy; F[p + VZ] = vz;
        let near = BOX[c];
        for (let m = ROB[c], j = 0; m !== 0 && j < nr; j++) {
          if (!(m & (1 << j)) || !robotHit(p, j * RS, k)) continue;
          const slot = RB[j * RS + 8];
          if (Q[q + BY] !== slot || f - Q[q + BYF] > 15) C[SHOVES]++;
          Q[q + BY] = slot; Q[q + BYF] = f;
          c = cellOf(F[p], F[p + Y_]); m = ROB[c]; near = -1;
        }
        if (near !== 0) { statics(p, q); c = cellOf(F[p], F[p + Y_]); }
        // a push may have moved it over a bump ramp: keep it on top of the carpet
        if (near !== 0 || bump) {
          const g = KIND[c] !== 0 ? R + ground(F[p], F[p + Y_]) : R;
          if (F[p + Z_] < g) { F[p + Z_] = g; if (F[p + VZ] < 0) F[p + VZ] = 0; }
        }
        vx = F[p + VX]; vy = F[p + VY]; vz = F[p + VZ];
        if (vx * vx + vy * vy + vz * vz > V2) {
          const v = Math.hypot(vx, vy, vz);
          if (v > VMAX) { const s = VMAX / v; F[p + VX] = vx * s; F[p + VY] = vy * s; F[p + VZ] = vz * s; }
        }
        if (c !== Q[q + CEL]) put(q, c);
      }
      // ball on ball: separate overlapping pairs, equal-mass bounce; a touched resting ball wakes up
      for (let a = 0, n = C[NA]; a < n; a++) {
        const i = A[a], p = i * FS, q = i * QS;
        let x = F[p], y = F[p + Y_], z = F[p + Z_];
        const gx0 = edge(((x - 2 * R + 2) / CELL) | 0, GX - 1), gx1 = edge(((x + 2 * R + 2) / CELL) | 0, GX - 1);
        const gy0 = edge(((y - 2 * R + 2) / CELL) | 0, GY - 1), gy1 = edge(((y + 2 * R + 2) / CELL) | 0, GY - 1);
        for (let gx = gx0; gx <= gx1; gx++) for (let gy = gy0; gy <= gy1; gy++) {
          for (let o = head[gx + GX * gy], next; o >= 0; o = next) {
            const s = o * FS, t = o * QS;
            next = Q[t + NXT];
            if (next === i) next = Q[q + NXT];                     // (this ball may change cells below; it never meets itself)
            let dx = F[s] - x, dy = F[s + Y_] - y, dz = F[s + Z_] - z;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= R2 || o === i || (o < i && Q[t + FLG] & AWAKE)) continue;
            const d = Math.sqrt(d2) || 1e-6;
            dx /= d; dy /= d; dz /= d;
            const pen = 2 * R - d;
            if (pen < SLOP && (F[p + VX] - F[s + VX]) * dx + (F[p + VY] - F[s + VY]) * dy + (F[p + VZ] - F[s + VZ]) * dz < 0.02) continue;
            if (!(Q[t + FLG] & AWAKE)) { wake(o); C[HITS]++; }
            F[p] -= dx * pen / 2; F[p + Y_] -= dy * pen / 2; F[p + Z_] = Math.max(R + ground(F[p], F[p + Y_]), F[p + Z_] - dz * pen / 2);
            F[s] += dx * pen / 2; F[s + Y_] += dy * pen / 2; F[s + Z_] = Math.max(R + ground(F[s], F[s + Y_]), F[s + Z_] + dz * pen / 2);
            const rel = (F[p + VX] - F[s + VX]) * dx + (F[p + VY] - F[s + VY]) * dy + (F[p + VZ] - F[s + VZ]) * dz;
            if (rel > 0) {
              const j = ((1 + E_BALL) / 2) * rel;
              F[p + VX] -= j * dx; F[p + VY] -= j * dy; F[p + VZ] -= j * dz;
              F[s + VX] += j * dx; F[s + VY] += j * dy; F[s + VZ] += j * dz;
            }
            settle(p, q); settle(s, t);
            x = F[p]; y = F[p + Y_]; z = F[p + Z_];
          }
        }
      }
    }
    if (C[NA] > C[MOST]) C[MOST] = C[NA];
    for (let j = 0; j < nr; j++) {                                 // the robots' cells are empty again
      const r = j * RS, x0 = RB[r], y0 = RB[r + 1], x1 = RB[r + 2], y1 = RB[r + 3];
      const c0 = gr((x0 < x1 ? x0 : x1) - 0.751, GX), c1 = gr((x0 > x1 ? x0 : x1) + 0.751, GX);
      const d0 = gr((y0 < y1 ? y0 : y1) - 0.751, GY), d1 = gr((y0 > y1 ? y0 : y1) + 0.751, GY);
      for (let gy = d0; gy <= d1; gy++) for (let c = c0 + GX * gy; c <= c1 + GX * gy; c++) ROB[c] = 0;
    }
    // keyframe every ball that moved in this frame; rest the slow ones
    const nv = C[NV] = C[NT];
    for (let a = 0; a < nv; a++) { const i = V[a] = T[a]; log(i, f + 1); Q[i * QS + FLG] &= ~TOUCHED; }
    let keep = 0;
    const na = C[NT] = C[NA];
    for (let a = 0; a < na; a++) {
      const i = A[a], p = i * FS, q = i * QS, x = F[p], y = F[p + Y_], bump = KIND[Q[q + CEL]] !== 0;
      T[a] = i; Q[q + FLG] |= TOUCHED;
      F[p + PART] = 1;
      if (F[p + VZ] === 0 && F[p + Z_] <= (bump ? R + ground(x, y) : R) + 1e-4 && hyp(F[p + VX], F[p + VY]) < SLEEP_V && Q[q + BYF] !== f &&
        // flat enough that rolling resistance holds it (true everywhere except on the bump ramps)
        (!bump || (5 / 7) * G * hyp((ground(x + 0.02, y) - ground(x - 0.02, y)) / 0.04, (ground(x, y + 0.02) - ground(x, y - 0.02)) / 0.04) < ROLL_DECEL)) {
        F[p + VX] = 0; F[p + VY] = 0; Q[q + FLG] &= ~AWAKE;
        continue;                                                  // (touched by a bumper in this frame: it stays awake)
      }
      A[keep++] = i;
    }
    C[NA] = keep;
  }
  // after two balls pushed each other apart: out of the field pieces, on top of the carpet, into its cell
  const settle = (p, q) => {
    let c = cellOf(F[p], F[p + Y_]);
    if (BOX[c] !== 0) { statics(p, q); c = cellOf(F[p], F[p + Y_]); }
    const g = KIND[c] !== 0 ? R + ground(F[p], F[p + Y_]) : R;
    if (F[p + Z_] < g) F[p + Z_] = g;
    if (c !== Q[q + CEL]) put(q, c);
  };
  return step;
}

export function createFloor(geo, { R, robotHalf, fps }) {
  const { boxes, hubs, L, W } = colliders(geo, R), SUB = PHYS.SUB;
  const GX = Math.ceil((L + 4) / CELL), GY = Math.ceil((W + 4) / CELL), cells = GX * GY, gz = geo.groundZ;
  if (boxes.length > 28 || hubs.length !== 2 || PHYS.ROLL_DAMP !== 0) throw new Error("physics.js: the floor is made for at most 28 boxes, two hubs and no ROLL_DAMP");
  const take = (T, n) => new T(n), h = hubs[0], LOG = 1 << 16;
  const K = { R, L, W, hw: robotHalf, dtFull: 1 / (fps * SUB), GX, GY, H: h.H, rf: h.rf, ROOF: h.roof, TOP: h.top, net0: h.net0, net1: h.net1, netW: h.netW,
    BUMP_H: geo.BUMP_H, BUMP_RUN: geo.BUMP_RUN, nBump: geo.bumps.length * 4, nBox: boxes.length,
    bumps: take(Float64Array, geo.bumps.length * 4), boxes: take(Float64Array, boxes.length * 7), hubs: take(Float64Array, 6) };
  K.bumps.set(geo.bumps.flatMap((b) => [b.x0, b.x1, b.y0, b.y1]));
  K.boxes.set(boxes.flatMap((b) => [b.x0, b.x1, b.y0, b.y1, b.z0, b.z1, b.e]));
  K.hubs.set(hubs.flatMap((q) => [q.hx, q.hy, q.netX]));
  let cap = 8192;                                                  // (2,000 to 3,000 balls a match, counting each stay on the floor)
  const M = { F: take(Float64Array, cap * FS), Q: take(Int32Array, cap * QS), A: take(Int32Array, cap), T: take(Int32Array, cap), V: take(Int32Array, cap),
    LF: take(Float32Array, LOG * 4), LI: take(Int32Array, LOG), head: take(Int32Array, cells).fill(-1), tail: take(Int32Array, cells).fill(-1),
    KIND: take(Int32Array, cells), BOX: take(Int32Array, cells), ROB: take(Int32Array, cells),
    RB: take(Float64Array, 8 * RS), C: take(Int32Array, 16), X: take(Float64Array, 200) };
  const { C, RB, head, tail, LF, LI } = M;
  // what a ball whose centre is in a cell can meet. The cells at the edge also hold everything beyond them
  const mark = (D, bit, x0, x1, y0, y1) => {
    for (let gx = 0; gx < GX; gx++) for (let gy = 0; gy < GY; gy++) {
      const a = gx === 0 ? -1e9 : gx * CELL - 2, b = gx === GX - 1 ? 1e9 : gx * CELL - 2 + CELL, c = gy === 0 ? -1e9 : gy * CELL - 2, d = gy === GY - 1 ? 1e9 : gy * CELL - 2 + CELL;
      if (b > x0 - 1e-6 && a < x1 + 1e-6 && d > y0 - 1e-6 && c < y1 + 1e-6) D[gx + GX * gy] |= bit;
    }
  };
  for (const b of geo.bumps) mark(M.KIND, 1, b.x0 - 0.03, b.x1 + 0.03, b.y0 - 0.03, b.y1 + 0.03);
  boxes.forEach((b, k) => mark(M.BOX, 1 << k, b.x0 - R, b.x1 + R, b.y0 - R, b.y1 + R));
  hubs.forEach((q, k) => mark(M.BOX, 1 << (boxes.length + k), q.hx - 1.2, q.hx + 1.2, q.hy - 1.2, q.hy + 1.2));
  for (const [x0, x1, y0, y1] of [[-1e9, R, -1e9, 1e9], [L - R, 1e9, -1e9, 1e9], [-1e9, 1e9, -1e9, R], [-1e9, 1e9, W - R, 1e9]]) mark(M.BOX, 1 << 30, x0, x1, y0, y1);
  let inner = floorCore(M, K);

  const lives = [];
  const st = { shoves: 0, bounced: 0, bounces: 0, clampWall: 0, clampFloor: 0, ballHits: 0, keyframes: 0, maxAwake: 0, clampAt: [] };
  let curF = 0;
  // a ball, as sim.js and the view read it; its position and its keyframes come out of the memory above
  class Ball {
    constructor(id, f, extra) { this.id = id; this.t0 = f; this.t1 = Infinity; this.end = 0; this.by = -1; this.keys = new Float32Array(64); this.nk = 0; Object.assign(this, extra); }
    get x() { return M.F[this.id * FS]; }
    get y() { return M.F[this.id * FS + 1]; }
    get z() { return M.F[this.id * FS + 2]; }
    get kf() { if (C[NL]) flush(); return this.nk === this.keys.length ? this.keys : this.keys.subarray(0, this.nk); }
  }
  function flush() {
    for (let k = 0, n = C[NL]; k < n; k++) {
      const b = lives[LI[k]], o = b.nk, l = k * 4;
      if (o === b.keys.length) { const a = new Float32Array(o * 2); a.set(b.keys); b.keys = a; }
      const a = b.keys;
      a[o] = LF[l]; a[o + 1] = LF[l + 1]; a[o + 2] = LF[l + 2]; a[o + 3] = LF[l + 3];
      b.nk = o + 4;
    }
    C[NL] = 0;
  }
  const kf = (i, f) => {
    if (C[NL] === LOG) flush();
    const F = M.F, p = i * FS, n = C[NL]++, l = n * 4;
    LI[n] = i; LF[l] = f; LF[l + 1] = F[p]; LF[l + 2] = F[p + Y_]; LF[l + 3] = F[p + Z_]; F[p + LAST] = f;
  };
  const more = () => {
    cap *= 2;
    for (const [k, n] of [["F", FS], ["Q", QS], ["A", 1], ["T", 1], ["V", 1]]) { const old = M[k].slice(), a = take(old.constructor, cap * n); a.set(old); M[k] = a; }
    inner = floorCore(M, K);
  };
  const cellOf = (x, y) => clamp(Math.floor((x + 2) / CELL), 0, GX - 1) + GX * clamp(Math.floor((y + 2) / CELL), 0, GY - 1);

  // f may lie inside a frame (a flight ends when it ends): the first step then covers only the rest of that frame
  function spawn(f, x, y, z, vx = 0, vy = 0, vz = 0, extra = {}) {
    const i = lives.length;
    if (i === cap) more();
    const b = new Ball(i, f, extra), { F, Q } = M, c = cellOf(x, y), t = tail[c];
    z = z ?? R + gz(x, y);
    lives.push(b);
    F.set([x, y, z, vx, vy, vz, Math.floor(f) + 1 - f, f], i * FS);
    const moves = vx || vy || vz || z > R + gz(x, y) + 1e-3;
    Q.set([c, -1, t, (moves ? AWAKE | TOUCHED : 0) | (extra.launched ? LAUNCHED : 0), 0, -1, NEVER, NEVER], i * QS);
    tail[c] = i;
    if (t >= 0) Q[t * QS + NXT] = i; else head[c] = i;
    kf(i, f);
    if (moves) { M.A[C[NA]++] = i; M.T[C[NT]++] = i; }
    return b;
  }
  // autoscout: this ball now rolls at (vx, vy) along the carpet (sim.js steers it to where the camera saw it)
  function roll(b, vx, vy) {
    const i = b.id, { F, Q } = M;
    F[i * FS + VX] = vx; F[i * FS + VY] = vy;
    if (Q[i * QS + FLG] & AWAKE) return;
    M.A[C[NA]++] = i;
    if (!(Q[i * QS + FLG] & TOUCHED)) M.T[C[NT]++] = i;
    Q[i * QS + FLG] |= AWAKE | TOUCHED;
    if (F[i * FS + LAST] < curF + 1) kf(i, curF + 1);
  }
  const velocity = (b) => [M.F[b.id * FS + VX], M.F[b.id * FS + VY]];
  const shovedAt = (b) => M.Q[b.id * QS + BYF];                    // the last frame a robot's bumper touched it
  const drop = (list, n, i) => { const k = list.subarray(0, C[n]).indexOf(i); if (k >= 0) { list.copyWithin(k, k + 1, C[n]); C[n]--; } };
  function end(b, f, how, by) {
    const i = b.id, q = i * QS, { F, Q } = M, n = Q[q + NXT], p = Q[q + PRV], c = Q[q + CEL];
    b.t1 = f; b.end = how; b.by = by;
    if (p >= 0) Q[p * QS + NXT] = n; else head[c] = n;
    if (n >= 0) Q[n * QS + PRV] = p; else tail[c] = p;
    if (Q[q + FLG] & AWAKE) drop(M.A, NA, i);
    if (Q[q + FLG] & TOUCHED) drop(M.T, NT, i);
    Q[q + CEL] = -1; Q[q + FLG] = 0;
    if (F[i * FS + LAST] < f) kf(i, f);
  }
  const low = (i) => { const F = M.F, p = i * FS, z = F[p + Z_]; return z <= R + 0.01 || z <= R + gz(F[p], F[p + Y_]) + 0.01; };
  const grounded = (b) => low(b.id);
  // balls within r of (x, y) (resting or rolling on the carpet only when onlyGround)
  function near(x, y, r, onlyGround = true) {
    const out = [], Q = M.Q;
    const a0 = Math.max(0, Math.floor((x - r + 2) / CELL)), a1 = Math.min(GX - 1, Math.floor((x + r + 2) / CELL));
    const b0 = Math.max(0, Math.floor((y - r + 2) / CELL)), b1 = Math.min(GY - 1, Math.floor((y + r + 2) / CELL));
    for (let gx = a0; gx <= a1; gx++) for (let gy = b0; gy <= b1; gy++)
      for (let i = head[gx + GX * gy]; i >= 0; i = Q[i * QS + NXT]) {
        const b = lives[i];
        // (a ball that comes down later in this frame is not there yet)
        if (b.t0 <= curF + 1 && (!onlyGround || low(i))) out.push(b);
      }
    return out;
  }
  function nearest(x, y, Rmax) {
    let best = null, bd = Rmax;
    for (const b of near(x, y, Rmax)) { const d = Math.hypot(b.x - x, b.y - y); if (d < bd) { bd = d; best = b; } }
    return best;
  }

  // one video frame: from time f to f + 1. robots: [{ x0, y0, h0, x1, y1, h1, zTop, slot, fresh }] (pose at f and f + 1;
  // fresh: the box has just appeared, see below). Returns the balls that moved, or only those that are at an (x, y) where()
  // says yes to
  function step(f, robots, where = null) {
    curF = f;
    if (C[NL] + 2 * lives.length > LOG) flush();
    robots.forEach((r, j) => {
      let vx = (r.x1 - r.x0) * fps, vy = (r.y1 - r.y0) * fps, w = (r.h1 - r.h0) * fps;
      const v = Math.hypot(vx, vy);
      if (v > PHYS.ROBOT_VMAX) { vx *= PHYS.ROBOT_VMAX / v; vy *= PHYS.ROBOT_VMAX / v; }
      w = clamp(w, -PHYS.ROBOT_WMAX, PHYS.ROBOT_WMAX);
      // a box that has just appeared (the robot is seen again after it was not seen, sim.js): balls under it are pushed
      // out to its edge but given none of its speed in this first step, so they are not flung
      if (r.fresh) { vx = 0; vy = 0; w = 0; }
      const o = j * RS;
      RB[o] = r.x0; RB[o + 1] = r.y0; RB[o + 2] = r.x1; RB[o + 3] = r.y1; RB[o + 4] = vx; RB[o + 5] = vy; RB[o + 6] = w;
      RB[o + 7] = r.zTop; RB[o + 8] = r.slot; RB[o + 9] = Math.hypot(r.x1 - r.x0, r.y1 - r.y0);
      for (let k = 0; k < SUB; k++) {                              // its pose at the end of each step
        const u = (k + 1) / SUB, a = r.h0 + (r.h1 - r.h0) * u, s = o + 12 + k * 4;
        RB[s] = r.x0 + (r.x1 - r.x0) * u; RB[s + 1] = r.y0 + (r.y1 - r.y0) * u; RB[s + 2] = Math.cos(a); RB[s + 3] = Math.sin(a);
      }
    });
    inner(f, robots.length);
    const moved = [];
    for (let k = 0, { F, V } = M; k < C[NV]; k++) if (!where || where(F[V[k] * FS], F[V[k] * FS + Y_])) moved.push(lives[V[k]]);
    return moved;
  }

  function finish() {
    flush();
    let n = 0;
    for (const b of lives) n += b.nk / 4;
    Object.assign(st, { shoves: C[SHOVES], bounced: C[BOUNCED], bounces: C[BOUNCES], clampWall: C[CWALL], clampFloor: C[CFLOOR], ballHits: C[HITS], maxAwake: C[MOST], keyframes: n });
    for (let k = 0; k < C[NX]; k++) { const [f, x, y, z, zg] = M.X.subarray(k * 5, k * 5 + 5); st.clampAt.push([f, +x.toFixed(2), +y.toFixed(2), +z.toFixed(3), +zg.toFixed(3)]); }
    return { keyframes: n, bytes: n * 16 };
  }
  return { spawn, end, near, nearest, step, finish, lives, stats: st, grounded, hubs, roll, velocity, shovedAt };
}

// ---------------------------------------------------------------------------------------------- through a hub
// A ball that goes into a hub is followed the whole way (simulated, as the rest): over the rim, down the clear hexagonal
// funnel, through its throat, down the chute onto the sloping ramp, under the driven roller, along one of four lanes and
// over the lip on the neutral-zone side, where the floor physics above takes it on. Each hub is worked out in its own
// frame: u toward the neutral zone, v across, z up from the carpet. field.js draws the same shapes from HUB_IN.
// Funnel as drawn [GE-26300]; throat, chute, ramp, lid and lanes as the Blender work read them from the field CAD's part
// boxes (experiments/synthetic/shot_sim.py). The roller's speed, the bounces and the spread on leaving are estimates.
export const HUB_IN = {
  H: (47 * IN) / 2, RIM_Z: 72 * IN, RIM_A: (41.93 * IN) / 2,       // body half width; the rim's height and apothem
  THROAT_Z: 57 * IN, THROAT_A: 0.34, COLLAR_Z: 1.32,               // the throat, a short collar under it
  CHUTE: [-0.395, 0.385], CHUTE_Z: 1.14, SIDE: 0.53,               // the chute's two walls and where they end; the sides
  RAMP: [[-0.49, 1.182], [0.145, 0.933], [0.47, 0.778], [0.597, 0.762]],
  LID: [0.2, 1.06], LID_SLOPE: 0.4, GAP: 0.17,                     // the plate over the passage to the exits, the passage's height
  LANES: [-0.4, -0.135, 0.135, 0.4], ROLLER: [0.2, 0.5], ROLLER_V: 1.6,
};
const OUT_SPREAD = 1.8;                                             // sideways, as a share of the speed out of the hub: about half of it is common
const HUB_SUB = 8, E_FUNNEL = 0.35, E_INSIDE = 0.25, HUB_GUIDE_S = 2.5, HUB_MAX_S = 4;

// enter(al, t, x, y, z, vx, vy, vz): a ball reaches the opening at time t (frames, may lie inside a frame) with that
// position and velocity; step(f): from f to f + 1, returns the balls that have left [{ al, x, y, z, vx, vy, vz, life }]
export function createHubs(geo, { R, fps, random }) {
  const Q = HUB_IN, G = 9.81, lives = [], inside = { red: [], blue: [] };
  const st = { entered: 0, guided: 0, forced: 0, most: 0, times: [] };
  const slope = (Q.RIM_A - Q.THROAT_A) / (Q.RIM_Z - Q.THROAT_Z), cf = 1 / Math.hypot(1, slope), sf = slope * cf;
  const faces = [0, 1, 2, 3, 4, 5].map((k) => { const a = ((30 + 60 * k) * Math.PI) / 180; return [Math.cos(a), Math.sin(a)]; });
  const bell = () => random() + random() + random() - 1.5;         // roughly normal, sd 0.5
  const ramp = (u) => {
    const P = Q.RAMP;
    let k = 0;
    while (k < P.length - 2 && u > P[k + 1][0]) k++;
    const g = (P[k + 1][1] - P[k][1]) / (P[k + 1][0] - P[k][0]);
    return [P[k][1] + g * (u - P[k][0]), g];
  };
  function enter(al, t, x, y, z, vx, vy, vz) {
    const [hx, hy] = geo.hub[al], sg = geo.toNeutral[al];
    const life = { id: 1e6 + lives.length, t0: t, t1: Infinity, kf: [t, x, y, z], end: 5, by: -1, hub: al };
    lives.push(life);
    st.entered++;
    inside[al].push({ life, u: sg * (x - hx), v: y - hy, z, vu: sg * vx, vv: vy, vz, part: Math.floor(t) + 1 - t,
      roll: Q.ROLLER_V * (1 + 0.3 * bell()), out: OUT_SPREAD * bell(), lane: null });
    return life;
  }
  // bounce off a surface with unit normal (nu, nv, nz): e of the closing speed comes back; a real knock also costs some
  // of the sideways speed, a rolling contact does not
  function bounce(b, nu, nv, nz, e) {
    const c = b.vu * nu + b.vv * nv + b.vz * nz;
    if (c >= 0) return;
    const k = c < -0.4 ? e : 0, f = c < -0.4 ? 0.93 : 1;
    const tu = (b.vu - c * nu) * f, tv = (b.vv - c * nv) * f, tz = (b.vz - c * nz) * f;
    b.vu = tu - k * c * nu; b.vv = tv - k * c * nv; b.vz = tz - k * c * nz;
  }
  function walls(b, dt) {
    if (b.z > Q.THROAT_Z) {
      // the funnel's six panels; above the rim they are taken as going straight up, so that no counted ball hops out
      const over = b.z > Q.RIM_Z, a = over ? Q.RIM_A : Q.THROAT_A + (b.z - Q.THROAT_Z) * slope;
      for (let k = 0; k < 6; k++) {
        const mu = faces[k][0], mv = faces[k][1];
        const gap = a - (b.u * mu + b.v * mv), d = over ? gap : gap * cf;
        if (d >= R) continue;
        const nu = over ? -mu : -mu * cf, nv = over ? -mv : -mv * cf, nz = over ? 0 : sf;
        b.u += nu * (R - d); b.v += nv * (R - d); b.z += nz * (R - d);
        bounce(b, nu, nv, nz, over ? 0.15 : E_FUNNEL);
      }
      return;
    }
    if (b.z > Q.COLLAR_Z) for (let k = 0; k < 6; k++) {
      const mu = faces[k][0], mv = faces[k][1];
      const d = Q.THROAT_A - (b.u * mu + b.v * mv);
      if (d < R) { b.u -= mu * (R - d); b.v -= mv * (R - d); bounce(b, -mu, -mv, 0, E_INSIDE); }
    }
    // the chute's walls, the back of the ramp and the sides
    const lo = (b.z > Q.CHUTE_Z ? Q.CHUTE[0] : Q.RAMP[0][0]) + R, hi = Q.CHUTE[1] - R;
    if (b.u < lo) { b.u = lo; bounce(b, 1, 0, 0, E_INSIDE); }
    if (b.z > Q.CHUTE_Z && b.u > hi) { b.u = hi; bounce(b, -1, 0, 0, E_INSIDE); }
    if (Math.abs(b.v) > Q.SIDE - R) { const s = Math.sign(b.v); b.v = s * (Q.SIDE - R); bounce(b, 0, -s, 0, E_INSIDE); }
    if (b.u > Q.RAMP[3][0]) return;                                // past the lip: free
    const [zr, gr] = ramp(b.u), under = b.u > Q.LID[0] && b.z - R < zr + Q.GAP - 0.02;
    const onLid = b.u > Q.LID[0] && !under;
    const zs = onLid ? Q.LID[1] + Q.LID_SLOPE * (b.u - Q.LID[0]) : zr, g = onLid ? Q.LID_SLOPE : gr, k = 1 / Math.hypot(1, g);
    const d = (b.z - zs) * k;
    if (d < R) { b.u -= g * k * (R - d); b.z += k * (R - d); bounce(b, -g * k, 0, k, E_INSIDE); }
    if (under) {
      const top = zr + Q.GAP - R;
      if (b.z > top) { b.z = top; if (b.vz > 0) b.vz = 0; }
      if (b.u > Q.ROLLER[0] && b.u < Q.ROLLER[1]) b.vu += (b.roll - b.vu) * Math.min(1, 12 * dt);
      // into the nearest lane; past the lanes' dividers the ball keeps a little sideways speed of its own
      if (b.lane === null) b.lane = Q.LANES.reduce((p, c) => (Math.abs(c - b.v) < Math.abs(p - b.v) ? c : p));
      if (b.u < 0.55) b.vv += (-60 * (b.v - b.lane) - 12 * b.vv) * dt;
      else b.vv += (b.roll * b.out - b.vv) * Math.min(1, 25 * dt);
    }
  }
  function step(f) {
    const left = [];
    for (const al of ["red", "blue"]) {
      const S = inside[al];
      if (!S.length) continue;
      st.most = Math.max(st.most, S.length);
      for (let q = 0; q < HUB_SUB; q++) {
        for (const b of S) {
          const dt = b.part / (fps * HUB_SUB);
          b.vz -= G * dt;
          b.u += b.vu * dt; b.v += b.vv * dt; b.z += b.vz * dt;
          if (b.guide && b.z < Q.CHUTE_Z) { b.vu += (b.roll - b.vu) * Math.min(1, 12 * dt); }
          walls(b, dt);
        }
        // ball on ball: pushed apart (at most 1 cm a step, so nothing jumps), equal-mass bounce
        for (let i = 1; i < S.length; i++) for (let j = 0; j < i; j++) {
          const a = S[i], b = S[j];
          if (a.guide || b.guide) continue;
          let du = b.u - a.u, dv = b.v - a.v, dz = b.z - a.z;
          const d2 = du * du + dv * dv + dz * dz;
          if (d2 >= 4 * R * R) continue;
          const d = Math.sqrt(d2) || 1e-6, m = Math.min(0.01, (2 * R - d) / 2);
          du /= d; dv /= d; dz /= d;
          a.u -= du * m; a.v -= dv * m; a.z -= dz * m; b.u += du * m; b.v += dv * m; b.z += dz * m;
          const rel = (a.vu - b.vu) * du + (a.vv - b.vv) * dv + (a.vz - b.vz) * dz;
          if (rel > 0) { const p = 0.7 * rel; a.vu -= p * du; a.vv -= p * dv; a.vz -= p * dz; b.vu += p * du; b.vv += p * dv; b.vz += p * dz; }
          walls(a, 0); walls(b, 0);
        }
      }
      const [hx, hy] = geo.hub[al], sg = geo.toNeutral[al];
      for (let i = 0; i < S.length;) {
        const b = S[i], L = b.life, age = (f + 1 - L.t0) / fps;
        b.part = 1;
        // the safety net: a ball held up too long is driven down the ramp past the others, and in the end put outside
        if (age > HUB_GUIDE_S && !b.guide) { b.guide = true; st.guided++; }
        if (age > HUB_MAX_S) { b.u = Q.H + R + 0.01; b.v = b.lane ?? Q.LANES[1]; b.z = Q.RAMP[3][1] + R; b.vu = b.roll; b.vv = b.vz = 0; st.forced++; }
        const x = hx + sg * b.u, y = hy + b.v;
        L.kf.push(f + 1, x, y, b.z);
        if (b.u > Q.H + R + 0.002) {
          L.t1 = f + 1;
          st.times.push(age);
          left.push({ al, x, y, z: b.z, vx: sg * b.vu, vy: b.vv, vz: b.vz, life: L });
          S.splice(i, 1);
        } else i++;
      }
    }
    return left;
  }
  const finish = () => { let n = 0; for (const b of lives) { b.kf = Float32Array.from(b.kf); n += b.kf.length / 4; } return n; };
  return { enter, step, finish, lives, stats: st };
}

// position of a floor ball at fractional frame tt (between its keyframes; held after the last one)
export function ballAt(b, tt, out) {
  const k = b.kf, n = k.length / 4;
  let lo = 0, hi = n - 1;
  if (tt >= k[(n - 1) * 4]) { out[0] = k[(n - 1) * 4 + 1]; out[1] = k[(n - 1) * 4 + 2]; out[2] = k[(n - 1) * 4 + 3]; return out; }
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (k[m * 4] <= tt) lo = m; else hi = m; }
  const a = lo * 4, c = hi * 4, fa = k[a], fc = k[c];
  const u = fc > fa ? Math.min(1, Math.max(0, (tt - fa) / (fc - fa))) : 0;
  out[0] = k[a + 1] + (k[c + 1] - k[a + 1]) * u;
  out[1] = k[a + 2] + (k[c + 2] - k[a + 2]) * u;
  out[2] = k[a + 3] + (k[c + 3] - k[a + 3]) * u;
  return out;
}
