// The 3D replay's data steps (web/static/replay3d): run with `node --test tests/replay3d.test.mjs`; pytest runs it too
// (test_replay.py). No browser: the CAD models are unpacked and measured, not drawn.
import test from "node:test";
import assert from "node:assert/strict";
import { toReplay, toMatch, broadcastView, FPS, PRE_S } from "../autoscout/web/static/replay3d/replay-data.js";
import { LOOKS_2025, LOOKS_2026, LOOK_2025 } from "../autoscout/web/static/replay3d/ourlooks.js";
import { makeGeo, decode, simulate, lookRow, modelOf, shooterOf } from "../autoscout/web/static/replay3d/sim.js";
import { FIELD_2026 } from "../autoscout/web/static/replay3d/field2026-data.js";
import { readFileSync, readdirSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { loadModel, fieldModel, robotModel, unpack, modelGeometry, movesAt } from "../autoscout/web/static/replay3d/models.js";
import { FIELDS, ROBOTS } from "../autoscout/web/static/replay3d/models/index.js";
import { REEF, L25, W25 } from "../autoscout/web/static/replay3d/field2025.js";
import { Matrix4 } from "../autoscout/web/static/replay3d/three.js";

const line = (x, y, n, dx = 20) => Array.from({ length: n }, (_, i) => [x + dx * i, y]).flat();
const match = (year, events, over = {}) => ({
  match_key: `${year}test_qm1`, event_key: `${year}test`, year, label: "Q1", red: [254, 1678, 971], blue: [581, 846, 100], red_score: 10, blue_score: 20,
  video: "abc", clock: { auto_len: 20, teleop_len: 140, auto_end_vt: 30, teleop_end_vt: 173 },
  identity: { red0: 254, red1: 1678 }, identity_conf: { red0: 1, red1: 0.4 }, teams: { 254: { coral_L4: 2, algae_net: 1, fuel_scored: 12.4, endgame: "deep" } }, events,
  paths: { hz: 5, field: [16.54, 8.07], auto_s: 20, teleop_s: 23, end_s: 163,
    robots: { frc254: { seen: 0.5, runs: [[10, line(200, 300, 10)], [40, line(500, 300, 10)]], links: [[19, line(380, 300, 3)]] }, frc581: { seen: 0.1, runs: [[0, line(1200, 500, 5, 0)]], links: [] } } },
  ...over,
});
const at = (t) => Math.round((t + PRE_S) * FPS);

test("a result without paths, or of another season, gives no replay", () => {
  assert.equal(toReplay(match(2026, [], { paths: undefined })), null);
  assert.equal(toReplay({ ...match(2026, []), year: 2024 }), null);
  assert.equal(toReplay(null), null);
});

test("a robot is seen, estimated or not known, and a gap is never filled", () => {
  const m = toMatch(toReplay(match(2026, []))), T = m.tracks.R1;
  assert.equal(T.from, at(2));                             // sample 10 at 5 a second: not drawn before its first sighting
  assert.equal(T.ns[at(1)], 1);
  assert.deepEqual([T.ns[at(3)], T.est[at(3)]], [0, 0]);
  assert.deepEqual([T.ns[at(4)], T.est[at(4)]], [0, 1]);   // the link
  assert.equal(T.ns[at(6)], 1);                            // between the link and the next run: nothing is known
  assert.equal(T.x[at(6)], T.x[at(4.2)]);                  // it waits where it was last seen
  assert.ok(Math.abs(T.x[at(2.5)] - 2.5) < 0.02);          // metres, along the drive
  assert.equal(m.tracks.R2, undefined);                    // no path: no track
});

test("the clock belongs to a video only when that video was analyzed", () => {
  assert.deepEqual(toReplay(match(2026, [])).video, { id: "abc", start_s: 10 });
  assert.deepEqual(toReplay(match(2026, [], { replay: { own_clip: true } })).video, { id: null, start_s: 10 });
});

test("a name the software was unsure of is marked", () => {
  const R = toReplay(match(2026, []));
  assert.deepEqual(R.robots.map((r) => r.sure), [true, false, true, true, true, true]);
  assert.deepEqual(toMatch(R).tracks.R1.ids, null);
});

test("2025 pieces keep the branch, the moment a camera saw them, and nobody's credit", () => {
  const R = toReplay(match(2025, [
    { t: 41, kind: "L4", alliance: "red", team: 254, node: { branch: "C", t: 39.5, timed: "coral" } },
    { t: 35, kind: "L2", alliance: "blue", team: null, node: { branch: null, t: null, timed: null } },
    { t: 60, kind: "net", alliance: "red", team: 254, by: "human_player" }, { t: 16, kind: "leave", alliance: "red" }, { t: 900, kind: "L4", alliance: "red", team: 254 },
  ]));
  assert.deepEqual(R.pieces, [[25, "L2", "blue", null, null, 0], [29.5, "L4", "red", "R1", "C", 1], [50, "net", "red", null, null, 0]]);
  assert.deepEqual(R.robots[0].numbers, [["Coral", "2×L4"], ["Algae", "1 net, 0 proc."], ["Endgame", "Deep cage"]]);
});

test("2026 fuel: launches, counts by robot, and all 504 pieces accounted for at every moment", () => {
  const ev = [];
  for (let k = 0; k < 40; k++) ev.push({ t: 14 + k * 0.4, kind: "shot", alliance: "red", team: 254, n: 1, robot_xy: [3, 3], start: [400, 300] });
  for (let k = 0; k < 30; k++) ev.push({ t: 15.2 + k * 0.4, kind: "scored", alliance: "red", team: k % 3 ? 254 : null, n: 1 });
  const R = toReplay(match(2026, ev));
  assert.equal(R.launches.length, 40); assert.equal(R.counted.length, 30);
  assert.deepEqual(R.counted[0], [5.2, "red", null, 1]);
  const { stats } = simulate(decode(toMatch(R), makeGeo(FIELD_2026)));
  assert.deepEqual([stats.totalMin, stats.totalMax], [504, 504]);
});

test("2026 fuel the camera saw lies where it saw it, and one that vanishes beside a robot is in it", () => {
  const nx = 67, rows = Array.from({ length: 33 }, () => "1".repeat(nx));       // the whole carpet in sight
  const fuel = { hz: 5, open: { cell: 0.25, nx, rows }, balls: [[0, 700, 600, 200, 700, 600], [5, 350, 300, 15, 350, 300], [20, 900, 200, 25, 1000, 200]] };
  const D = decode(toMatch(toReplay(match(2026, [], { replay: { fuel } }))), makeGeo(FIELD_2026)), S = simulate(D);
  const lying = (t) => S.lives.filter((l) => l.t0 <= at(t) && l.t1 > at(t)), i = (t) => at(t) - D.f0;
  assert.equal(lying(3).length, 1 + 1); assert.equal(lying(20).length, 1);      // nothing made up where the camera looks
  assert.equal(S.hop.R1[i(3.5)] - S.hop.R1[i(3)], 1);                          // robot 254 drove over the second at 3 s
  const near = S.lives.find((l) => l.x === 10);
  assert.deepEqual([near.seen, near.end], [1, 6]);                             // the third rolled off and nobody was there
});

test("a robot is low unless the video measured it high and it never drove under a trench", () => {
  const type = (heights, over) => toMatch(toReplay(match(2026, [], { replay: { heights }, ...over }))).robots.R1.type;
  assert.deepEqual([type(undefined), type({ frc254: 0.6 }), type({ frc254: 0.85 })], ["low", "low", "tall"]);
  const paths = match(2026, []).paths;
  paths.robots.frc254.runs = [[0, line(400, 60, 8)]];
  assert.equal(type({ frc254: 0.85 }, { paths }), "low");
});

test("every described team can be drawn", () => {
  const hex = /^[0-9a-f]{6}$/, colours = (o, keys) => { for (const k of keys) if (typeof o[k] === "string") assert.match(o[k], hex, `${k} ${o[k]}`); };
  for (const [team, o] of Object.entries(LOOKS_2026)) {
    const row = lookRow(+team, "2026test");
    assert.equal(row.length, 20, team); assert.equal(modelOf(+team, ""), "described");
    for (const c of row.slice(8, 15)) assert.match(c || "000000", hex, team);
    assert.ok(shooterOf(+team).lanes.length >= 1);
    colours(o, ["f", "tr", "arm", "ro", "dm", "dr", "drive", "led", "box", "tint", "stripe", "cross", "nc"]);
  }
  for (const o of Object.values(LOOKS_2025)) {
    assert.ok(["elev", "arm", "tower", "tray", "ramp"].includes(o.k || LOOK_2025.k)); assert.ok((o.h || 1) <= 1.07, "within the 42 in starting height");
    assert.ok(["tube", "claw", "arm"].includes(o.head || "tube")); colours(o, ["c", "t", "hc", "wc", "side", "nc", "led", "low", "deck", "post"]);
    for (const list of [o.gi || [], (o.fun || []).slice(1)]) for (const c of list) assert.match(c, hex);
  }
});

// the value of a [[frame, value], ...] list at t seconds
const shown = (list, t) => { let v = null; for (const [f, w] of list) if (f <= at(t)) v = w; return v; };
// a board whose clock starts early and runs unevenly, as on 2026cmptx_f1m3
const ticks = [...Array.from({ length: 20 }, (_, i) => [-0.13 + i * 1.015, 19 - i]), [19.25, 140], ...Array.from({ length: 140 }, (_, i) => [24.2 + i * 1.0147, 139 - i])];

test("the clock, the period and the shift change when the board's did", () => {
  const score = [[1.6, 1, 0], [11.97, 77, 60]], ov = toMatch(toReplay(match(2026, [], { auto_winner: "red", replay: { clock: ticks, score } }))).overlay;
  assert.equal(toMatch(toReplay(match(2026, [], { replay: { clock: ticks } }))).events.match_start, at(0), "time 0 stays that of the paths");
  for (const [t, v] of ticks) { assert.equal(shown(ov.timer_s, t + 0.02), v); assert.notEqual(shown(ov.timer_s, t - 0.04), v); }
  assert.deepEqual([-1.5, -1, 10, 19.2, 22, 23.3, 165.3].map((t) => shown(ov.phase, t)), ["pre", "auto", "auto", "transition", "transition", "teleop", "post"]);
  const t130 = ticks.find((q) => q[1] === 130 && q[0] > 24)[0];                       // 2:10 is the first second of shift 1, "2/6 :25"
  assert.deepEqual([shown(ov.shift_num, t130 - 0.05), shown(ov.shift_num, t130 + 0.02), shown(ov.shift_timer_s, t130 + 0.02)], [1, 2, 25]);
  assert.deepEqual([shown(ov.red_arrow, t130 - 0.05), shown(ov.red_arrow, t130 + 0.02), shown(ov.blue_arrow, t130 + 0.02)], [1, 0, 1]);
  assert.deepEqual([shown(ov.red_score, 11.9), shown(ov.red_score, 12)], [1, 77]);
});

test("a result without the board's ticks still has a whole clock", () => {
  const ov = toMatch(toReplay(match(2025, []))).overlay;
  assert.deepEqual([0.5, 19.5, 21, 24.5, 162.5].map((t) => shown(ov.timer_s, t)), [19, 0, 140, 138, 0]);
});

test("measured headings are drawn, and a gap in them does not turn the robot round", () => {
  const n = 60, deg = Array.from({ length: n }, (_, i) => (i > 20 && i < 40 ? null : 180)), sure = deg.map((d) => (d === null ? "-" : "f")).join("");
  const p = { hz: 5, field: [16.54, 8.07], auto_s: 20, teleop_s: 23, end_s: 163, robots: { frc254: { seen: 1, runs: [[5, line(300, 300, 60, 10)]], links: [] }, frc1678: { seen: 1, runs: [[5, line(300, 500, 60, 10)]], links: [] } } };
  const R = toReplay(match(2026, [], { paths: p, replay: { headings: { hz: 5, robots: { frc254: { k0: 5, deg, sure }, frc1678: { k0: 8, deg: [90, 92, 94], sure: "fff" }, frc9999: { k0: 0, deg: [1], sure: "f" } } } } }));
  assert.deepEqual(Object.keys(R.headings.robots), ["R1", "R2"]);
  const D = decode(toMatch(R), makeGeo(FIELD_2026)); simulate(D);
  const T = D.tracks, off = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
  for (let f = at(1); f <= at(12.8); f++) assert.ok(off(T.R1.head[f], Math.PI) < 0.02, `backing up at ${f / FPS - PRE_S}`);
  assert.ok(off(T.R2.head[at(1.8)], (92 * Math.PI) / 180) < 0.02);                    // its first sample is 8, 1.6 s in
  assert.deepEqual([T.R1.hm[at(3)], T.R1.hm[at(7)]], [1, 0]);
});

test("what no camera sees is a ghost, except for a blink", () => {
  const seen = [[0, line(300, 300, 10)], [12, line(540, 300, 10)], [30, line(900, 300, 30)]], est = [[9, line(480, 300, 4)], [21, line(720, 300, 10)]];
  const p = { ...match(2026, []).paths, robots: { frc254: { seen: 1, runs: seen, links: est } } };
  const T = decode(toMatch(toReplay(match(2026, [], { paths: p }))), makeGeo(FIELD_2026)).tracks.R1;
  const max = (a, b) => Math.max(...T.gho.slice(at(a), at(b)));
  assert.ok(max(1, 3.5) > 0.9, "a 0.6 s estimate shows");
  assert.equal(T.gho[at(5)], 1); assert.ok(T.sol[at(5)] < 0.6); assert.ok(T.x[at(5.4)] > T.x[at(4.6)] + 0.5, "it moves on");
  assert.equal(T.gho[at(7)], 0); assert.equal(T.sol[at(7)], 1);
  for (let f = at(3.5); f < at(7); f++) assert.ok(Math.abs(T.gho[f + 1] - T.gho[f]) < 0.2, "eased");
});

test("the broadcast view shows what the wide shot shows", () => {
  const cam = { at: [8.236, -4.881, 3.129], right: [0.99922, 0.03731, -0.013], down: [0.00374, -0.41694, -0.90893], forward: [-0.03933, 0.90817, -0.41676], tan: [-0.777, -0.327, 0.852, 0.104] };
  const [l, t, r, b] = cam.tan;
  for (const asp of [(r - l) / (b - t), 16 / 9]) {
    const v = broadcastView(cam, asp), tv = Math.tan((v.fov * Math.PI) / 360), sp = Math.sin(v.pol);
    const eye = v.target.map((q, i) => q + v.radius * [Math.cos(v.az) * sp, Math.sin(v.az) * sp, Math.cos(v.pol)][i]);
    eye.forEach((q, i) => assert.ok(Math.abs(q - cam.at[i]) < 1e-3));
    const edge = [v.shift[0] * 2 * tv * asp - tv * asp, v.shift[0] * 2 * tv * asp + tv * asp];
    assert.ok(Math.abs(edge[0] - l) < 1e-6 && Math.abs(edge[1] - r) < 1e-6);            // as wide as the wide shot
    assert.ok(Math.abs(v.shift[1] * 2 * tv - (t + b) / 2) < 1e-9);
    assert.ok(Math.abs(v.roll) < 0.05 && v.radius > 5);
  }
});

// ---- the CAD models
const MODELS = new URL("../autoscout/web/static/replay3d/models/", import.meta.url);
const model = (name) => { const b = gunzipSync(readFileSync(new URL(`${name}.bin`, MODELS))); return unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const names = [...Object.values(FIELDS), ...Object.values(ROBOTS).flatMap(Object.values)];
// the box round a mesh's points that pass
const boxOf = (m, ok = () => true) => {
  const lo = [9e9, 9e9, 9e9], hi = [-9e9, -9e9, -9e9];
  for (let k = 0; k < m.V; k++) { const p = m.position.subarray(3 * k, 3 * k + 3); if (ok(p, m.pal[m.look[k]][0])) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); } }
  return { lo, hi, mid: lo.map((v, a) => (v + hi[a]) / 2) };
};
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not ${b}`);

test("every model in the list is there, credited and small, and nothing else is", () => {
  const files = readdirSync(MODELS).filter((f) => f.endsWith(".bin")).map((f) => f.slice(0, -4)), credits = readFileSync(new URL("CREDITS.md", MODELS), "utf8");
  assert.deepEqual(files.sort(), [...names].sort());
  const credited = [...credits.matchAll(/^\| `([\w-]+)\.bin` \|/gm)].map((x) => x[1]);
  assert.deepEqual(credited.sort(), [...names].sort());
  for (const n of names) assert.ok(readFileSync(new URL(`${n}.bin`, MODELS)).length < 1e6, `${n} is over 1 MB`);
  assert.equal(robotModel(2025, "4414"), null);                                    // a team's robot of another season is not its robot
  assert.equal(robotModel(2026, "99999"), null);
  assert.equal(fieldModel(2024), null);
});

test("the CAD field lies where the replay has its field", () => {
  const f = model("field-2026"), geo = makeGeo(FIELD_2026);
  for (const a of ["blue", "red"]) {
    const rim = boxOf(f.meshes.find((m) => m.name === `hubRim.${a}`));
    near(rim.mid[0], geo.hub[a][0], 0.03, `${a} hub x`); near(rim.mid[1], geo.hub[a][1], 0.03, `${a} hub y`);
  }
  const g = model("field-2025"), solid = g.meshes.find((m) => m.name === "solid");
  for (const a of ["blue", "red"]) {
    const pipes = boxOf(solid, (p, c) => c === "9a52a6" && (p[0] < L25 / 2) === (a === "blue"));
    near(pipes.mid[0], REEF[a][0], 0.03, `${a} reef x`); near(pipes.mid[1], REEF[a][1], 0.03, `${a} reef y`);
    near(pipes.hi[2], 1.83, 0.03, "the top branch");
  }
  for (const [x, L, W] of [[f, geo.L, geo.W], [g, L25, W25]]) { near(x.L, L, 0.01, "length"); near(x.W, W, 0.01, "width"); }
});

test("a robot's model stands on the floor, is a robot's size and has few enough triangles", () => {
  for (const [year, teams] of Object.entries(ROBOTS)) for (const [team, name] of Object.entries(teams)) {
    const m = model(name), solid = m.meshes.find((q) => q.name === "solid"), [x0, y0, z0, x1, y1, z1] = m.bumper;
    assert.deepEqual([m.year, m.team], [+year, +team], name);
    assert.ok(m.meshes.reduce((n, q) => n + q.I[0] / 3, 0) < 70000, `${name}: too many triangles`);
    assert.ok(x1 - x0 > 0.6 && x1 - x0 < 1.1 && y1 - y0 > 0.6 && y1 - y0 < 1.1 && z0 > 0 && z1 < 0.25, `${name}: bumpers ${m.bumper}`);
    assert.ok(Math.abs(x0 + x1) < 0.1 && Math.abs(y0 + y1) < 0.1, `${name} is not in the middle`);
    assert.ok(m.lo[2] > -0.15 && m.lo[2] < 0.1, `${name} stands at ${m.lo[2]}`);
    assert.ok(solid.pal.some(([c]) => c === "a11a11"), `${name} has no bumper to colour`);
    for (const q of m.meshes) { let top = 0; for (const i of q.index) top = Math.max(top, i); assert.ok(top < q.V && q.position.every(Number.isFinite), name); }
  }
});

test("a 2025 model's lift goes up with its scoring head and starts where it was made", () => {
  const with25 = Object.values(ROBOTS[2025]).map(model).filter((m) => m.moves.length);
  for (const m of with25) {
    const out = Array.from({ length: 16 }, () => new Matrix4()), top = (z) => { movesAt(m, z, out); return Math.max(...m.moves.map((_, i) => out[i + 1].elements[14])); };
    near(top(m.at[0]), Math.max(...m.moves.map((g) => g[0][2])), 1e-6, m.name);
    assert.ok(m.moves.length < 16 && top(1.95) > top(m.at[0]) + 0.2, m.name);
  }
});

test("bumpers get the alliance's colour, and a small view gets fewer triangles", () => {
  const [any] = Object.values(ROBOTS[2026]); if (!any) return;
  const m = model(any), q = m.meshes.find((x) => x.name === "solid"), k = q.look.findIndex((i) => q.pal[i][0] === "a11a11");
  const g = modelGeometry(q, { recolour: { a11a11: "ff0000" } }), c = g.attributes.color;
  assert.ok(c.getX(k) > 0 && c.getY(k) === 0 && c.getZ(k) === 0);
  assert.deepEqual([g.drawRange.start, g.drawRange.count], [0, q.I[0]]);
  if (q.I[1]) assert.deepEqual(Object.values(modelGeometry(q, { coarse: true }).drawRange), [q.I[0], q.I[1]]);
});

test("a model that is missing, broken or of another version is null, never an error", async () => {
  const real = globalThis.fetch, warn = console.warn; console.warn = () => {};
  try {
    const good = readFileSync(new URL("field-2026.bin", MODELS));
    globalThis.fetch = async () => new Response(good); assert.ok((await loadModel("x")).meshes.length > 1);
    globalThis.fetch = async () => new Response(gunzipSync(good)); assert.ok(await loadModel("x"));   // the server's own gzip, already undone
    const other = Buffer.from('....{"v":2}'); other.writeUInt32LE(7);
    for (const f of [async () => new Response("no", { status: 404 }), async () => new Response(good.subarray(0, 9000)), async () => new Response("<html>"), async () => new Response(other), async () => { throw new TypeError("offline"); }]) {
      globalThis.fetch = f; assert.equal(await loadModel("x"), null);
    }
  } finally { globalThis.fetch = real; console.warn = warn; }
});
