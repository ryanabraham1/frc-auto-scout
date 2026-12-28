// The 3D replay's data steps (web/static/replay3d): run with `node --test tests/replay3d.test.mjs`; pytest runs it too
// (test_replay.py). No browser and no three.js.
import test from "node:test";
import assert from "node:assert/strict";
import { toReplay, toMatch, FPS, PRE_S } from "../autoscout/web/static/replay3d/replay-data.js";
import { LOOKS_2025, LOOKS_2026, LOOK_2025 } from "../autoscout/web/static/replay3d/ourlooks.js";
import { makeGeo, decode, simulate, lookRow, modelOf, shooterOf } from "../autoscout/web/static/replay3d/sim.js";
import { FIELD_2026 } from "../autoscout/web/static/replay3d/field2026-data.js";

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
