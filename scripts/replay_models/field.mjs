// The season's field from FIRST's CAD, as published for AdvantageScope (BSD-3-Clause), made small for the replay.
//   node field.mjs 2026 <Field3d_2026FRCFieldV2/model.glb> <out file>
//   node field.mjs 2025 <Field3d_2025FRCFieldWeldedV3/model.glb> <out file>
// What the replay draws itself is left out: carpet, tape, game pieces, AprilTags, nets, the diamond plate, printed panels.
import { readGlb, box, weld, reduce, dropSmall, seen, corners, write, compact, tris } from "./lib.mjs";
const [year, src, out] = process.argv.slice(2);
const F = {
  2026: {
    L: 16.541, W: 8.0692, place: (x, y, z, f) => [f.L / 2 - x, f.W / 2 + z, y],     // AdvantageScope has the red end at -x here
    skip: /PEM S-|Rivet|Hook Tape|Loop Tape|Seaming Tape|H[Ee][Xx] Spacer|^Spacer|Screw|screw|[Bb]olt|[Nn]ut\b|Washer|washer|Bearing|Connector Pin|Knob|Cable Tie|Zip Tie|Hinge, Insert|BLOCK CAD|Fuel|AprilTag Vinyl|AprilTag Base|Carpet|Gaffer|Hub Net \(Aesthetic\)|Diamond Plate|REV-|2in Wheel|2in Tread|Gearbox|Motor|Socket button/,
    look(n, [r, g, b, a]) {
      const paint = (r > 0.9 && g < 0.1 && b < 0.1) || (r < 0.1 && g < 0.1 && b > 0.9);
      if (/Hub (Side|Front|Rear) Diffuser|^Diffuser$/.test(n)) return ["ffffff", 0.3, "hubRim"];
      if (/Hub Roof Panel/.test(n)) return ["ffffff", 0.3, "hubPanels"];
      if (/Hub Funnel (Side|Base)/.test(n)) return ["ffffff", 0.3, "hubGlow"];
      if (/Vinyl|Sponsor Panel/.test(n)) return ["17181b", 0.2];
      if (/Hub (Side|Front|Rear) Panel, Top|Hub Side Panel/.test(n)) return ["17181b", 0.35];
      if (/Hub (Side|Front|Rear) Panel|Acrylic|Field Plastic|Tower Upper Plastic|Outpost Upper Panel|Outpost Lower Panel|Outpost Exchange Border|Outpost Chute (Side|Top|Bottom)/.test(n) && !/Tower Lower/.test(n)) return ["ffffff", 0.3, "clear"];
      if (paint) return ["ALLIANCE", 0.5];
      if (/Hub Ramp|Hub Internal Wall/.test(n)) return ["dcdcd8", 0.45];
      if (/Tower Lower Plastic|Shelf Support Plastic|Upright Plug|Tower Base|Sponsor Bracket|Case|Gas Spring|Hard Stop|Fixed Arm Bracket/.test(n)) return ["202226", 0.35];
      if (/Hub (Side Frame|Brace|Base|Crossbar|Net Pole|Roof Riser)/.test(n)) return ["a4a8ae", 0.92];
      if (r > 0.3 && Math.abs(r - g) < 0.12 && Math.abs(g - b) < 0.12) return ["c6c9ce", 0.93];
      if (r < 0.12 && g < 0.12 && b < 0.12) return ["1d1f22", 0.35];
      const h = (v) => Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)).toString(16).padStart(2, "0");
      return [h(r) + h(g) + h(b), 0.45];
    },
  },
  2025: {
    L: 17.548, W: 8.052, place: (x, y, z, f) => [x + f.L / 2, f.W / 2 - z, y],
    skip: /^ALGAE|^algae|^CORAL \(GE-25500\)|^CAGE \(GE-25231\)|Carpet|FE-00083|FE-00082|washer|Washer|hex_|eyenut|eyebolt|[Nn]ut\b|bolt|Carabiner|^GE-25229|fence|screw|Screw|PEM|Rivet|rivet|GE-25228/,
    look(n, [r, g, b, a]) {
      if (a === 0 && !/FE-000(0[89]|1[0-9]|4[0-9])/.test(n)) return null;
      if (r > 0.6 && g < 0.1 && b > 0.8) return ["9a52a6", 0.55];
      if ((r > 0.4 && g < 0.1 && b < 0.1) || (b > 0.5 && r < 0.1 && g < 0.2)) return ["ALLIANCE", 0.5];
      if (a < 1) return ["ffffff", 0.3, "clear"];
      if (r > 0.95 && g > 0.95 && b > 0.95) return ["e6e6e2", 0.45];
      if (r < 0.3 && Math.abs(r - g) < 0.05 && Math.abs(g - b) < 0.05) return ["1f2125", 0.4];
      if (b > 0.8 && r > 0.5) return [r > 0.65 ? "c6c9ce" : "a9adb3", 0.93];
      if (Math.abs(r - b) < 0.1 && r > 0.4) return ["8f8b87", 0.93];
      const h = (v) => Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)).toString(16).padStart(2, "0");
      return [h(r) + h(g) + h(b), 0.45];
    },
  },
}[year];
const SIDE = { blue: "0c56a6", red: "b01f20" };
let parts = [], gone = 0;
for (const q of await readGlb(src)) {
  if (F.skip.test(q.name) || F.skip.test(q.path)) { gone++; continue; }
  const l = F.look(q.name, q.rgba); if (!l) { gone++; continue; }
  for (let k = 0; k < q.p.length; k += 3) { const w = F.place(q.p[k], q.p[k + 1], q.p[k + 2], F); q.p[k] = w[0]; q.p[k + 1] = w[1]; q.p[k + 2] = w[2]; }
  const b = box(q.p), al = b.mid[0] < F.L / 2 ? "blue" : "red";
  if (Math.hypot(...b.size) < 0.05) { gone++; continue; }
  let w = weld(q.p, q.i, 1e-4);
  w.i = reduce(w.p, w.i, 0.0015, 0, ["Prune"]);
  const g = l[2] || "solid";
  parts.push({ name: q.name, ...compact(w.p, w.i), c: l[0] === "ALLIANCE" ? SIDE[al] : l[0], s: l[1], g: /^hub/.test(g) ? `${g}.${al}` : g, see: g !== "solid" && g !== "hubPanels" && g !== "hubRim" });
}
console.log("parts", parts.length, "left out", gone, "triangles", tris(parts));
parts = seen(parts, { rays: 64, floor: -0.12 });
console.log("in sight", tris(parts));
if (process.env.LIST) { const by = {}; for (const q of parts) by[q.name] = (by[q.name] || 0) + q.i.length / 3; console.log(Object.entries(by).sort((a, b) => b[1] - a[1]).slice(0, 40).map((x) => x.join(" ")).join("\n")); }
// one body per colour, then reduced together
const by = new Map();
for (const q of parts) { const k = `${q.g}|${q.c}|${q.s}`; if (!by.has(k)) by.set(k, []); by.get(k).push(q); }
const ERR = +(process.env.ERR || 0.003);
let joined = [...by.values()].map((l) => {
  const n = l.reduce((s, q) => s + q.p.length, 0), p = new Float32Array(n), i = []; let o = 0;
  for (const q of l) { p.set(q.p, o); for (const k of q.i) i.push(k + o / 3); o += q.p.length; }
  let q = { ...l[0], ...weld(p, Uint32Array.from(i), 2e-4) };
  q = dropSmall(q, 0.03);
  q.i = reduce(q.p, q.i, ERR, 0, ["Prune"]);
  return { ...q, ...compact(q.p, q.i) };
});
joined = seen(joined, { rays: 64, floor: -0.12 });
const G = new Map(); for (const q of joined) { if (!G.has(q.g)) G.set(q.g, []); G.get(q.g).push(q); }
const meshes = [...G].map(([name, l]) => ({ name, ...corners(l, { ao: name === "solid" ? { rays: 32, far: 0.3 } : null }), shade: name === "solid" ? 14000 : 0 }));
const r = write(out, meshes, { year: +year, L: F.L, W: F.W });
console.log(r);
