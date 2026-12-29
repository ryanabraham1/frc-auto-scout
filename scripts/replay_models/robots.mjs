// The raw robots of bake.mjs -> the replay's small files.   node robots.mjs <raw folder> <out folder> [2026-4414 ...]
// Out: x to the robot's front (2026: where it takes FUEL in; 2025: where it scores), y left, z up, metres.
import fs from "node:fs"; import path from "node:path"; import * as THREE from "three";
import { readRaw } from "./raw.mjs";
import { box, weld, compact, reduce, dropSmall, seen, corners, write, tris } from "./lib.mjs";
const [dir, out, ...ids] = process.argv.slice(2), MAX = +(process.env.MAX || 45000), log = [];
for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".raw") && (!ids.length || ids.includes(x.slice(0, -4))))) {
  const h = readRaw(path.join(dir, f)); let front = h.front;
  if (h.year === 2025 && h.anchor && Math.hypot(h.anchor[0], h.anchor[2]) > 0.2) front = Math.round(Math.atan2(-h.anchor[2], h.anchor[0]) / (Math.PI / 2)) * (Math.PI / 2);
  // the sim's x, y up, z right -> ours, the front turned to +x
  const S = new THREE.Matrix4().makeRotationZ(-front).multiply(new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1)), Si = S.clone().invert();
  const parts = [], nums = [], v = new THREE.Vector3(), moves = [];
  const M = (a) => new THREE.Matrix4().fromArray(a);
  h.meshes.big = h.meshes.reduce((s, m) => s + m.ni / 3, 0) > 300000;
  // a 2025 robot whose resting pose stands far above the starting height drives with the lift where it is for L1
  if (h.year === 2025) {
    const v = new THREE.Vector3(), top = [0, 1].map((k) => { let t = 0; for (const m of h.meshes) if (m.seen[0] && !m.inst) { const p = h.f32(m.at, 3 * m.n), T = M(m.m[k]); for (let j = 0; j < p.length; j += 30) t = Math.max(t, v.fromArray(p, j).applyMatrix4(T).y); } return t; });
    if (top[0] > 1.2 && top[1] < top[0]) for (const m of h.meshes) m.m[0] = m.m[1];
  }
  // the turret's axis: from the parts that made exactly the quarter turn between the two poses, the most triangles win
  let pivot = null;
  if (h.year === 2026 && h.turret) {
    const by = new Map();
    for (const m of h.meshes) {
      const e = S.clone().multiply(M(m.m[1])).multiply(S.clone().multiply(M(m.m[0])).invert()).elements;
      if (Math.abs(e[0]) > 0.01 || Math.abs(e[1] - 1) > 0.01 || Math.abs(e[10] - 1) > 0.01) continue;
      const x = (e[12] - e[13]) / 2, y = (e[12] + e[13]) / 2, k = `${x.toFixed(2)},${y.toFixed(2)}`, o = by.get(k) || { n: 0, x, y };   // t = (1 - R) c
      o.n += m.ni; by.set(k, o);
    }
    const best = [...by.values()].sort((a, b) => b.n - a.n)[0];
    if (best) pivot = new THREE.Vector3(best.x, best.y, 0);
  }
  for (const m of h.meshes) {
    if (m.fuel || !m.seen[0] || /contact-shadow|hopper-net|light-glow/.test(m.names[0]) || /Rivet|_[SBF]HCS|_Screw|Washer|_Nut|Bearing|Crush_Block|Zip/i.test(m.names[0])) continue;
    if (h.year === 2025 && m.inst && m.inst.length >= 40 && m.ni === 36) continue;         // a cable chain: its links lie anew in each pose
    const M0 = S.clone().multiply(M(m.m[0])), local = h.f32(m.at, 3 * m.n), idx = h.u32(m.ix, m.ni);
    if (m.names[0] === "bumper-team-number") {
      const c = new THREE.Vector3().setFromMatrixPosition(M0), n = new THREE.Vector3(0, 0, 1).transformDirection(M0), s = box(local).size;
      nums.push([c.x, c.y, c.z, n.x, n.y, s[0], s[1]].map((x) => +x.toFixed(4))); continue;
    }
    // how it moves between the poses, in our frame
    let part = 0;
    const rel = m.m.slice(1).map((a) => S.clone().multiply(M(a)).multiply(M0.clone().invert())), b0 = box(local), mid = new THREE.Vector3(...b0.mid).applyMatrix4(M0);
    if (h.year === 2026) {
      if (pivot) {
        const T = rel[0], px = pivot;
        const to = mid.clone().applyMatrix4(T), want = new THREE.Vector3(px.x - (mid.y - px.y), px.y + (mid.x - px.x), mid.z);   // a quarter turn about the turret's axis
        const ax = new THREE.Vector3(1, 0, 0).transformDirection(T);
        if (px && to.distanceTo(want) < 0.012 && (to.distanceTo(mid) > 0.02 || Math.abs(ax.x) < 0.2)) { part = 1; h.pivot = [px.x, px.y]; }
      }
    } else {
      const far = Math.max(...rel.map((T) => Math.max(mid.clone().applyMatrix4(T).distanceTo(mid), Math.abs(new THREE.Matrix4().extractRotation(T).elements[0] - 1) * 0.3, Math.abs(new THREE.Matrix4().extractRotation(T).elements[10] - 1) * 0.3)));
      if (far > 0.012) {
        const dist = (g) => Math.max(...rel.map((T, k) => { let d = 0; for (const c of [[0, 0, 0], [0.15, 0, 0], [0, 0, 0.15], [0, 0.15, 0]]) { const p = mid.clone().add(v.set(...c)); d = Math.max(d, p.clone().applyMatrix4(T).distanceTo(p.applyMatrix4(g.rel[k]))); } return d; }));
        let g = moves.map((x) => [dist(x), x]).sort((a, b) => a[0] - b[0])[0];
        if (!g || (g[0] > 0.02 && moves.length < 15)) { g = [0, { rel, n: 0 }]; moves.push(g[1]); }
        g[1].n += m.ni; part = moves.indexOf(g[1]) + 1;
      }
    }
    for (const g of m.groups) {
      if (!g.vis || g.count < 3) continue;
      if (g.map && g.map.a < 0.93) continue;                                      // a print
      if (g.opacity < 0.05) continue;
      const sub = idx.subarray(g.start, g.start + g.count);
      let c = g.map && g.map.c ? g.map.c.map((x) => x.toString(16).padStart(2, "0")).join("") : g.color;
      const cloth = m.bump || g.cloth || /bumper/i.test(m.names.join(" ")), seeing = g.opacity < 0.93;
      const [r8, g8, b8] = [0, 2, 4].map((k) => parseInt(c.slice(k, k + 2), 16));
      if (cloth && !seeing && b8 > 60 && b8 > 1.4 * r8) c = "a11a11";                // the cover: the alliance's colour, set by the replay
      const s = seeing ? +g.opacity.toFixed(2) : cloth ? 0.2 : +Math.min(1, Math.max(0, g.metal > 0.35 ? 0.62 + 0.38 * g.metal : (0.94 - g.rough) / 0.64 * 0.75)).toFixed(1);
      if (m.cols !== null) { const C = h.f32(m.cols, 3 * m.n); let x = [0, 0, 0]; for (const k of sub) for (let a = 0; a < 3; a++) x[a] += C[3 * k + a]; const k0 = new THREE.Color(`#${c}`), n = sub.length; c = new THREE.Color(k0.r * x[0] / n, k0.g * x[1] / n, k0.b * x[2] / n).getHexString(); }
      for (const inst of m.inst ? m.inst : [null]) {
        const W = inst ? M0.clone().multiply(M(inst)) : M0, flip = W.determinant() < 0, q = compact(local, sub), p = q.p, i = q.i;
        for (let k = 0; k < p.length; k += 3) v.set(p[k], p[k + 1], p[k + 2]).applyMatrix4(W).toArray(p, k);
        const size = Math.hypot(...box(p).size); if (size < 0.018) continue;
        if (flip) for (let k = 0; k < i.length; k += 3) { const t = i[k]; i[k] = i[k + 1]; i[k + 1] = t; }
        const w = weld(p, i, 1e-4); if (!w.i.length) continue;
        w.i = reduce(w.p, w.i, h.meshes.big ? 0.0015 : 0.0004, 0, ["Prune"]);
        const small = dropSmall(w, h.meshes.big ? 0.028 : 0.012); if (!small.i.length) continue;
        parts.push({ name: m.names[0], ...compact(small.p, small.i), c, s, m: part, two: g.two, see: seeing, g: seeing ? "clear" : "solid" });
      }
    }
  }
  const all = tris(parts);
  let sight = parts;
  if (h.year === 2026) sight = seen(parts, { rays: 32, floor: -0.35, far: 1.2 });
  else {                                                                            // seen in the driving pose or with the lift up
    for (const pose of [-1, 3]) {
      const posed = parts.map((q) => { if (pose < 0 || !q.m) return q; const T = moves[q.m - 1].rel[pose], p = new Float32Array(q.p.length); for (let k = 0; k < p.length; k += 3) v.fromArray(q.p, k).applyMatrix4(T).toArray(p, k); return { ...q, p, from: q }; });
      for (const q of posed) q.sight = null;
      seen(posed, { rays: 32, floor: -0.3, far: 1.2, mask: true });
      posed.forEach((q, k) => { if (!q.sight) return; const t = (parts[k].any ||= new Uint8Array(q.sight.length)); q.sight.forEach((x, j) => { if (x) t[j] = 1; }); });
    }
    sight = parts.map((q) => (q.any ? { ...q, ...compact(q.p, q.i.filter((_, k) => q.any[(k / 3) | 0])) } : q)).filter((q) => q.i.length);
  }
  const open = tris(sight), by = new Map();
  for (const q of sight) { const k = `${q.g}|${q.c}|${q.s}|${q.m}`; if (!by.has(k)) by.set(k, []); by.get(k).push(q); }
  const joined = [...by.values()].map((l) => { const n = l.reduce((s, q) => s + q.p.length, 0), p = new Float32Array(n), i = new Uint32Array(l.reduce((s, q) => s + q.i.length, 0)); let o = 0, j = 0; for (const q of l) { p.set(q.p, o); for (const k of q.i) i[j++] = k + o / 3; o += q.p.length; } return { ...l[0], ...weld(p, i, 1.5e-4) }; });
  let kept, err = 0.0007;
  for (;; err *= 1.3) {
    kept = joined.map((q) => { const w = dropSmall(q, 0.007 + 3 * err); w.i = reduce(w.p, w.i, q.see ? Math.min(0.002, err) : err, 0, ["Prune"]); return { ...w, ...compact(w.p, w.i) }; }).filter((q) => q.i.length);
    if (tris(kept) <= MAX || err > 0.02) break;
  }
  kept = kept.map((q) => ({ ...q, any: undefined, sight: undefined }));
  const solid = kept.filter((q) => !q.see), clear = kept.filter((q) => q.see), n3 = (x) => x.map((a) => +a.toFixed(4));
  const whole = box(Float32Array.from(solid.flatMap((q) => [...q.p]))), cover = solid.filter((q) => q.c === "a11a11"), bb = cover.length ? box(Float32Array.from(cover.flatMap((q) => [...q.p]))) : null;
  const meshes = [{ name: "solid", ...corners(solid, { ao: { rays: 36, far: 0.22, both: true } }), far: 9000, shade: 1800 }];
  if (clear.length) meshes.push({ name: "clear", ...corners(clear) });
  // the hopper's room, for the balls it carries
  const bins = h.bin.map((b) => { const c = [[b.x - b.length / 2, -b.width / 2], [b.x + b.length / 2, b.width / 2]].map(([x, y]) => [x * Math.cos(front) + y * Math.sin(front), -x * Math.sin(front) + y * Math.cos(front)]); return n3([Math.min(c[0][0], c[1][0]), Math.max(c[0][0], c[1][0]), Math.min(c[0][1], c[1][1]), Math.max(c[0][1], c[1][1]), b.y0, b.y0 + b.height]); });
  for (const b of bins) if (b[5] > whole.hi[2] + 0.03) { b[5] = whole.hi[2]; b[1] = Math.max(b[1], whole.hi[0] - 0.08); }   // a hopper no higher than the robot
  const qt = new THREE.Quaternion(), sc = new THREE.Vector3(), info = { team: h.team, year: h.year, name: h.name, lo: n3(whole.lo), hi: n3(whole.hi), bumper: bb && n3([...bb.lo, ...bb.hi]), nums, bins, cap: h.capacity, err: +err.toFixed(4) };
  if (h.pivot) info.pivot = n3(h.pivot);
  if (h.exit) { const { forward: x, side: y, up } = h.exit; info.exit = h.pivot ? n3([Math.hypot(x, y), up]) : n3([x * Math.cos(front) + y * Math.sin(front), -x * Math.sin(front) + y * Math.cos(front), up]); }
  if (h.year === 2025) {
    info.at = [0.42, 0.62, 0.92, 1.3, 1.95];                                       // heights of the scoring head (pieces2025.js) the poses belong to
    info.moves = moves.map((g) => [new THREE.Matrix4(), ...g.rel].map((T) => { T.decompose(v, qt, sc); return n3([v.x, v.y, v.z, qt.x, qt.y, qt.z, qt.w]); }));
  }
  const r = write(path.join(out, `${h.year}-${h.team}.bin`), meshes, info);
  const line = `${h.year}-${h.team} ${h.name} [${h.sources.cad ? "CAD" : h.donor ? "part CAD" : "drawn"}]: ${Math.round(all)} -> seen ${open} -> ${tris(kept)} (err ${(err * 1000).toFixed(1)} mm) ${(r.bytes / 1e6).toFixed(2)} MB ${JSON.stringify(r.tris)} front ${(front * 180 / Math.PI).toFixed(0)} pivot ${info.pivot || "-"} moves ${moves.length} nums ${nums.length} bumper ${info.bumper} box ${info.lo} ${info.hi} bins ${JSON.stringify(bins)}`;
  console.log(line); log.push(line);
}
