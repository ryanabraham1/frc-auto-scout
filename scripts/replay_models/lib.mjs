// Shared by field.mjs and robots.mjs: reads a glb into plain parts, throws away what nobody sees, reduces the rest,
// shades it a little (ambient occlusion per vertex) and writes the small file the replay's models.js reads.
// A part: { name, p: Float32Array xyz, i: Uint32Array, c: "#rrggbb", s: surface 0..1, g: group name, m: moving part }
import fs from "node:fs";
import zlib from "node:zlib";
import { NodeIO } from "@gltf-transform/core";
import { ALL_EXTENSIONS } from "@gltf-transform/extensions";
import { MeshoptDecoder, MeshoptSimplifier, MeshoptEncoder } from "meshoptimizer";
import * as THREE from "three";
import { MeshBVH } from "three-mesh-bvh";
await Promise.all([MeshoptDecoder.ready, MeshoptSimplifier.ready, MeshoptEncoder.ready]);
MeshoptSimplifier.useExperimentalFeatures = true;

export async function readGlb(file) {
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ "meshopt.decoder": MeshoptDecoder });
  const doc = await io.read(file), out = [];
  const named = (n) => { let k = n; while (k && (!k.getName() || /^occurrence|^mesh_|^</.test(k.getName()))) k = k.getParentNode(); return k?.getName() ?? ""; };
  const v = new THREE.Vector3();
  for (const n of doc.getRoot().listNodes()) {
    const mesh = n.getMesh();
    if (!mesh) continue;
    const path = []; for (let k = n; k; k = k.getParentNode()) path.push(k.getName());
    const m = new THREE.Matrix4().fromArray(n.getWorldMatrix()), flip = m.determinant() < 0;
    for (const pr of mesh.listPrimitives()) {
      const P = pr.getAttribute("POSITION"), N = P.getCount(), p = new Float32Array(N * 3), a = [];
      for (let k = 0; k < N; k++) { P.getElement(k, a); v.fromArray(a).applyMatrix4(m).toArray(p, k * 3); }
      const ix = pr.getIndices(), i = ix ? Uint32Array.from(ix.getArray()) : Uint32Array.from({ length: N }, (_, k) => k);
      if (flip) for (let k = 0; k < i.length; k += 3) { const t = i[k]; i[k] = i[k + 1]; i[k + 1] = t; }
      out.push({ name: named(n), path: path.join("/"), p, i, rgba: pr.getMaterial()?.getBaseColorFactor() ?? [1, 1, 1, 1] });
    }
  }
  return out;
}

export function box(p) {
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let k = 0; k < p.length; k++) { const a = k % 3; if (p[k] < lo[a]) lo[a] = p[k]; if (p[k] > hi[a]) hi[a] = p[k]; }
  return { lo, hi, size: hi.map((v, a) => v - lo[a]), mid: hi.map((v, a) => (v + lo[a]) / 2) };
}

// points nearer than tol become one; empty triangles go
export function weld(p, i, tol = 1e-4) {
  const map = new Map(), re = new Uint32Array(p.length / 3), q = [];
  for (let k = 0; k < re.length; k++) {
    // 18 bits each for x and y, 16 for z: exact in a double for +-13 m, +-3.2 m at the usual 1e-4
    const key = ((Math.round(p[3 * k] / tol) + 131072) * 262144 + Math.round(p[3 * k + 1] / tol) + 131072) * 65536 + Math.round(p[3 * k + 2] / tol) + 32768;
    let j = map.get(key);
    if (j === undefined) { j = q.length / 3; map.set(key, j); q.push(p[3 * k], p[3 * k + 1], p[3 * k + 2]); }
    re[k] = j;
  }
  const o = [];
  for (let k = 0; k < i.length; k += 3) { const a = re[i[k]], b = re[i[k + 1]], c = re[i[k + 2]]; if (a !== b && b !== c && a !== c) o.push(a, b, c); }
  return { p: Float32Array.from(q), i: Uint32Array.from(o) };
}
export function compact(p, i) {
  const re = new Int32Array(p.length / 3).fill(-1), q = [], o = new Uint32Array(i.length);
  for (let k = 0; k < i.length; k++) { const a = i[k]; if (re[a] < 0) { re[a] = q.length / 3; q.push(p[3 * a], p[3 * a + 1], p[3 * a + 2]); } o[k] = re[a]; }
  return { p: Float32Array.from(q), i: o };
}
// err in metres; never fewer than n triangles
export function reduce(p, i, err, n = 0, flags = []) {
  if (i.length < 12) return i;
  return MeshoptSimplifier.simplify(i, p, 3, Math.floor(n) * 3, err, ["ErrorAbsolute", ...flags])[0];
}
export const tris = (parts) => parts.reduce((s, q) => s + q.i.length / 3, 0);

// pieces of a part that hang together; those smaller across than d are dropped
export function dropSmall(q, d) {
  const n = q.p.length / 3, up = Int32Array.from({ length: n }, (_, k) => k), f = (a) => { while (up[a] !== a) a = up[a] = up[up[a]]; return a; };
  for (let k = 0; k < q.i.length; k += 3) { const a = f(q.i[k]); up[f(q.i[k + 1])] = a; up[f(q.i[k + 2])] = a; }
  const b = new Map();
  for (let k = 0; k < n; k++) { const r = f(k); let o = b.get(r); if (!o) b.set(r, (o = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9])); for (let a = 0; a < 3; a++) { const v = q.p[3 * k + a]; if (v < o[a]) o[a] = v; if (v > o[a + 3]) o[a + 3] = v; } }
  const ok = new Map([...b].map(([r, o]) => [r, Math.hypot(o[3] - o[0], o[4] - o[1], o[5] - o[2]) >= d]));
  const o = []; for (let k = 0; k < q.i.length; k += 3) if (ok.get(f(q.i[k]))) o.push(q.i[k], q.i[k + 1], q.i[k + 2]);
  return { ...q, ...compact(q.p, Uint32Array.from(o)) };
}

function bvhOf(parts) {
  const P = [], owner = []; let n = 0;
  for (const q of parts) n += q.i.length;
  const p = new Float32Array(n * 3); let o = 0;
  parts.forEach((q, k) => { for (let j = 0; j < q.i.length; j++) { const a = q.i[j]; p[o++] = q.p[3 * a]; p[o++] = q.p[3 * a + 1]; p[o++] = q.p[3 * a + 2]; if (j % 3 === 0) owner.push(k); } });
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(p, 3));
  return new MeshBVH(g, { targetLeafSize: 8 });
}
const DIRS = (n) => Array.from({ length: n }, (_, k) => { const z = 1 - (2 * k + 1) / n, r = Math.sqrt(1 - z * z), a = k * 2.399963; return new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), z); });
// mask: marks them (part.sight) instead of dropping the others, so that several poses can be looked at.
// Triangles from which no way leads out: the inside of tubes, screws behind plates. solid: what blocks the view.
// floor: ways steeper down than this are not looked along (nobody looks from under the carpet)
export function seen(parts, { rays = 48, floor = -0.25, far = 6, mask = false } = {}) {
  const solid = parts.filter((q) => !q.see), bvh = bvhOf(solid), dirs = DIRS(rays).filter((d) => d.z > floor);
  const spot = new THREE.Vector3(), ray = new THREE.Ray(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3(), e = new THREE.Vector3();
  return parts.map((q) => {
    if (q.see) return q;
    if (mask) q.sight ||= new Uint8Array(q.i.length / 3);
    const o = [], T = (v, k) => v.fromArray(q.p, 3 * k); let last = 0;
    for (let k = 0; k < q.i.length; k += 3) {
      T(a, q.i[k]); T(b, q.i[k + 1]); T(c, q.i[k + 2]);
      n.subVectors(b, a).cross(e.subVectors(c, a)); if (n.lengthSq() < 1e-18) continue; n.normalize();
      const big = Math.max(a.distanceTo(b), b.distanceTo(c), a.distanceTo(c)) > 0.12;
      const spots = big ? [[0.34, 0.33, 0.33], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.45, 0.45, 0.1], [0.1, 0.45, 0.45], [0.45, 0.1, 0.45]] : [[0.34, 0.33, 0.33]];
      let ok = false;
      for (const s of spots) {
        ray.origin.set(0, 0, 0).addScaledVector(a, s[0]).addScaledVector(b, s[1]).addScaledVector(c, s[2]); spot.copy(ray.origin);
        // the way that led out of the last triangle first: its neighbour mostly sees out the same way
        for (let t = -1; t < dirs.length; t++) { const d = t < 0 ? dirs[last] : dirs[t]; const u = d.dot(n); if (q.two ? Math.abs(u) < 0.08 : u < 0.08) continue; ray.direction.copy(d); ray.origin.copy(spot).addScaledVector(n, u < 0 ? -4e-4 : 4e-4); if (!bvh.raycastFirst(ray, THREE.DoubleSide, 0, far)) { ok = true; if (t >= 0) last = t; break; } }
        if (ok) break;
      }
      if (ok) { o.push(q.i[k], q.i[k + 1], q.i[k + 2]); if (mask) q.sight[k / 3] = 1; }
    }
    if (mask) return q;
    return { ...q, ...compact(q.p, Uint32Array.from(o)) };
  }).filter((q) => q.i.length);
}

// Triangles of one group -> corners with a normal each: smooth over edges flatter than `crease` degrees, sharp over others
export function corners(parts, { crease = 38, ao = null } = {}) {
  const bvh = ao && bvhOf(parts.filter((q) => !q.see)), dirs = ao && DIRS(ao.rays ?? 40), cosc = Math.cos((crease * Math.PI) / 180);
  const out = { p: [], n: [], c: [], a: [], m: [], i: [] }, pal = new Map();
  const ray = new THREE.Ray(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), e = new THREE.Vector3();
  for (const q of parts) {
    const w = weld(q.p, q.i, 2e-4), F = w.i.length / 3, fn = new Float32Array(F * 3), at = Array.from({ length: w.p.length / 3 }, () => []);
    const key = `${q.c}|${q.s}`; if (!pal.has(key)) pal.set(key, pal.size);
    for (let f = 0; f < F; f++) {
      a.fromArray(w.p, 3 * w.i[3 * f]); b.fromArray(w.p, 3 * w.i[3 * f + 1]); c.fromArray(w.p, 3 * w.i[3 * f + 2]);
      b.sub(a).cross(c.sub(a)).toArray(fn, 3 * f);                                    // as long as twice the area
      for (let k = 0; k < 3; k++) at[w.i[3 * f + k]].push(f);
    }
    const made = new Map();
    for (let f = 0; f < F; f++) for (let k = 0; k < 3; k++) {
      const v = w.i[3 * f + k], nx = fn[3 * f], ny = fn[3 * f + 1], nz = fn[3 * f + 2], l = Math.hypot(nx, ny, nz) || 1;
      let sx = 0, sy = 0, sz = 0;
      for (const g of at[v]) { const x = fn[3 * g], y = fn[3 * g + 1], z = fn[3 * g + 2], h = Math.hypot(x, y, z) || 1; if ((x * nx + y * ny + z * nz) / (h * l) >= cosc) { sx += x; sy += y; sz += z; } }
      const h = Math.hypot(sx, sy, sz) || 1; sx /= h; sy /= h; sz /= h;
      const id = `${v},${Math.round(sx * 40)},${Math.round(sy * 40)},${Math.round(sz * 40)}`;
      let j = made.get(id);
      if (j === undefined) {
        j = out.c.length; made.set(id, j);
        out.p.push(w.p[3 * v], w.p[3 * v + 1], w.p[3 * v + 2]); out.n.push(sx, sy, sz); out.c.push(pal.get(key)); out.m.push(q.m || 0);
        let open = 1;
        if (bvh) {
          // looked at a little inside the face, so that a corner touching the next part does not turn the whole face dark
          e.set(0, 0, 0); for (let t = 0; t < 3; t++) { b.fromArray(w.p, 3 * w.i[3 * f + t]); e.addScaledVector(b, 1 / 3); }
          a.fromArray(w.p, 3 * v); const d = a.distanceTo(e), u = Math.min(0.35, 0.03 / (d + 1e-6)) + 0.08;
          open = 0;
          for (const w of ao.both ? [1, -1] : [1]) {                                      // both: a sheet with one side in the file is seen from either
          ray.origin.copy(a).lerp(e, u); ray.origin.x += w * sx * 1e-3; ray.origin.y += w * sy * 1e-3; ray.origin.z += w * sz * 1e-3;
          let s = 0, t = 0;
          for (const r of dirs) { const g = w * (r.x * sx + r.y * sy + r.z * sz); if (g < 0.1) continue; t += g; ray.direction.copy(r); const x = bvh.raycastFirst(ray, THREE.DoubleSide, 0, ao.far ?? 0.35); s += g * (x ? 0.7 * (x.distance / (ao.far ?? 0.35)) : 1); }
          open = Math.max(open, t ? s / t : 1);
          }
        }
        out.a.push(open);
      }
      out.i.push(j);
    }
  }
  return { ...out, pal: [...pal.keys()].map((k) => { const [c, s] = k.split("|"); return [c, +(+s).toFixed(2)]; }) };
}

const oct = (x, y, z) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const t = a; a = (1 - Math.abs(b)) * (t < 0 ? -1 : 1); b = (1 - Math.abs(t)) * (b < 0 ? -1 : 1); } return [Math.round(a * 127), Math.round(b * 127)]; };
// meshes: { name, ...corners(), shade: triangles for the shadow pass (0 = the mesh itself) , extra }
export function write(file, meshes, info = {}) {
  const head = { v: 1, ...info, meshes: [] }, chunks = []; let at = 0;
  const put = (u8) => { chunks.push(Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength)); at += u8.byteLength; };
  for (const q of meshes) {
    let P = Float32Array.from(q.p), N = q.c.length, idx = Uint32Array.from(q.i);
    // coarser ones for far away and for the shadow, each moving part for itself
    const coarse = (n) => {
      const by = new Map(), o = [];
      for (let k = 0; k < idx.length; k += 3) { const m = q.m[idx[k]]; if (!by.has(m)) by.set(m, []); by.get(m).push(idx[k], idx[k + 1], idx[k + 2]); }
      for (const l of by.values()) for (const v of MeshoptSimplifier.simplifySloppy(Uint32Array.from(l), P, 3, null, Math.max(8, Math.round((n * l.length) / idx.length)) * 3, 1)[0]) o.push(v);
      return Uint32Array.from(o);
    };
    const far = q.far && idx.length / 3 > q.far * 1.5 ? coarse(q.far) : null;
    let shade = q.shade ? coarse(q.shade) : new Uint32Array(0);
    const [re, un] = MeshoptEncoder.reorderMesh(idx, true, true);                  // idx is changed in place: near points near each other in the file
    const V = un, inv = new Uint32Array(N).fill(0xffffffff);
    for (let k = 0; k < re.length; k++) if (re[k] !== 0xffffffff) inv[re[k]] = k;
    const map = (x) => Uint32Array.from(x, (k) => re[k]);
    shade = map(shade); const farI = far ? map(far) : new Uint32Array(0);
    const b = box(P), span = Math.max(...b.size) || 1, u = new Uint16Array(V * 3), nn = new Int8Array(V * 2), c = new Uint8Array(V), a = new Uint8Array(V), m = new Uint8Array(V);
    for (let k = 0; k < V; k++) {
      const j = inv[k];
      for (let t = 0; t < 3; t++) u[t * V + k] = Math.round(((P[3 * j + t] - b.lo[t]) / span) * 65535);
      const [x, y] = oct(q.n[3 * j], q.n[3 * j + 1], q.n[3 * j + 2]); nn[k] = x; nn[V + k] = y;
      c[k] = q.c[j]; a[k] = Math.round(255 * Math.min(1, q.a[j])); m[k] = q.m[j];
    }
    const all = new Uint32Array(idx.length + farI.length + shade.length); all.set(idx); all.set(farI, idx.length); all.set(shade, idx.length + farI.length);
    // differences to the one before, low and high bytes apart: gzip then finds the pattern
    const d16 = (x, stride) => { const n = x.length, lo = new Uint8Array(n), hi = new Uint8Array(n); for (let k = n - 1; k >= 0; k--) { const d = x[k] - (k % stride ? x[k - 1] : 0), z = ((d << 1) ^ (d >> 31)) & 0x1ffff; lo[k] = z & 255; hi[k] = (z >> 8) & 255; if (z > 65535) throw new Error("jump too far"); } return [lo, hi]; };
    // positions wrap round at 16 bits
    const pz = new Uint8Array(V * 6); for (let k = 0; k < 3 * V; k++) { let d = (u[k] - (k % V ? u[k - 1] : 0)) & 65535; if (d > 32767) d -= 65536; const z = ((d << 1) ^ (d >> 31)) & 65535; pz[k] = z & 255; pz[3 * V + k] = z >> 8; }
    const nz = new Uint8Array(V * 2); for (let k = 0; k < 2 * V; k++) nz[k] = (nn[k] - (k % V ? nn[k - 1] : 0)) & 255;
    const az = new Uint8Array(V); for (let k = 0; k < V; k++) az[k] = (a[k] - (k ? a[k - 1] : 0)) & 255;
    const iz = new Uint8Array(all.length * 3); for (let k = 0; k < all.length; k++) { const d = all[k] - (k ? all[k - 1] : 0), z = (d << 1) ^ (d >> 31); iz[k] = z & 255; iz[all.length + k] = (z >> 8) & 255; iz[2 * all.length + k] = (z >> 16) & 255; }
    head.meshes.push({ name: q.name, V, I: [idx.length, farI.length, shade.length], at, lo: b.lo.map((v) => +v.toFixed(5)), span: +span.toFixed(5), pal: q.pal, parts: q.m.some((v) => v) ? 1 : 0, ...(q.extra || {}) });
    put(pz); put(nz); put(c); put(az); if (q.m.some((v) => v)) put(m); put(iz);
  }
  const j = Buffer.from(JSON.stringify(head)), n = Buffer.alloc(4); n.writeUInt32LE(j.length);
  const raw = Buffer.concat([n, j, ...chunks]), gz = zlib.gzipSync(raw, { level: 9 });
  fs.writeFileSync(file, gz);
  return { file, bytes: gz.length, raw: raw.length, tris: Object.fromEntries(head.meshes.map((m) => [m.name, [m.I[0] / 3, m.I[1] / 3, m.I[2] / 3, m.V]])) };
}
