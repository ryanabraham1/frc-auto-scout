// CAD models: fetched, unpacked, and the material they are drawn with. The files are made by scripts/replay_models (its
// README has the format). A model that cannot be had is null, and the caller keeps the shapes it builds itself.
import * as THREE from "./three.js";
import { FIELDS, ROBOTS } from "./models/index.js";

export const fieldModel = (game) => FIELDS[game] || null;
export const robotModel = (game, team) => (ROBOTS[game] || {})[+team] || null;

/** The model in models/<name>.bin, or null (not there, cannot be read, or stopped by the signal). Never rejects. */
export async function loadModel(name, signal) {
  try {
    const r = await fetch(new URL(`./models/${name}.bin`, import.meta.url), { signal });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return unpack(await inflate(await r.arrayBuffer()));
  } catch (e) {
    if (!signal || !signal.aborted) console.warn(`replay3d: no CAD model ${name}, the built shapes are shown (${e.message})`);
    return null;
  }
}

// gzip, unless the server sent it as such and the browser has undone it
async function inflate(buf) {
  const b = new Uint8Array(buf);
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

const zig = (v) => (v >>> 1) ^ -(v & 1);
/** The file's bytes -> { ...head, meshes: [{ name, V, I, pal, position, normal, colour index, ao, part, index }] } */
export function unpack(buf) {
  const b = new Uint8Array(buf), n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + n)));
  if (head.v !== 1) throw new Error(`version ${head.v}`);
  for (const m of head.meshes) {
    const V = m.V, N = m.I[0] + m.I[1] + m.I[2];
    let o = 4 + n + m.at;
    m.position = new Float32Array(3 * V);
    for (let a = 0; a < 3; a++) for (let k = 0, v = 0; k < V; k++) {
      const j = o + a * V + k;
      v = (v + zig(b[j] | (b[j + 3 * V] << 8))) & 65535;
      m.position[3 * k + a] = m.lo[a] + (v / 65535) * m.span;
    }
    o += 6 * V;
    m.normal = new Float32Array(3 * V);
    for (let k = 0, x = 0, y = 0; k < V; k++) {
      x = ((x + b[o + k]) << 24) >> 24; y = ((y + b[o + V + k]) << 24) >> 24;
      let p = x / 127, q = y / 127; const z = 1 - Math.abs(p) - Math.abs(q);
      if (z < 0) { const t = p; p = (1 - Math.abs(q)) * (t < 0 ? -1 : 1); q = (1 - Math.abs(t)) * (q < 0 ? -1 : 1); }
      const l = 1 / Math.hypot(p, q, z);
      m.normal[3 * k] = p * l; m.normal[3 * k + 1] = q * l; m.normal[3 * k + 2] = z * l;
    }
    o += 2 * V;
    m.look = b.subarray(o, o + V); o += V;
    m.open = new Uint8Array(V);
    for (let k = 0, v = 0; k < V; k++) m.open[k] = v = (v + b[o + k]) & 255;
    o += V;
    m.part = m.parts ? b.subarray(o, o + V) : null; if (m.parts) o += V;
    m.index = V > 65535 ? new Uint32Array(N) : new Uint16Array(N);
    for (let k = 0, v = 0; k < N; k++) m.index[k] = v += zig(b[o + k] | (b[o + N + k] << 8) | (b[o + 2 * N + k] << 16));
  }
  return head;
}

/** One mesh of a model as a geometry with its colours (darker where little light gets to) and surfaces per vertex.
 *  coarse: the few triangles for a phone-size view, where the file has them. */
export function modelGeometry(m, { deep = 0.62, recolour = null, coarse = false } = {}) {
  const g = new THREE.BufferGeometry(), V = m.V, c = new Float32Array(3 * V), s = new Float32Array(V);
  const pal = m.pal.map(([hex, surf]) => [...new THREE.Color(`#${(recolour && recolour[hex]) || hex}`).toArray(), surf]);
  for (let k = 0; k < V; k++) {
    const p = pal[m.look[k]], a = 1 - deep * (1 - m.open[k] / 255);
    c[3 * k] = p[0] * a; c[3 * k + 1] = p[1] * a; c[3 * k + 2] = p[2] * a; s[k] = p[3];
  }
  g.setAttribute("position", new THREE.BufferAttribute(m.position, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(m.normal, 3));
  g.setAttribute("color", new THREE.BufferAttribute(c, 3));
  g.setAttribute("surf", new THREE.BufferAttribute(s, 1));
  if (m.part) g.setAttribute("part", new THREE.BufferAttribute(Float32Array.from(m.part), 1));
  g.setIndex(new THREE.BufferAttribute(m.index, 1));
  if (coarse && m.I[1]) g.setDrawRange(m.I[0], m.I[1]); else g.setDrawRange(0, m.I[0]);
  return g;
}

/** The mesh's shadow pass draws its few big triangles (the last of the index) instead of all of them. */
export function castCheaply(mesh, m) {
  if (!m.I[2]) return;
  const g = mesh.geometry, { start, count } = g.drawRange;
  mesh.onBeforeShadow = () => g.setDrawRange(m.I[0] + m.I[1], m.I[2]);
  mesh.onAfterShadow = () => g.setDrawRange(start, count);
}

/** surf, per vertex: 0 cloth and rubber, about 0.4 plastic, 1 bare metal; the same scale as the robots' (robots.js). */
export function surfaceMaterial() {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true });
  m.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute float surf; varying float vSurf;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\n  vSurf = surf;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vSurf;")
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = mix(0.94, 0.30, vSurf);")
      .replace("#include <metalnessmap_fragment>", "float metalnessFactor = 0.65 * smoothstep(0.5, 1.0, vSurf);");
  };
  m.customProgramCacheKey = () => "r3d-surface";
  return m;
}

/** The field's model into root; own: materials for its lit parts by name ("hubRim.red"), clear: the clear sheets'. */
export function addField(root, model, { clear, own = {} }) {
  const out = [];
  for (const m of model.meshes) {
    const solid = m.name === "solid", o = new THREE.Mesh(modelGeometry(m), own[m.name] || (solid ? surfaceMaterial() : clear));
    o.castShadow = o.receiveShadow = solid;
    if (solid) castCheaply(o, m);
    root.add(o); out.push(o);
  }
  return out;
}

/** A model's see-through sheets: surf is how much of the light behind it a sheet keeps back; uFade as clearMaterial. */
export function sheetMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true, uniforms: { uFade: { value: 1 } },
    vertexShader: `attribute vec3 color; attribute float surf; varying vec3 vN, vV, vC; varying float vA;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalMatrix * normal; vV = -mv.xyz; vC = color; vA = surf; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uFade; varying vec3 vN, vV, vC; varying float vA;
      void main() {
        float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
        f *= f; f *= f;
        gl_FragColor = vec4(mix(vC, vec3(0.8, 0.84, 0.9), 0.35 * f), uFade * min(0.9, vA * 0.6 + 0.3 * f));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
}

const A = new THREE.Vector3(), B = new THREE.Vector3(), P = new THREE.Quaternion(), Q = new THREE.Quaternion(), ONE = new THREE.Vector3(1, 1, 1);
/** Where a 2025 model's moving groups are with its scoring head z high, between the poses it was baked in; out: mat4s. */
export function movesAt(model, z, out) {
  const at = model.at; let k = 0;
  while (k < at.length - 2 && z > at[k + 1]) k++;
  const u = Math.min(1, Math.max(0, (z - at[k]) / (at[k + 1] - at[k])));
  model.moves.forEach((g, i) => {
    const a = g[k], b = g[k + 1];
    A.set(a[0], a[1], a[2]).lerp(B.set(b[0], b[1], b[2]), u);
    P.set(a[3], a[4], a[5], a[6]).slerp(Q.set(b[3], b[4], b[5], b[6]), u);
    out[i + 1].compose(A, P, ONE);
  });
}
