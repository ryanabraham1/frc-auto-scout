// Runs in a browser, in a copy of the frc-3d-sim project: builds that project's own robots (team CAD where it has it, its
// own models elsewhere), sets them in a driving pose and posts their plain geometry to robots.mjs.
import * as THREE from 'three';
import { SEASONS } from '../src/seasons';
import { PhysicsWorld, loadRapier } from '../src/engine/physics/world';
import { Robot, IDLE_COMMAND } from '../src/engine/robot/robot';
import { cloneConfig } from '../src/engine/robot/config';
import { FieldFrame } from '../src/engine/coords';
import { setRobotEnvironment } from '../src/engine/robot/models';
import { prepareCadModels, setCadModelsEnabled, setCadAnimationEnabled } from '../src/engine/robot/cadModels';
import { arenaEnvironment } from '../src/engine/render/arenaEnvironment';

const q = new URLSearchParams(location.search), only = q.get('only')?.split(',');
const say = (path: string, body: BodyInit) => fetch(path, { method: 'POST', body });
async function run() {
  const renderer = new THREE.WebGLRenderer(), pm = new THREE.PMREMGenerator(renderer);
  setRobotEnvironment(pm.fromScene(arenaEnvironment(), 0.04).texture);
  await prepareCadModels();
  setCadModelsEnabled(true); setCadAnimationEnabled(true);
  const R = await loadRapier();
  for (const year of [2026, 2025]) {
    const s = SEASONS.find((x) => x.year === year)!;
    for (const t of s.teamRobots ?? []) {
      const id = `${year}-${t.team}`;
      if (only && !only.includes(id)) continue;
      try { await say(`/raw/${id}`, robotOf(s, t, year)); } catch (e) { await say(`/log`, `${id} ${(e as Error).stack}`); }
    }
  }
  await say('/done', '');
}
function robotOf(s: any, t: any, year: number): Blob {
  const c = cloneConfig(t.config), scene = new THREE.Scene(), physics = new PhysicsWorld(R0!);
  const r = new Robot(physics, scene, new FieldFrame(0, 0), c, 'blue', 0, 1, { x: 0, y: 0, yaw: 0 }) as any;
  r.projectile = { radius: s.gamePiece.radius, airDamping: s.gamePiece.airDamping ?? 0.02 };
  s.configureRobot?.(r);
  r.body.setTranslation({ x: 0, y: 0.002, z: 0 }, false);
  r.enabled = true;
  // The side that is the front in the replay: where a 2026 robot takes FUEL in, where a 2025 robot scores
  let front = 0;
  if (year === 2026) front = c.intake.groundYaw !== undefined ? c.intake.groundYaw : c.intake.groundSide === 'front' ? 0 : Math.PI;
  const pose = (place: any, turret: number, n = 150) => {
    r.placeAnim = place; r.lastCommand = { ...IDLE_COMMAND }; r.lastShotAngle = 1.1; r.shooterPitch = 1.1; r.turretYaw = turret; r.held.length = 0;
    for (let k = 0; k < n; k++) r.syncVisual(1 / 30);
    r.visual.updateMatrixWorld(true);
  };
  const side = c.placement?.scoreSide === 'sides' ? 1 : 0;
  const L = (height: number, forward: number, level: number) => ({ height, forward, level, side, coral: true });
  const poses: [string, any, number][] = year === 2026 ? [['rest', null, front], ['turn', null, front + Math.PI / 2]]
    : [['rest', null, 0], ['L1', L(0.62, 0.55, 1), 0], ['L2', L(0.92, 0.6, 2), 0], ['L3', L(1.3, 0.6, 3), 0], ['L4', L(1.95, 0.6, 4), 0]];
  const meshes: any[] = [], chunks: ArrayBuffer[] = [];
  let at = 0;
  const put = (a: ArrayBufferView) => { const b = (a.buffer as ArrayBuffer).slice(a.byteOffset, a.byteOffset + a.byteLength), pad = (4 - (b.byteLength % 4)) % 4, o = at; chunks.push(b); if (pad) chunks.push(new ArrayBuffer(pad)); at += b.byteLength + pad; return o; };
  const list: THREE.Mesh[] = [];
  const inv = new THREE.Matrix4(), bumpers = new Set<THREE.Object3D>(r.parts?.get('bumpers') ?? []);
  let anchor: number[] | null = null;
  poses.forEach(([, place, yaw], k) => {
    pose(place, yaw, k ? 240 : 150);
    inv.copy(r.visual.matrixWorld).invert();
    if (year === 2025 && k === 4 && r.modelHeldAnchor) anchor = r.visual.worldToLocal(r.modelHeldAnchor.getWorldPosition(new THREE.Vector3())).toArray();
    if (!k) r.visual.traverseVisible((o: any) => { if (o.isMesh && !o.userData.heldGamePiece && o.geometry?.attributes.position) list.push(o); });
    list.forEach((o, i) => {
      (meshes[i] ??= { m: [], seen: [] }).m.push(new THREE.Matrix4().multiplyMatrices(inv, o.matrixWorld).toArray().map((v) => +v.toFixed(6)));
      let v = true; for (let p: THREE.Object3D | null = o; p; p = p.parent) if (!p.visible) v = false;
      meshes[i].seen.push(v);
    });
  });
  list.forEach((o: any, i) => {
    const g = o.geometry as THREE.BufferGeometry, P = g.attributes.position as any, n = P.count, p = new Float32Array(3 * n), v = new THREE.Vector3();
    for (let k = 0; k < n; k++) v.fromBufferAttribute(P, k).toArray(p, 3 * k);
    let ix = g.index ? Uint32Array.from(g.index.array as any) : Uint32Array.from({ length: n }, (_, k) => k);
    const mats = Array.isArray(o.material) ? o.material : [o.material], groups = Array.isArray(o.material) && g.groups.length ? g.groups : [{ start: 0, count: ix.length, materialIndex: 0 }];
    const col = (g.attributes.color as any) && mats[0].vertexColors ? g.attributes.color as any : null;
    let cols = 0; if (col) { const a = new Float32Array(3 * n); for (let k = 0; k < n; k++) { a[3 * k] = col.getX(k); a[3 * k + 1] = col.getY(k); a[3 * k + 2] = col.getZ(k); } cols = put(a); }
    if (o.isInstancedMesh) { meshes[i].inst = []; const m4 = new THREE.Matrix4(); for (let k = 0; k < o.count; k++) { o.getMatrixAt(k, m4); meshes[i].inst.push(m4.toArray()); } }
    const names: string[] = []; let bump = false; for (let q2: THREE.Object3D | null = o; q2 && q2 !== r.visual; q2 = q2.parent) { names.push(q2.name || q2.type); if (bumpers.has(q2)) bump = true; }
    Object.assign(meshes[i], { names, bump, n, at: put(p), ix: put(ix), ni: ix.length, cols: col ? cols : null, fuel: !!(o.userData.fuelBin || o.userData.setFuelCount),
      groups: groups.map((q3: any) => { const m = mats[q3.materialIndex ?? 0] ?? mats[0]; return { start: q3.start, count: Math.min(q3.count, ix.length - q3.start), color: m.color?.getHexString() ?? 'ffffff', rough: m.roughness ?? 0.8, metal: m.metalness ?? 0, opacity: m.transparent ? m.opacity : 1, map: m.map ? mean(m.map) : null, cloth: !!m.bumpMap, two: m.side === THREE.DoubleSide, em: m.emissive?.getHexString?.(), ei: m.emissiveIntensity, vis: m.visible !== false, name: m.name }; }) });
  });
  const head = { id: `${year}-${t.team}`, name: t.name, model: c.model, year, team: t.team, front, anchor, turret: !!c.launcher?.turret, frame: [c.frameLength, c.frameWidth, c.bumperThickness, c.bumperBottom, c.bumperTop, c.height],
    source: t.source, sources: { cad: !!r.visual.getObjectByName(`cad-${c.model}`) }, donor: false, scoreSide: c.placement?.scoreSide ?? null, bin: r.fuelPiles?.map((f: any) => f.userData.fuelBin).filter(Boolean) ?? [], keepouts: r.visual.userData.fuelKeepouts ?? null, poses: poses.map((p) => p[0]), capacity: c.hopperCapacity, exit: r.launcherExit?.() ?? null, tp: r.turret ? r.turret.position.toArray() : null, meshes };
  r.visual.traverse((o: any) => { if (o.userData.cadDonor) head.donor = true; });
  const j = new TextEncoder().encode(JSON.stringify(head)), n4 = new Uint32Array([j.length]), pad = new Uint8Array((4 - (j.length % 4)) % 4);
  physics.world.free();
  return new Blob([n4, j, pad, ...chunks]);
}
// the mean colour of a picture, and how much of it is there
function mean(t: any): any {
  try {
    const im = t.image; if (!im || !im.width) return null;
    const c = document.createElement('canvas'); c.width = c.height = 32; const g = c.getContext('2d')!;
    if (im.data) return { a: 1, c: null };
    g.drawImage(im, 0, 0, 32, 32); const d = g.getImageData(0, 0, 32, 32).data; let a = 0, x = [0, 0, 0];
    for (let k = 0; k < d.length; k += 4) { a += d[k + 3]; for (let i = 0; i < 3; i++) x[i] += d[k + i] * d[k + 3]; }
    return { a: a / (255 * 1024), c: a ? x.map((v) => Math.round(v / a)) : [0, 0, 0] };
  } catch { return null; }
}
let R0: any = null;
loadRapier().then((x) => { R0 = x; return run(); }).catch((e) => say('/log', `FAILED ${e.stack}`).then(() => say('/done', '')));
