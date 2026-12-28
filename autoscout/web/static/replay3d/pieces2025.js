// 2025: the CORAL and ALGAE that were scored. Everything here is a function of the match time alone, so a seek shows the
// same picture as playing there.
//
// Measured: which robot scored what, and when (autoscout's credit); for a CORAL the branch it is on (the official map),
// and, where a camera saw it land, the moment. Drawn, not measured: the elevator going up, the short hop from the robot
// to the branch, the ALGAE's arc and where in the NET it lies. A CORAL whose branch is not known is not put on one: it
// only counts, and says so above the REEF. ALGAE waiting on the REEF and pieces on the carpet are not tracked, not drawn.
import * as THREE from "./three.js";
import { poseAt } from "./sim.js";
import { branchAt, netAt, processorAt, REEF, CORAL_LEN, CORAL_R, ALGAE_R, NET_Z, NET_L } from "./field2025.js";
import { rng } from "./look.js";

const RISE = 0.7, HOP = 0.28, FALL = 0.6, REST = 0.42, NEAR = 2.3, POP = 1.9;   // s, s, s, m, m, s
const LIFT = { L4: 1.95, L3: 1.3, L2: 0.92, L1: 0.62, net: 1.95, processor: 0.45 };
const ease = (u) => { u = Math.min(1, Math.max(0, u)); return u * u * (3 - 2 * u); };

function popTexture(text, css, sure) {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = 320; c.height = 72;
  g.fillStyle = "rgba(12,14,18,0.88)"; g.strokeStyle = css; g.lineWidth = 5; g.setLineDash(sure ? [] : [14, 9]);
  g.beginPath(); g.roundRect(4, 4, 312, 64, 18); g.fill(); g.stroke();
  g.fillStyle = "#fff"; g.font = "700 36px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 160, 38, 294);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function buildPieces(D, scene) {
  const fps = D.fps, R = rng(2025), pieces = D.raw.pieces || [];
  const lathe = new THREE.LatheGeometry([[2 * 0.0254, -0.5], [CORAL_R, -0.5], [CORAL_R, 0.5], [2 * 0.0254, 0.5], [2 * 0.0254, -0.5]].map(([x, y]) => new THREE.Vector2(x, y * CORAL_LEN)), 18);
  const n = Math.max(1, pieces.length), mk = (g, m) => { const o = new THREE.InstancedMesh(g, m, n); o.frustumCulled = false; o.castShadow = o.receiveShadow = true; o.count = 0; o.instanceMatrix.setUsage(THREE.DynamicDrawUsage); scene.add(o); return o; };
  const coral = mk(lathe, new THREE.MeshStandardMaterial({ color: 0xf3f1ea, roughness: 0.55, side: THREE.DoubleSide }));
  const algae = mk(new THREE.IcosahedronGeometry(ALGAE_R, 3), new THREE.MeshStandardMaterial({ color: 0x2fae9b, roughness: 0.75 }));
  const Y = new THREE.Vector3(0, 1, 0), M4 = new THREE.Matrix4(), one = new THREE.Vector3(1, 1, 1), size = new THREE.Vector3(), q0 = new THREE.Quaternion(), q = new THREE.Quaternion(), p0 = new THREE.Vector3(), p1 = new THREE.Vector3();
  const inNet = { red: 0, blue: 0 }, unknown = { red: 0, blue: 0 };
  const list = pieces.map((e) => {
    const L = e.kind[0] === "L", o = { ...e, coral: L }, T = e.slot && !D.absent[e.slot] ? D.tracks[e.slot] : null, pose = T && poseAt(D, e.slot, e.f);
    let spot;
    if (L && e.branch) { const b = branchAt(e.al, e.branch, e.kind); o.to = new THREE.Vector3(...b.p); o.q = new THREE.Quaternion().setFromUnitVectors(Y, new THREE.Vector3(...b.axis)); spot = b.p; }
    else if (L) spot = [...REEF[e.al], 1.9 + 0.22 * (unknown[e.al]++ % 3)];
    else if (e.kind === "net") {
      const [x, y] = netAt(e.al), k = inNet[e.al]++, layer = Math.floor(k / 14);
      spot = [x + ((k % 2) - 0.5) * 0.52 + (R() - 0.5) * 0.08, y - NET_L / 2 + 0.3 + (Math.floor((k * 5) % 14 / 2) + 0.5) * ((NET_L - 0.6) / 7), NET_Z + ALGAE_R + layer * 0.34];
      o.to = new THREE.Vector3(...spot); o.q = q0;
    } else { const [x, y] = processorAt(e.al); spot = [x, y + (e.al === "blue" ? -0.2 : 0.2), 0.43]; o.to = new THREE.Vector3(...spot); o.q = q0; }
    // the robot is drawn placing it only when it was seen there
    const base = L ? REEF[e.al] : e.kind === "net" ? [netAt(e.al)[0], pose ? pose.y : 0] : processorAt(e.al);
    o.by = pose && !pose.ns && pose.vis > 0.5 && Math.hypot(pose.x - base[0], pose.y - base[1]) < NEAR ? e.slot : null;
    o.aim = L && o.to ? [o.to.x, o.to.y] : base;
    const team = e.slot ? D.robots[e.slot].team : null;
    const what = L ? e.kind : e.kind === "net" ? "Net" : "Processor";
    o.pop = { at: new THREE.Vector3(spot[0], spot[1], spot[2] + 0.42), text: `${what}${team ? ` · ${team}` : e.kind === "net" ? " · human player" : ""}${L && !e.branch ? " · branch ?" : ""}`, sure: !L || e.seen };
    return o;
  });
  // one popup per piece, made when first shown
  const sprites = list.map((o) => { const s = new THREE.Sprite(new THREE.SpriteMaterial({ depthTest: false, transparent: true, opacity: 0 })); s.visible = false; s.scale.set(0.98, 0.22, 1); s.renderOrder = 11; s.position.copy(o.pop.at); scene.add(s); return s; });
  const bySlot = {};
  for (const o of list) if (o.by) (bySlot[o.by] || (bySlot[o.by] = [])).push(o);

  return {
    list,
    // where each robot turns to while it places (sim.js computeHeadings takes them as launches)
    aims: list.filter((o) => o.by).map((o) => ({ src: o.by, lf: o.f, tx: o.aim[0], ty: o.aim[1] })),
    /** the height of a robot's scoring head at frame t */
    head(slot, t) {
      let z = REST;
      for (const o of bySlot[slot] || []) {
        const s = (t - o.f) / fps;
        if (s < -RISE || s > FALL) continue;
        z = Math.max(z, REST + (LIFT[o.kind] - REST) * (s < 0 ? ease(1 + s / RISE) : ease(1 - s / FALL)));
      }
      return z;
    },
    /** how many of each a robot has scored by frame t */
    tally: (slot, t) => list.reduce((a, o) => { if (o.slot === slot && o.f <= t) o.coral ? a.coral++ : a.algae++; return a; }, { coral: 0, algae: 0 }),
    count(al, t) { const a = { L4: 0, L3: 0, L2: 0, L1: 0, net: 0, processor: 0 }; for (const o of list) if (o.al === al && o.f <= t) a[o.kind]++; return a; },
    update(t, poses) {
      let nc = 0, na = 0;
      list.forEach((o, i) => {
        const s = (t - o.f) / fps, mesh = o.coral ? coral : algae, pop = sprites[i];
        // the popup over the place
        pop.visible = s >= 0 && s < POP;
        if (pop.visible) {
          if (!pop.material.map) { pop.material.map = popTexture(o.pop.text, o.al === "red" ? "#e5484d" : "#4a86ff", o.pop.sure); pop.material.needsUpdate = true; }
          pop.material.opacity = Math.min(1, s / 0.12, (POP - s) / 0.4); pop.position.z = o.pop.at.z + 0.16 * ease(s / POP);
        }
        if (!o.to) return;
        const air = o.kind === "net" ? 0.75 : HOP, t0 = o.by ? -air : 0;    // it leaves the robot so that it is there at its time
        if (s < (o.by ? -RISE - 0.25 : 0) || (o.kind === "processor" && s > 0.35)) return;
        size.copy(one);
        if (o.by && s < 0) {
          const p = poses[o.by], c = Math.cos(p.h), sn = Math.sin(p.h), z = this.head(o.by, Math.min(t, o.f + t0 * fps));
          p0.set(p.x + 0.24 * c, p.y + 0.24 * sn, z + 0.03); q.setFromAxisAngle(p1.set(0, 0, 1), p.h).multiply(new THREE.Quaternion().setFromAxisAngle(p1.set(0, 0, 1), -Math.PI / 2));
          const u = s < t0 ? 0 : ease(1 - s / t0);
          p0.lerp(o.to, u); if (o.kind === "net") p0.z += 1.1 * 4 * u * (1 - u);
          q.slerp(o.q, u); size.setScalar(ease((s + RISE + 0.25) / 0.2));
        } else { p0.copy(o.to); q.copy(o.q); if (!o.by) size.setScalar(0.4 + 0.6 * ease(s / 0.25)); }
        if (o.kind === "processor" && s > 0) size.setScalar(1 - ease(s / 0.35));
        M4.compose(p0, q, size.x > 0 ? size : size.setScalar(1e-3));
        mesh.setMatrixAt(o.coral ? nc++ : na++, M4);
      });
      coral.count = nc; algae.count = na;
      coral.instanceMatrix.needsUpdate = algae.instanceMatrix.needsUpdate = true;
    },
  };
}
