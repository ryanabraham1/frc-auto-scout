// Detector training frames from the FRC 3D sim, with exact labels.
//
// An all-AI sim match is rendered the way an event's broadcast shows it (the wide shot and the corner
// cameras, through that event's solved cameras: scripts/sim/cameras.py). Every EVERY seconds of match
// one still is saved under new, random lighting, and for each robot in each view the sim says exactly
// which pixels show it: its visible box, and how much of the robot is hidden behind something.
//
// usage: node simdata.mjs CAMS.json OUT_DIR [season]
//   env: URL (the sim's dev server, default http://localhost:5199/?worker=0), CHROME, SEED, EVERY (0.5),
//        MAX_FRAMES, LOOK=fixed (one random lighting for the whole match instead of one per frame)
// needs: playwright-core (npm i playwright-core), and the sim running (npm run dev -- --port 5199).
// out:   OUT_DIR/frames/NNNNN.jpg and OUT_DIR/labels.json (scripts/build_robot_dataset_sim.py reads it)
import { chromium } from 'playwright-core';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const [camsPath, out, seasonId = '2026-rebuilt'] = process.argv.slice(2);
const every = Number(process.env.EVERY ?? 0.5);
const seed = Number(process.env.SEED ?? 1);
mkdirSync(`${out}/frames`, { recursive: true });
const cams = JSON.parse(readFileSync(camsPath, 'utf8'));
const url = process.env.URL ?? 'http://localhost:5199/?worker=0';
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--disable-background-timer-throttling'],
});
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
const problems = [];
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
await page.goto(url);
await page.waitForSelector('[data-k="season"]');
await page.selectOption('[data-k="season"]', seasonId);
await page.waitForTimeout(400);
await page.click('[data-page="solo"]');
if (await page.$('[data-routine-sel]')) await page.selectOption('[data-routine-sel]', { index: 0 });
// a different set of real teams' robots each match (ROBOTS=id,id,... to choose; the seed picks otherwise)
if (await page.$('[data-ptab="ai"]')) {
  await page.click('[data-ptab="ai"]');
  const slots = await page.$$eval('[data-opp-arch][data-choice="auto"], [data-ally-arch][data-choice="auto"]',
    (els) => els.map((e) => (e.dataset.oppArch ? ['opp', e.dataset.oppArch] : ['ally', e.dataset.allyArch])));
  const ids = await page.$$eval(`[data-opp-arch="1"]`, (els) => els.map((e) => e.dataset.choice).filter((c) => c !== 'auto'));
  let rs = (seed * 2654435761) >>> 0;
  const rnd = () => { rs = (Math.imul(rs, 1664525) + 1013904223) >>> 0; return rs / 4294967296; };
  const pick = process.env.ROBOTS ? process.env.ROBOTS.split(',') : ids.map((id) => [rnd(), id]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  for (const [i, [kind, station]] of slots.entries()) {
    const choice = pick[i % pick.length];
    if (ids.includes(choice)) await page.click(`[data-${kind}-arch="${station}"][data-choice="${choice}"]`);
  }
  await page.click('[data-ptab="match"]');
}
const manual = await page.$('[data-toggle="manualAuto"]');
if (manual && await manual.evaluate((e) => e.classList.contains('on') || e.getAttribute('aria-pressed') === 'true')) await manual.click();
await page.click('[data-k="start"]');
await page.waitForFunction(() => !!window.game, null, { timeout: 120000 });
await page.waitForTimeout(4000);

const info = await page.evaluate(({ cams, every, seed, fixedLook }) => {
  const g = window.game;
  cancelAnimationFrame(g.raf);
  g.disposedLoop = true;
  const L = g.frame.length, W = g.frame.width;
  // the driver's robot plays itself, like the other five
  const r0 = g.robots.find((r) => r.controller === 'player');
  if (r0 && g.sim && g.sim.season.createBotPilot) {
    r0.controller = 'bot';
    g.sim.botPilots.set(r0.id, g.sim.season.createBotPilot(g.sim.world.ctx, g.sim.world.rules, r0));
  }
  const R = g.renderer.renderer, scene = g.renderer.scene, Cam = g.renderer.camera.constructor;
  const [FW, FH] = cams.frame;
  R.setPixelRatio(1);
  R.setSize(FW, FH, false);
  const A = (p) => [p[0], p[2], -p[1]];
  const views = cams.views.map((v) => {
    const cam = new Cam();
    const [x0, y0, x1, y1] = v.region, near = v.near ?? 0.05, far = 300;
    cam.projectionMatrix.makePerspective(-(v.cx - x0) / v.f * near, (x1 - v.cx) / v.f * near, (v.cy - y0) / v.f * near, -(y1 - v.cy) / v.f * near, near, far);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    const X = A(v.R[0]), Y = A(v.R[1]).map((a) => -a), Z = A(v.R[2]).map((a) => -a);
    cam.matrix.set(X[0], Y[0], Z[0], v.C[0] - L / 2, X[1], Y[1], Z[1], v.C[2], X[2], Y[2], Z[2], -(v.C[1] - W / 2), 0, 0, 0, 1);
    cam.matrixAutoUpdate = false;
    cam.matrixWorld.copy(cam.matrix);
    return { name: v.name, region: v.region, cam, vp: [x0, FH - y1, x1 - x0, y1 - y0] };
  });
  const renderViews = () => {
    R.setScissorTest(true);
    for (const { cam, vp } of views) {
      R.setViewport(...vp);
      R.setScissor(...vp);
      R.render(scene, cam);
    }
  };

  // ---- lighting: the sim's own lights, turned to a new look for each still
  let rs = seed >>> 0;
  const rnd = () => { rs = (rs + 0x6d2b79f5) >>> 0; let t = rs; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const u = (a, b) => a + (b - a) * rnd();
  const lights = { hemi: null, sun: null, fill: null };
  scene.traverse((o) => {
    if (o.isHemisphereLight) lights.hemi = o;
    else if (o.isDirectionalLight) { if (o.castShadow || !lights.sun) { if (lights.sun && !lights.fill) lights.fill = lights.sun; lights.sun = o; } else lights.fill = o; }
  });
  const base = { hemi: lights.hemi?.intensity ?? 1, sun: lights.sun?.intensity ?? 2, fill: lights.fill?.intensity ?? 0.6, exposure: R.toneMappingExposure };
  const relight = () => {
    const look = { ambient: u(0.4, 1.8), key: u(0.25, 1.7), fill: u(0.3, 1.6), exposure: u(0.6, 1.5), warm: u(-1, 1),
      azimuth: u(0, 2 * Math.PI), height: u(7, 20), venue: rnd() < 0.5 ? u(0.02, 0.1) : u(0.1, 0.5) };
    if (lights.hemi) lights.hemi.intensity = base.hemi * look.ambient;
    if (lights.sun) {
      lights.sun.intensity = base.sun * look.key;
      lights.sun.position.set(12 * Math.cos(look.azimuth), look.height, 12 * Math.sin(look.azimuth));
      const w = look.warm;  // > 0 tungsten, < 0 cool LED house lights
      lights.sun.color.setRGB(w > 0 ? 1 : 1 + 0.18 * w, 1 - 0.1 * Math.abs(w), w > 0 ? 1 - 0.3 * w : 1);
    }
    if (lights.fill) lights.fill.intensity = base.fill * look.fill;
    R.toneMappingExposure = base.exposure * look.exposure;
    const v = look.venue;  // how bright the hall around the field is: a dark arena to a lit gym
    if (scene.background?.isColor) scene.background.setRGB(v * u(0.85, 1.1), v, v * u(0.85, 1.15));
    if (scene.fog && scene.background?.isColor) scene.fog.color.copy(scene.background);
    return look;
  };

  // ---- exact labels: each robot drawn alone in white, once behind everything that hides it and once in the open
  let anyMat = null;
  const glass = [];  // see-through field parts (driver-station polycarbonate) hide nothing
  const robotRoots = new Set(g.robots.map((r) => r.visual));
  const walk = (o, inRobot) => {
    inRobot = inRobot || robotRoots.has(o);
    const m = Array.isArray(o.material) ? o.material[0] : o.material;
    if (m && o.isMesh) {
      if (!anyMat && m.isMeshStandardMaterial) anyMat = m;
      if (!inRobot && ((m.transparent && m.opacity < 0.85) || m.transmission > 0)) glass.push(o);
    }
    for (const c of o.children) walk(c, inRobot);
  };
  walk(scene, false);
  if (!anyMat) throw new Error('no standard material in the scene to copy');
  const white = anyMat.clone();
  white.color.setRGB(0, 0, 0); white.emissive.setRGB(1, 1, 1); white.emissiveIntensity = 1; white.emissiveMap = null; white.map = null;
  white.normalMap = null; white.roughnessMap = null; white.metalnessMap = null; white.aoMap = null; white.alphaMap = null; white.envMap = null;
  white.transparent = false; white.opacity = 1; white.toneMapped = false; white.fog = false; white.side = 2; white.transmission = 0; white.needsUpdate = true;
  const depthOnly = white.clone();
  depthOnly.colorWrite = false;
  const detached = g.robots.filter((r) => r.visual.parent !== scene).length;
  const gl = R.getContext(), px = new Uint8Array(FW * FH * 4);
  const count = () => {
    gl.readPixels(0, 0, FW, FH, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return views.map(({ region: [x0, y0, x1, y1] }) => {
      let n = 0, bx0 = 1e9, by0 = 1e9, bx1 = -1, by1 = -1;
      for (let y = y0; y < y1; y++) {
        const row = (FH - 1 - y) * FW * 4;
        for (let x = x0; x < x1; x++) if (px[row + x * 4] > 127) { n++; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
      }
      return n ? { n, box: [bx0, by0, bx1 + 1, by1 + 1] } : { n: 0, box: null };
    });
  };
  const labels = () => {
    const shown = scene.children.map((c) => c.visible), bg = scene.background, auto = R.autoClear, shadows = R.shadowMap.enabled;
    const clearColor = R.getClearColor(new bg.constructor()).getHex(), clearAlpha = R.getClearAlpha();
    R.shadowMap.enabled = false; R.autoClear = false; scene.background = null; R.setClearColor(0x000000, 1);
    const wipe = () => { R.setScissorTest(false); R.setViewport(0, 0, FW, FH); R.clear(true, true, true); };
    const only = (keep) => scene.children.forEach((c) => { c.visible = keep(c); });
    const out = [];
    for (const r of g.robots) {
      // behind the field and the other robots
      wipe();
      scene.children.forEach((c, i) => { c.visible = shown[i] && c !== r.visual; });
      glass.forEach((o) => { o.userData.__was = o.visible; o.visible = false; });
      scene.overrideMaterial = depthOnly; renderViews();
      glass.forEach((o) => { o.visible = o.userData.__was; });
      only((c) => c === r.visual);
      scene.overrideMaterial = white; renderViews();
      const seen = count();
      // in the open
      wipe(); renderViews();
      const whole = count();
      views.forEach((v, k) => {
        if (whole[k].n) out.push({ view: v.name, id: r.id, team: r.config.teamNumber, alliance: r.alliance, box: seen[k].box, whole: whole[k].box,
          visible: seen[k].n / whole[k].n, pixels: seen[k].n });
      });
    }
    scene.overrideMaterial = null;
    scene.children.forEach((c, i) => { c.visible = shown[i]; });
    scene.background = bg; R.autoClear = auto; R.shadowMap.enabled = shadows; R.setClearColor(clearColor, clearAlpha);
    return out;
  };

  const idle = { forward: 0, left: 0, rotate: 0, shoot: false, pass: false, intake: false, climb: false, descend: false, humanPlayer: false, humanPlayerAlt: 0, precision: false, levelUp: false, levelDown: false, setLevel: null, cameraNext: false, cameraFlip: false };
  const dt = g.physics.dt, steps = Math.max(1, Math.round(every / dt));
  let time = 0, look = fixedLook ? relight() : null;
  window.__cap = {
    frame(render) {
      for (let i = 0; i < steps; i++) g.step(dt, idle);
      time += steps * dt;
      const state = {
        clock: { mode: g.clock.mode, started: g.clock.started, finished: g.clock.finished, elapsed: g.clock.elapsed },
        robots: g.robots.map((r) => ({ id: r.id, team: r.config.teamNumber, alliance: r.alliance, station: r.station, x: r.pose.x, y: r.pose.y, yaw: r.pose.yaw })),
      };
      if (!render) return state;
      if (!fixedLook) look = relight();
      g.rules.updateVisuals(steps * dt, time, false);
      for (const r of g.robots) r.syncVisual(undefined, 1);
      g.pool.syncVisuals(1);
      if (R.shadowMap.enabled) R.shadowMap.needsUpdate = true;
      renderViews();
      state.img = R.domElement.toDataURL('image/jpeg', 0.95);
      state.look = look;
      state.boxes = labels();
      return state;
    },
  };
  return { L, W, dt, steps, detached, glass: glass.length, lights: Object.keys(lights).filter((k) => lights[k]),
    robots: g.robots.map((r) => [r.id, r.config.teamNumber, r.alliance, r.config.model ?? null]) };
}, { cams, every, seed, fixedLook: process.env.LOOK === 'fixed' });
console.log(JSON.stringify(info));
if (info.detached) console.log(`warning: ${info.detached} robots are not direct children of the scene; their labels will be empty`);

let state = await page.evaluate(() => window.__cap.frame(false));
for (let i = 0; i < 3000 && !state.clock.started; i++) state = await page.evaluate(() => window.__cap.frame(false));
const frames = [];
const maxFrames = Number(process.env.MAX_FRAMES ?? 1e9);
for (let n = 0; n < maxFrames && !state.clock.finished; n++) {
  state = await page.evaluate(() => window.__cap.frame(true));
  const file = `frames/${String(n).padStart(5, '0')}.jpg`;
  writeFileSync(`${out}/${file}`, Buffer.from(state.img.slice(state.img.indexOf(',') + 1), 'base64'));
  delete state.img;
  frames.push({ n, t: n * every, file, ...state });
  if (n % 40 === 0) console.log(`frame ${n} ${state.clock.mode} ${state.clock.elapsed.toFixed(1)}s, ${state.boxes.filter((b) => b.box).length} robot views`);
}
writeFileSync(`${out}/labels.json`, JSON.stringify({ season: seasonId, seed, every, field: [info.L, info.W], cams, robots: info.robots, frames }));
console.log(`wrote ${frames.length} frames`, problems.length ? problems.slice(0, 5).join('\n') : 'no page errors');
await browser.close();
