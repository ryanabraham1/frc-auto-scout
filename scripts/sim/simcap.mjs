// Renders an all-AI sim match as a broadcast would show it (the event's wide shot and corner cameras in one
// 1920x1080 frame, through scripts/sim/cameras.py) and records the truth: where every robot was, every piece the
// sim credited and to which robot, and per-robot points (truth.json). scripts/sim/match2025.py and match2026.py run
// the scouter on it and grade it.
//
// usage: node simcap.mjs CAMS.json OUT_DIR [season] [fps]
//   env: SEED (which robots, and their driver profiles), URL (the sim's dev server, default
//        http://localhost:5199/?worker=0), CHROME, MAX_FRAMES,
//        EVEN=1   all robots drive alike. By default each alliance gets a strong, a middling and a weak driver
//                 (the bot's pace plus idle blocks), and some matches one robot breaks down for a while: with
//                 even robots an equal three-way split already scores 80-90% and the grade says nothing.
//        DRY=1    physics only, no video: prints the profiles and per-robot points (about a minute).
// needs: the sim running (in FRC-3d-sim: npx vite --port 5199) and playwright-core (npm i in scripts/sim).
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const [camsPath, out, seasonId = '2026-rebuilt', fpsArg = '30'] = process.argv.slice(2);
const fps = Number(fpsArg);
mkdirSync(out, { recursive: true });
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
const seed = Number(process.env.SEED ?? 1);
if (await page.$('[data-ptab="ai"]')) {
  await page.click('[data-ptab="ai"]');
  const slots = await page.$$eval('[data-opp-arch][data-choice="auto"], [data-ally-arch][data-choice="auto"]',
    (els) => els.map((e) => (e.dataset.oppArch ? ['opp', e.dataset.oppArch] : ['ally', e.dataset.allyArch])));
  const ids = await page.$$eval(`[data-opp-arch="1"]`, (els) => els.map((e) => e.dataset.choice).filter((c) => c !== 'auto'));
  let rs = (seed * 2654435761) >>> 0;
  const rnd = () => { rs = (Math.imul(rs, 1664525) + 1013904223) >>> 0; return rs / 4294967296; };
  const pick = ids.map((id) => [rnd(), id]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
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

const info = await page.evaluate(({ cams, fps, seed, uneven }) => {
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
  // Uneven robots (EVEN=1 turns this off): real alliances are rarely three equal scorers. Per alliance, a
  // seeded shuffle of a strong, a middling and a weak driver (the bot's own pace, plus idle blocks: a slow or
  // hesitant driver), and in some matches one robot breaks down for a while. Credit truth still comes from
  // the sim's own per-robot points.
  function makeProfiles() {
  const profiles = {};
  if (!uneven) return null;
  let ps = (seed * 2246822519 + 7) >>> 0;
  const rnd = () => { ps = (Math.imul(ps, 1664525) + 1013904223) >>> 0; return ps / 4294967296; };
  const TIERS = [{ tier: 'strong', pace: 1.0, duty: 0.0 }, { tier: 'mid', pace: 0.75, duty: 0.3 }, { tier: 'weak', pace: 0.55, duty: 0.6 }];
  const STOP = { vx: 0, vy: 0, omega: 0, intake: false, shoot: false, pass: false, climb: null, descend: false };
  for (const a of ['blue', 'red']) {
    const members = g.robots.filter((r) => r.alliance === a);
    const tiers = TIERS.map((t) => [rnd(), t]).sort((x, y) => x[0] - y[0]).map((x) => x[1]);
    const broken = rnd() < 0.4 ? members[Math.floor(rnd() * members.length)] : null;
    const bStart = 20 + rnd() * 80, bLen = 25 + rnd() * 50;
    members.forEach((r, i) => {
      const pilot = g.sim.botPilots.get(r.id);
      if (!pilot) return;
      const t = tiers[i % tiers.length], period = 6 + rnd() * 4, phase = rnd() * period;
      const prof = { ...t, team: r.config.teamNumber, period, broken: r === broken ? [bStart, bStart + bLen] : null };
      profiles[r.id] = prof;
      pilot.pace = t.pace;
      const update = pilot.update.bind(pilot);
      pilot.update = (dt) => {
        const cmd = update(dt);
        const e = g.clock.elapsed;
        if (!g.clock.started || g.clock.finished) return cmd;
        if (prof.broken && e >= prof.broken[0] && e < prof.broken[1]) return { ...STOP };
        if (prof.duty > 0 && ((e + phase) % period) < prof.duty * period && !cmd.climb) return { ...STOP };
        return cmd;
      };
    });
  }
  return profiles;
  }
  const profiles = makeProfiles();
  const R = g.renderer.renderer, Cam = g.renderer.camera.constructor;
  R.setPixelRatio(1);
  R.setSize(cams.frame[0], cams.frame[1], false);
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
    return { cam, vp: [x0, cams.frame[1] - y1, x1 - x0, y1 - y0] };
  });
  const idle = { forward: 0, left: 0, rotate: 0, shoot: false, pass: false, intake: false, climb: false, descend: false, humanPlayer: false, humanPlayerAlt: 0, precision: false, levelUp: false, levelDown: false, setLevel: null, cameraNext: false, cameraFlip: false, pause: false, restart: false, toggleIntake: false, toggleHelp: false };
  const dt = g.physics.dt, steps = Math.max(1, Math.round(1 / fps / dt));
  let time = 0, lastKey = null;
  window.__cap = {
    frame(render) {
      for (let i = 0; i < steps; i++) g.step(dt, idle);
      time += steps * dt;
      const state = {
        clock: { mode: g.clock.mode, started: g.clock.started, finished: g.clock.finished, elapsed: g.clock.elapsed },
        score: { blue: g.score.total('blue'), red: g.score.total('red') },
        robots: g.robots.map((r) => ({ id: r.id, team: r.config.teamNumber, alliance: r.alliance, station: r.station, x: r.pose.x, y: r.pose.y, yaw: r.pose.yaw })),
      };
      // what the sim itself credited: points by category, and every CORAL on the REEF with the robot that released it
      state.points = JSON.parse(JSON.stringify(g.score.points));
      if ('periodId' in g.rules) state.period = g.rules.periodId;
      if (g.rules.placements && g.rules.launchedBy) {
        const key = g.rules.placements.map((p) => `${p.i}:${p.level}:${p.face}:${p.branch}:${p.auto}`).join(',');
        if (key !== lastKey) {
          lastKey = key;
          state.placements = g.rules.placements.map((p) => {
            const q = g.frame.toField(g.pool.position(p.i));
            return { ...p, by: g.rules.launchedBy.get(p.i)?.robotId ?? null, x: q.x, y: q.y, z: q.z };
          });
        }
      }
      if (!render) return state;
      g.rules.updateVisuals(steps * dt, time, false);
      for (const r of g.robots) r.syncVisual(undefined, 1);
      g.pool.syncVisuals(1);
      if (R.shadowMap.enabled) R.shadowMap.needsUpdate = true;
      R.setScissorTest(true);
      for (const { cam, vp } of views) {
        R.setViewport(...vp);
        R.setScissor(...vp);
        R.render(g.renderer.scene, cam);
      }
      state.img = R.domElement.toDataURL('image/jpeg', 0.93);
      return state;
    },
  };
  return { L, W, dt, steps, profiles, robots: g.robots.map((r) => [r.id, r.config.teamNumber, r.alliance, r.controller]), size: [R.domElement.width, R.domElement.height] };
}, { cams, fps, seed, uneven: process.env.EVEN !== '1' });
console.log(JSON.stringify(info));

// run up to the start of the match without recording, then record until it is over
let state = await page.evaluate(() => window.__cap.frame(false));
for (let i = 0; i < 3000 && !state.clock.started; i++) state = await page.evaluate(() => window.__cap.frame(false));
const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', `${out}/match.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
const truth = [];
const maxFrames = Number(process.env.MAX_FRAMES ?? 1e9);
let tail = 0;
const dry = process.env.DRY === '1';  // physics only: no video, for checking the scoring spread quickly
if (dry) {
  for (let n = 0; n < maxFrames && tail < fps; n++) {
    state = await page.evaluate(() => window.__cap.frame(false));
    if (state.clock.finished) tail++;
  }
  const fin = await page.evaluate(() => JSON.parse(JSON.stringify(window.game.score.robots)));
  console.log(JSON.stringify({ profiles: info.profiles, robots: fin }));
  await browser.close();
  process.exit(0);
}
for (let n = 0; n < maxFrames && tail < fps; n++) {
  state = await page.evaluate(() => window.__cap.frame(true));
  const jpg = Buffer.from(state.img.slice(state.img.indexOf(',') + 1), 'base64');
  if (!ff.stdin.write(jpg)) await new Promise((r) => ff.stdin.once('drain', r));
  if (n === 0 || n === 600) writeFileSync(`${out}/frame${n}.jpg`, jpg);
  delete state.img;
  truth.push({ t: n / fps, ...state });
  if (state.clock.finished) tail++;
  if (n % 300 === 0) console.log(`frame ${n} ${state.clock.mode} ${state.clock.elapsed.toFixed(1)}s score ${state.score.blue}-${state.score.red}`);
}
ff.stdin.end();
const final = await page.evaluate(() => JSON.parse(JSON.stringify({ robots: window.game.score.robots, counters: window.game.score.counters, events: window.game.score.events })));
await new Promise((r) => ff.on('close', r));
writeFileSync(`${out}/truth.json`, JSON.stringify({ fps, season: seasonId, profiles: info.profiles, field: [info.L, info.W], cams, final, frames: truth }));
console.log(`wrote ${truth.length} frames`, problems.length ? problems.slice(0, 5).join('\n') : 'no page errors');
await browser.close();
