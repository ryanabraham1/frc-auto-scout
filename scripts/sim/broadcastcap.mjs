// Renders an all-AI 2025 sim match through the sim's broadcast studio (FRC-3d-sim tools/broadcast-studio.html: the
// FIRST three-camera stream layout, venue, field CAD, lens, sensor, motion blur, two-generation H.264) and records
// the same truth as simcap.mjs (truth.json: every robot's pose, every CORAL with the robot that placed it, per-robot
// points), so scripts/sim/match2025.py grades it the same way. The studio's own cameras film it; nothing here tells
// the scouter where they are. labels.jsonl keeps the studio's true cameras and tag corners, only to check a
// calibration made from the picture afterwards.
//
// usage: node broadcastcap.mjs OUT_DIR
//   env: SEED (the match: robots, team numbers, crowd; and the driver profiles), QUERY (extra studio settings,
//        e.g. "venue=arena&randomize=5"), URL (default http://localhost:5199/tools/broadcast-studio.html),
//        CHROME, MAX_FRAMES, EVEN=1 (all robots drive alike; see simcap.mjs)
// needs: the sim's dev server and playwright-core (npm i in scripts/sim), ffmpeg with libx264 on PATH.
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync, createWriteStream, existsSync, rmSync } from 'node:fs';

const [out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const seed = Number(process.env.SEED ?? 1);
const base = process.env.URL ?? 'http://localhost:5199/tools/broadcast-studio.html';
// codec=0: the studio's in-page compression look is for the live view; this script encodes for real.
const query = `season=2025-reefscape&venue=gym&seed=${seed}&fps=30&codec=0${process.env.QUERY ? `&${process.env.QUERY}` : ''}`;
const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? (existsSync(edge) ? edge : undefined),
  headless: true,
  args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--disable-background-timer-throttling'],
});
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const problems = [];
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
await page.goto(`${base}?${query}&capture=1`);
await page.waitForFunction(() => window.__broadcastReady === true, null, { timeout: 300_000 });

const info = await page.evaluate(({ seed, uneven }) => {
  const B = window.__broadcast, g = B.game;
  B.begin();
  // Uneven robots, exactly as simcap.mjs: per alliance a seeded strong / middling / weak driver, sometimes a breakdown.
  const profiles = {};
  if (uneven) {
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
  }
  let lastKey = null;
  window.__truth = () => {
    const state = {
      clock: { mode: g.clock.mode, started: g.clock.started, finished: g.clock.finished, elapsed: g.clock.elapsed },
      score: { blue: g.score.total('blue'), red: g.score.total('red') },
      robots: g.robots.map((r) => ({ id: r.id, team: r.config.teamNumber, alliance: r.alliance, station: r.station, x: r.pose.x, y: r.pose.y, yaw: r.pose.yaw })),
      points: JSON.parse(JSON.stringify(g.score.points)),
    };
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
    return state;
  };
  return { L: g.frame.length, W: g.frame.width, profiles, settings: B.settings(), robots: g.robots.map((r) => [r.id, r.config.teamNumber, r.alliance, r.controller]) };
}, { seed, uneven: process.env.EVEN !== '1' });
console.log(JSON.stringify({ robots: info.robots, profiles: info.profiles }));
const fps = info.settings.fps;

// skip to the start of the match without rendering, then film until a second after it ends
let st = await page.evaluate(() => window.__truth());
for (let i = 0; i < 600 && !st.clock.started; i++) {
  await page.evaluate(() => window.__broadcast.skip(100));
  st = await page.evaluate(() => window.__truth());
}
const startElapsed = st.clock.elapsed;

const gen1 = `${out}/gen1-live.mp4`;
// generation 1: the production's live encoder (CBR, fast preset, short GOP), as tools/broadcast-capture.mjs
const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
  '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-b:v', '6000k', '-maxrate', '6000k', '-bufsize', '3000k', '-g', String(2 * fps),
  '-x264-params', 'nal-hrd=cbr', '-pix_fmt', 'yuv420p', gen1], { stdio: ['pipe', 'inherit', 'inherit'] });
const labels = createWriteStream(`${out}/labels.jsonl`);
const truth = [];
const maxFrames = Number(process.env.MAX_FRAMES ?? 1e9);
const t0 = Date.now();
let tail = 0;
for (let n = 0; n < maxFrames && tail < fps; n++) {
  const { record, data, state } = await page.evaluate(() => {
    const r = window.__broadcast.grab('image/jpeg', 0.97);
    return { ...r, state: window.__truth() };
  });
  const jpg = Buffer.from(data.slice(data.indexOf(',') + 1), 'base64');
  if (!ff.stdin.write(jpg)) await new Promise((r) => ff.stdin.once('drain', r));
  if (n === 0 || n === 600 || n === 3000) writeFileSync(`${out}/frame${n}.jpg`, jpg);
  labels.write(`${JSON.stringify({ ...record, index: n })}\n`);
  truth.push({ t: n / fps, ...state });
  if (state.clock.finished) tail++;
  if (n % 300 === 0) console.log(`frame ${n} ${state.clock.mode} ${state.clock.elapsed.toFixed(1)}s score ${state.score.blue}-${state.score.red} ${((n + 1) / ((Date.now() - t0) / 1000)).toFixed(1)} fps`);
}
labels.end();
ff.stdin.end();
await new Promise((r) => ff.on('close', r));
// generation 2: the platform's re-encode (VBR, B-frames, about 4.5 Mbps like event streams on YouTube)
await new Promise((res, rej) => spawn('ffmpeg', ['-y', '-loglevel', 'error', '-i', gen1, '-c:v', 'libx264', '-preset', 'medium',
  '-b:v', '4500k', '-maxrate', '6300k', '-bufsize', '9000k', '-g', String(2 * fps), '-bf', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
  `${out}/match.mp4`], { stdio: 'inherit' }).on('close', (c) => (c === 0 ? res() : rej(new Error(`ffmpeg exited ${c}`)))));
rmSync(gen1);
const final = await page.evaluate(() => { const g = window.__broadcast.game; return JSON.parse(JSON.stringify({ robots: g.score.robots, counters: g.score.counters, events: g.score.events })); });
writeFileSync(`${out}/truth.json`, JSON.stringify({ fps, season: '2025-reefscape', source: 'broadcast', query, startElapsed, profiles: info.profiles, field: [info.L, info.W], settings: info.settings, final, frames: truth }));
console.log(`wrote ${truth.length} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s`, problems.length ? problems.slice(0, 5).join('\n') : 'no page errors');
await browser.close();
