// From FRC Vision Scout (https://github.com/jonathannorris/frc-vision-scout), Copyright (c) 2026 Jonathan Norris, MIT
// (LICENSE-frc-vision-scout.txt). Changed here to show autoscout's results, and 2025 REEFSCAPE; see README.md.
//
// 3D replay of one FRC match (2025 REEFSCAPE or 2026 REBUILT): the embeddable component.
//
//   import { mount } from "./replay.js";
//   import { toReplay } from "./replay-data.js";
//   const replay = await mount(rootEl, { replay: toReplay(envelope.match), ... });
//
// Importing this module has no side effects. mount() builds everything inside a shadow root on a child element of
// rootEl (no ids or styles reach the host page, no host styles reach in) and returns a handle; handle.destroy() stops
// the render loop, frees the WebGL context and every listener and leaves rootEl empty. See mount() below for the
// options and the handle, and the About panel for what is measured, inferred and simulated.
//
// Robots not seen: autoscout leaves a stretch it cannot vouch for empty (paths.py). There the robot is a faint ghost
// standing where it was last seen; no carried balls or launch flash are drawn on it, and the simulation leaves it out of
// everything that needs its position. Before it was first seen it is not drawn. The card says "not seen 3.2 s".
//
// The balls are simulated in a worker (sim-worker.js), which takes a second or more. mount() does not wait for them: the
// field and the robots show at once, the balls as soon as the simulation is a little past the start time, and the rest of
// the match follows in parts (sim.js, simulateInParts). At a time the simulation has not reached there are no balls yet.
// Where the worker cannot run, the same code runs on the page after the first picture.
//
// A new picture is drawn only when something in it has changed (the time, the camera, or whatever calls redraw()), and
// none while the replay is out of view. Anything new that changes the scene by itself must call redraw().
import * as THREE from "./three.js";
import { ballAt } from "./physics.js";
import { SLOTS, BALL_R, makeGeo, decode, simulateInParts, joinParts, computeHeadings, poseAt, nameAt, modelOf } from "./sim.js";
import { LOOKS_2025 } from "./ourlooks.js";
import { buildField, COLORS } from "./field.js";
import { HALL, makeEnvironment, contactMaterial, netTexture, fuelMaterial, pileShade, rng } from "./look.js";
import { buildRobot, hopperSlots } from "./robots.js";
import { OrbitCam } from "./controls.js";
import { toMatch, broadcastView } from "./replay-data.js";
import { FIELD_2026 } from "./field2026-data.js";
import { makeGeo2025, buildField2025 } from "./field2025.js";
import { buildPieces } from "./pieces2025.js";
import { loadModel, fieldModel, robotModel } from "./models.js";
import { CSS } from "./replay-css.js";

const FT = 3.28084;
const MAXB = 1600;
const MODEL_WAIT = 1500;      // ms the first picture waits for the CAD models; after that they replace the built shapes as they come
const SPEEDS = [0.5, 1, 2, 4];
// containers below these sizes get the compact layout (class "tiny"): height < TINY_H, or width < TINY_W with height
// < TINY_W_H (so a phone's portrait full screen, 375 x 700+, keeps the normal phone layout)
const TINY_H = 360, TINY_W = 420, TINY_W_H = 480;
// the card's Position wording on a frame where the robot was seen only in an alliance camera (a seen frame)
const VIEW_TEXT = "alliance camera";
// a robot not seen fades from its seen look into the ghost look over this long (opacity only; it is already held)
// the card's "not seen" duration: one decimal, never "0.0" (it reads 0.1 s over the first frames of a not-seen run)
const nsText = (v) => Math.max(0.1, v).toFixed(1);
const CAMS = ["overview", "broadcast", "top", "red", "blue", "ds_R1", "ds_R2", "ds_R3", "ds_B1", "ds_B2", "ds_B3", "follow"];

// Integrate the mechanism angles once on the match clock. Estimate load transfer over a wide enough window
// to ignore centimetre tracking noise, skipping gaps and limiting the body tilt to just under one degree.
function bodyMotion(T, shoot, fps, f0) {
  const { n, x, y, ns } = T, w = Math.max(1, Math.round(0.2 * fps)), ease = 1 - Math.exp(-12 / fps);
  const a = new Float32Array(n * 4);
  let spin = 0, roll = 0, ax = 0, ay = 0;
  for (let i = 0; i < n; i++) {
    const lo = i - w, hi = i + w, k = 4 * i;
    if (lo >= 0 && hi < n && !ns[lo] && !ns[i] && !ns[hi]) {
      const dx = x[hi] + x[lo] - 2 * x[i], dy = y[hi] + y[lo] - 2 * y[i];
      const gain = Math.min(0.002 * (fps / w) ** 2, 0.016 / Math.max(0.001, Math.hypot(dx, dy)));
      ax += ease * (gain * dx - ax); ay += ease * (gain * dy - ay);
    } else { ax *= 1 - ease; ay *= 1 - ease; }
    a[k] = spin; a[k + 1] = roll; a[k + 2] = ax; a[k + 3] = ay;
    if (!ns[i] && shoot[f0 + i]) spin += 54 / fps;
    if (!ns[i] && T.sp[Math.floor(i / 3)] > 0.3) roll += 30 / fps;
  }
  return (t) => {
    const u = Math.min(n - 1, Math.max(0, t - f0)), i = Math.floor(u), k = i * 4, j = Math.min(n - 1, i + 1) * 4;
    const at = (d) => a[k + d] + (a[j + d] - a[k + d]) * (u - i);
    return [at(0), at(1), at(2), at(3)];
  };
}

// The path a robot is drawn on. The site's positions are rounded to a centimetre, a fifth of a robot's step from one video
// frame to the next: the picture shakes when the camera follows it. So each drawn position (and heading) is a mean of the
// frames around it (weights of a bell curve, 2.2 frames wide). Never across a jump or into a gap: the window shrinks
// there, so the ends stay where they are. For the picture only: the fuel simulation and the numbers use the track itself.
const PATH_W = Array.from({ length: 6 }, (_, k) => Math.exp(-0.5 * (k / 2.2) ** 2));
function drawnPath(T) {
  const { n, ns } = T, turn = (d) => Math.atan2(Math.sin(d), Math.cos(d));
  const smooth = (step, get) => {       // step(i): from frame i to i + 1, or NaN where the path breaks
    const out = new Float64Array(n), d = new Float64Array(n), room = new Uint8Array(n), R = PATH_W.length - 1;
    for (let i = 0; i < n - 1; i++) d[i] = ns[i] !== ns[i + 1] ? NaN : step(i);
    for (let i = 1; i < n; i++) room[i] = d[i - 1] === d[i - 1] ? Math.min(R, room[i - 1] + 1) : 0;
    for (let i = n - 1, k = 0; i >= 0; i--) { k = i < n - 1 && d[i] === d[i] ? Math.min(R, k + 1) : 0; room[i] = Math.min(room[i], k); }
    for (let i = 0; i < n; i++) {
      let sum = 0, w = PATH_W[0], a = 0, b = 0;
      for (let k = 1; k <= room[i]; k++) { a += d[i + k - 1]; b -= d[i - k]; sum += PATH_W[k] * (a + b); w += 2 * PATH_W[k]; }
      out[i] = get(i) + sum / w;
    }
    return out;
  };
  const jump = (i) => Math.hypot(T.x[i + 1] - T.x[i], T.y[i + 1] - T.y[i]) > 0.3;
  return {
    x: smooth((i) => (jump(i) ? NaN : T.x[i + 1] - T.x[i]), (i) => T.x[i]),
    y: smooth((i) => (jump(i) ? NaN : T.y[i + 1] - T.y[i]), (i) => T.y[i]),
    h: smooth((i) => { const v = turn(T.head[i + 1] - T.head[i]); return Math.abs(v) > 0.5 ? NaN : v; }, (i) => T.head[i]),
  };
}

function fmtClock(s) {
  if (s === null || s === undefined || !Number.isFinite(+s)) return "–:––";
  s = Math.max(0, Math.floor(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

// a URL (string or URL) is fetched as JSON; anything else is taken as the already parsed object
async function load(v, what, signal) {
  if (v === null || v === undefined) throw new Error(`no ${what} given`);
  if (typeof v === "string" || v instanceof URL) {
    const r = await fetch(v, { signal });
    if (!r.ok) throw new Error(`${what}: HTTP ${r.status}`);
    return r.json();
  }
  return v;
}

const TEMPLATE = `
<canvas class="view" aria-label="3D view of the field" tabindex="-1"></canvas>
<header class="hud">
  <div class="title"><div class="mname">Replay</div><div class="mevent"></div></div>
  <div class="score">
    <div class="al red"><div class="pts rs">0</div><div class="sub"><span class="rf">0</span><i class="ru"> fuel</i></div><div class="hub rh">HUB</div></div>
    <div class="clock"><div class="phase">–</div><div class="time">–:––</div><div class="shift"></div></div>
    <div class="al blue"><div class="pts bs">0</div><div class="sub"><span class="bf">0</span><i class="bu"> fuel</i></div><div class="hub bh">HUB</div></div>
  </div>
  <div class="topbtns">
    <button type="button" class="aboutBtn" title="About this view" aria-label="About this view">?</button>
    <button type="button" class="fsBtn" title="Full screen" aria-label="Full screen" aria-pressed="false">⛶</button>
  </div>
</header>
<div class="msg" role="status" hidden></div>
<section class="card" hidden>
  <div class="cinfo">
    <div class="cId"><span class="cTeam">–</span> <small class="cSlot"></small></div>
    <dl>
      <div class="cdType"><dt>Model<span class="cGen" hidden> (generic)</span></dt><dd class="cType">–</dd></div>
      <div class="cdSpeed"><dt>Speed</dt><dd class="cSpeed">–</dd></div>
      <div class="cdFuel" title="Credited to this robot so far, by the software"><dt>Scored so far</dt><dd class="cFuel"><span class="cFuelA">≈</span><span class="cFuelN">–</span><span class="cFuelR"></span></dd></div>
      <div class="cdTrack"><dt>Position</dt><dd class="cTrack">–</dd></div>
    </dl>
    <p class="cMore"></p>
    <div class="cShoot" hidden></div>
  </div>
  <div class="cbtns"><button type="button" class="cardFollow">Follow</button><button type="button" class="cardClose" aria-label="Close">✕</button></div>
</section>
<footer class="bar">
  <div class="row row1">
    <button type="button" class="play" aria-label="Play">▶</button>
    <div class="scrub" role="slider" aria-label="Match timeline" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><canvas class="scrubc"></canvas><div class="headpos"></div></div>
    <span class="vt">0:00</span>
  </div>
  <div class="row row2">
    <button type="button" class="speed" title="Playback speed">1×</button>
    <select class="cam" aria-label="Camera">
      <option value="overview">Overview</option>
      <option value="broadcast">Broadcast</option>
      <option value="top">Top-down</option>
      <option value="red">Behind red wall</option>
      <option value="blue">Behind blue wall</option>
      <optgroup label="Driver stations">
        <option value="ds_R1">Red 1 station</option>
        <option value="ds_R2">Red 2 station</option>
        <option value="ds_R3">Red 3 station</option>
        <option value="ds_B1">Blue 1 station</option>
        <option value="ds_B2">Blue 2 station</option>
        <option value="ds_B3">Blue 3 station</option>
      </optgroup>
      <option value="follow">Follow robot</option>
      <option value="free" disabled>Free camera</option>
    </select>
    <div class="chips"></div>
    <button type="button" class="labels" title="Team labels above robots">#</button>
  </div>
</footer>
<dialog class="about" hidden>
  <div class="panel" role="dialog" aria-label="About this view" tabindex="-1">
    <div class="phead"><h2>About this view</h2><button type="button" class="aboutClose" aria-label="Close">✕</button></div>
    <div class="pbody">
    <p class="g26"><b>Measured:</b> where robots drive, when they shoot, the score. <b>Inferred:</b> which way they face, and which shots missed. <b>Simulated:</b> the fuel in the air and in robots, and on the floor where no camera sees it.</p>
    <p class="g25"><b>Measured:</b> where robots drive, what was scored, when and by whom. <b>Inferred:</b> which way they face. <b>Only drawn:</b> elevators going up and pieces flying from a robot to where they were scored.</p>
    <h3>Measured from the video</h3>
    <ul>
      <li><b>Robots.</b> In colour: a camera saw it there. Grey and see-through in a dashed outline: no camera sees it right now. If it was seen again within 8 seconds it moves along an estimated path, else it waits where it was last seen. Not drawn: not seen yet. Positions are good to about 0.3 m.</li>
      <li class="g26"><b>Shots and passes.</b> Who and when. The software does not see every one, and where a pass comes down is a guess.</li>
      <li class="g26 aboutFloor" hidden><b>Fuel on the floor.</b> Found in the picture five times a second where the wide camera sees the carpet. In a pile some hide behind others.</li>
      <li class="g26"><b>Fuel counts.</b> The official count, shared out between the robots by the software.</li>
      <li class="g25"><b>Coral.</b> The branch is from the official field map. The moment is when a camera saw it land; with a dashed label, no camera did and it is worked out from when the score came up.</li>
      <li class="g25"><b>Algae.</b> The net and processor scores on the scoreboard, credited to a robot by the software.</li>
      <li class="aboutScore"><b>Score.</b> As the broadcast showed it. Fouls and corrections can change it afterwards.</li>
    </ul>
    <h3>Inferred</h3>
    <ul>
      <li class="aboutFacing" hidden><b>Facing.</b> Measured from the picture where a robot is seen well enough. Elsewhere it faces the way it drives or what it scores on, and front and back may be mixed up.</li>
      <li class="g26 aboutFaced"><b>Facing.</b> Robots face the way they drive, or their target while shooting. Front and back may be mixed up.</li>
      <li class="g25 aboutFaced"><b>Facing.</b> Robots point along the way they drive, or at the place they score on. Front and back may be mixed up.</li>
      <li class="g26"><b>Misses.</b> A shot the count does not account for comes off the rim.</li>
      <li class="g26"><b>Added fuel.</b> Fuel credited to a robot with no shot seen is drawn leaving that robot. Fuel credited to nobody only lights the hub.</li>
      <li><b>Robot models.</b> Put together from standard parts to look like pictures of each team's robot: its kind of mechanism, panels and colours. Not to scale, and details are made up. A plain robot means no picture was at hand. Some teams have a model of their real robot instead, most from the CAD the team published, and the field is FIRST's own CAD.</li>
      <li class="aboutNames" hidden><b>Names.</b> Outlined label: the software is not sure which robot this is.</li>
    </ul>
    <h3 class="g26">Simulated</h3>
    <ul class="g26">
      <li><b>The other fuel.</b> Pick-ups, bounces, arcs, how much fuel a robot holds, and the floor where no camera sees it are worked out to fit what was seen.</li>
    </ul>
    <h3 class="g25">Not shown</h3>
    <p class="g25">Coral and algae on the carpet, algae waiting on the reef, what a robot carries before it scores, and climbing: none of these are tracked.</p>
    <h3>This match</h3>
    <p class="aboutStats"></p>
    <p class="aboutTeams"></p>
    <p class="fine">3D viewer from <a href="https://github.com/jonathannorris/frc-vision-scout" target="_blank" rel="noopener">FRC Vision Scout</a> by Jonathan Norris (MIT).</p>
    <h3>Controls</h3>
    <p>Tap a team number to follow that robot, and again to stop.</p>
    <p class="touchHelp">Drag sideways to turn, pinch to zoom, two fingers to move or tilt. In full screen, drag any way to turn.</p>
    <p class="mouseHelp">Drag to turn, scroll or ctrl + scroll to zoom, right-drag to move.</p>
    <p class="keyHelp">Keys, after clicking the view: space, ← →, 1–6, Esc.</p>
    </div>
  </div>
</dialog>
<button type="button" class="fsClose" hidden>✕ Close full screen</button>
<div class="loading">Loading match…</div>
`;

/**
 * Mount the replay into rootEl (an empty element the host sizes; see the host notes at the end of this comment).
 *
 * opts (all optional except replay):
 *   replay        the Replay JSON (URL or object): replay-data.js toReplay(), docs/REPLAY_FORMAT.md
 *   time          start time, seconds from match start (default: the first tracked frame)
 *   autoplay      start playing (default true)
 *   rate          playback rate, 0.1-16 (default 1)
 *   camera        "overview" | "broadcast" | "top" | "red" | "blue" | "ds_R1".."ds_B3" | "follow" (default by shape).
 *                 The driver-station views use a wide, human-like lens (105 degrees across, at most 110 degrees
 *                 tall); every other preset the usual one. A drag, pinch or wheel from a station view keeps its lens
 *                 until another preset is chosen
 *   look          a free camera; overrides camera. [tx, ty, tz, radius, az, pol] (field metres, radians) with the usual
 *                 lens, or an object as for handle.setLook()
 *   select        "R1".."B3": robot selected at start (ignored for a slot with no robot shown)
 *   followSelected  true (default): selecting a robot after the start (chips, keys, handle.select) also switches to the
 *                 Follow camera, and deselecting it goes back to the preset there was before. false: the camera stays
 *                 (the default with ui "none")
 *   models        false: no CAD models (models.js), only the shapes built here. Default: a model is used where there is
 *                 one; the picture waits up to 1.5 s for them and shows the shapes until a late one is there
 *   ui            { scoreBar, timeline, chips, camera, labels }: each true (default) | false | "fullscreen" (hidden
 *                 while embedded, shown in full screen, real or fallback). Hides our score bar / our play-scrub-speed
 *                 row / our team chips / our camera menu / our labels (#) button, e.g. when the host drives time and
 *                 has its own robot picker and camera menu. The About and full-screen buttons always stay. With the
 *                 timeline and the chips hidden, a shown camera menu and labels button sit as small overlay controls at
 *                 the bottom left of the view; with all four hidden nothing is at the bottom. With the score bar hidden
 *                 the robot card is one line in the top bar, left of the About and full-screen buttons.
 *                 "none": the picture alone, for a host page that shows the replay as a moving picture. No buttons, card,
 *                 notes or loading text (also not when it fails: read handle.status), no pointer, wheel or key handling,
 *                 nothing that takes the focus; clicks and swipes go to what is behind or around it; no minimum height,
 *                 and enterFullscreen() does nothing. The handle works as always: select() marks the robot on the field,
 *                 setLabels(), seek(), setLook()
 *   clock         "own" (default): the replay keeps time itself, as before. "host": it never advances time by itself;
 *                 the host sets the time with seek(sec) (cheap enough for every frame) and the transport state with
 *                 play() / pause() / setRate(x), which only change what our controls show. Our own controls (play
 *                 button, scrub bar, speed button, keys) then do nothing themselves but call onRequestPlay(),
 *                 onRequestPause(), onRequestSeek(sec), onRequestRate(x); while the visitor drags the scrub bar it shows
 *                 the dragged time and ignores seek() until the drag ends. onTime is never called in "host" mode, and
 *                 onState only for full-screen changes. autoplay defaults to false in "host" mode
 *   touch         "auto" (default): on a touch screen a mostly-vertical one-finger swipe scrolls the host page while
 *                 embedded and not in full screen; one-finger sideways drags turn the camera, two fingers pinch / pan,
 *                 two fingers up or down together tilt. One-finger orbit everywhere else (full screen, stand-alone).
 *                 "orbit": always one-finger orbit (round 5 behaviour). "scroll-y": always let vertical swipes through.
 *                 The mouse is never affected
 *   wheel         "always": the mouse wheel always zooms. Default: only on the stand-alone page, in full screen or with
 *                 ctrl / cmd held, so a plain wheel keeps scrolling the host page
 *   keyboard      "focus" (default: keys act when the replay has focus) | "global" (window; stand-alone page) | "none"
 *   onTime(sec, state)  called when the replay time changes: on seek, play / pause, the end, and while playing at most
 *                 every 100 ms. sec = seconds from match start; state = { playing, rate }
 *   onState(state)      called when playing, rate or full screen change: { playing, rate, fullscreen }; with the host
 *                 clock only when full screen changes
 *   onSelect(slot)      the selected robot changed from inside the replay ("R1".."B3" or null): chips, keys, the card's
 *                 close, Follow with nothing selected; also when handle.setCamera("follow") has to pick a robot. Not
 *                 called for handle.select()
 *   onCamera(id)        the camera changed from inside the replay: the menu, the card's Follow, a drag / pinch / wheel
 *                 that leaves a preset ("free"), the automatic re-pick of the default on a change of shape, and the
 *                 switch to "follow" when a robot is selected (opts.followSelected) and back when it is deselected, to
 *                 the preset before or "broadcast" (both also by handle.select()). Once per change. Not called for handle.setCamera()
 *   onLabels(on)        the labels (#) button was toggled inside the replay (true | false); not called for setLabels()
 *   onRequestPlay(), onRequestPause(), onRequestSeek(sec), onRequestRate(x)   "host" clock only, see clock
 *   fullscreenFallback  true forces the fill-the-window full screen even where element full screen exists (testing)
 *   standalone    true on our own page: safe-area insets always on, document title set
 *   perf          true logs simulation time, pictures drawn and frame-time stats to the console
 *   signal        AbortSignal: aborting while loading cleans up and rejects with an AbortError
 *
 * Resolves with the handle (also for a match the replay cannot show in full: see handle.status), without waiting for the
 * balls (handle.ballsReady):
 *   status        { ok, level, tracks: n of 6 robots with a measured track, launches: detected launches shown,
 *                   absent: the slots whose team did not play (meta.robots[slot].absent), e.g. ["B2"], [] when none,
 *                   names: true when the match has name states (frames.json tracks[slot].id_state, carried as
 *                   tracks[slot].ids), false otherwise,
 *                   headings: true when the match has measured headings (frames.json headings), false otherwise,
 *                   models: what each slot's robot is drawn as: { R1: "described" (the team's own description), or a
 *                   generic type: "wide_clear" | "wide_net" | "single" | "turret" | "twin", or "plain" (not known), ... },
 *                   balls: "pending" (none yet) | "partial" (up to some time of the match) | "done" (the whole match) |
 *                   "failed" (the match failed to load, or the balls could not be simulated: ok is then false),
 *                   reason, matchId, simulateMs (null until balls is "done"), convertMs (siteData only) } — ok is false
 *                   when the match cannot be replayed in full (no or partial tracks, no launches, or the data failed to
 *                   load; then reason says why and the view shows it). Did-not-play slots do not count against a full replay: with expected =
 *                   6 - absent.length, ok is tracks === expected and launches > 0, and reason reads "robot positions
 *                   were measured for X of expected robots";
 *                   level: "full" (every robot that played tracked, and launches) | "partial" (robots shown, something
 *                   missing) | "none" (no robot can be shown, or the data failed to load)
 *   ballsReady    a promise that resolves with status.balls when no more balls will come: "done" or "failed", or what it
 *                 was when the replay was destroyed before that. It never rejects
 *   whenBalls(sec)  null when the balls are there up to sec (seconds from match start) or no more will come, else a
 *                 promise that resolves then (also when the replay is destroyed): for a host that waits before it plays
 *   destroy()     stop, free the WebGL context, remove every listener, empty rootEl; the handle is dead afterwards
 *   play() / pause() / isPlaying()
 *   seek(sec)     seconds from match start, clamped to the tracked range
 *   getTime()     seconds from match start
 *   range         { start, end }: the tracked range in seconds from match start (start can be negative: pre-match)
 *   setRate(x) / getRate()   playback rate (1 = real time)
 *   cameras       [{ id, label }] in menu order (overview .. ds_B3, follow): the ids setCamera() accepts and the menu's
 *                 labels (the driver-station labels carry the team number, plus " DNP" for a team that did not play:
 *                 "Blue 2 station · 6725 DNP"); follow has disabled: true when no robot
 *                 can be shown
 *   setCamera(id) / getCamera()   getCamera() returns the id, "follow", or "free" after a drag / pinch / wheel or
 *                 opts.look. setCamera() never calls onCamera; setCamera("follow") with nothing selected selects the
 *                 first robot shown, like the menu, and calls onSelect for it
 *   setLook(look, dur = 0)   a free camera placed by the host. look: { target: [x, y, z], radius, az, pol, fov, roll }: it
 *                 looks at target from radius away; az is the direction from the target to the camera over the floor (0:
 *                 +x, pi/2: +y), pol its angle from straight up (0: from above); field metres and radians. fov, the
 *                 vertical lens angle in degrees, stays when the box changes size (not given: the usual lens for the
 *                 shape). roll, radians, turns the camera about its line of sight, anticlockwise seen from behind it, so
 *                 the picture turns clockwise (not given: 0). dur: seconds to glide there, 0 at once; it may be called
 *                 for every picture. getCamera() is then "free"; onCamera is not called. A look with a missing or
 *                 impossible number is ignored. setCamera() leaves it, lens and roll included
 *   select(slot | null) / getSelected()   the selected robot (does not call onSelect); a slot with no robot shown
 *                 (no measured track, or did not play) selects nothing
 *   setLabels(on) / getLabels()   team labels above the robots (does not call onLabels). With name states
 *                 (status.names) each label follows how sure the software is of that robot's name at that frame, as
 *                 the site's 2D map does (smoothed for display, sim.js smoothStates): confirmed, the label as always;
 *                 probable, an outlined label with the team number; unknown, the slot label (e.g. "B3") in grey, no
 *                 team number. While unknown the bumper on the robot model reads the slot label too, labels on or
 *                 off, so the model never shows a number the label does not. The selected robot's card header shows
 *                 the same text (grey while unknown), and the scrub bar marks its unknown stretches with a thin light
 *                 strip along its bottom edge. Without name states everything is as before
 *   debugNames()  for tests: { R1: { state, text, bumper }, ... } as drawn now (the last frame drawn): state
 *                 "C" | "P" | "U", or null on a match without name states; text the label's text; bumper the text on
 *                 the model's bumper. Whether labels are toggled on does not change it. A slot with no robot shown
 *                 (no measured track, or did not play) has { state: null, text: null, bumper: null }
 *   debugSeen()   for tests: { R1: { notSeen, forS, x, y, est, view }, ... } (est: on an estimated frame; view: seen only
 *                 in an alliance camera at that frame) as drawn at the last frame drawn: notSeen true while the
 *                 robot is not seen (see the top of this file), forS the seconds since it was last detected (0 when
 *                 seen), x / y where its model stands (field metres). A slot with no robot shown has all four null
 *   debugDraw()   for tests: { pictures: how many were drawn so far, inView: false while none is drawn because the
 *                 replay is out of view, ballsTo: the seconds from match start up to which there are balls (-Infinity:
 *                 none yet, Infinity: the whole match) }
 *   debugInput()  { pointers, gesture, touchAction, touchScroll, camera, az, pol, radius, roll, fov, aspect }: for tests
 *   debugSight(id, points, rays)   for tests: for the preset `id` at the current size, whether each [x, y, z] is in
 *                 the frame and (rays true) reachable from the eye past the field's opaque pieces
 *   enterFullscreen() / exitFullscreen() / isFullscreen()   element full screen of the replay where the browser has
 *                 it (call from a user gesture), else the fill-the-window mode with a close button
 *                 (also used when the browser refuses the request or has not answered it within 1.5 s)
 *
 * Host page: give rootEl a size (a height or an aspect-ratio; it is filled, min-height 200 px unless ui is "none") and keep it empty. Full
 * screen needs nothing inline; inside an iframe the iframe needs allow="fullscreen", or the fill-the-window mode is
 * used. The fill-the-window mode is position: fixed, so no ancestor of rootEl may have a transform, filter or contain.
 */
export async function mount(rootEl, opts = {}) {
  if (!rootEl || !rootEl.appendChild) throw new Error("mount: rootEl must be an element");
  const ac = new AbortController();            // every listener is registered with this signal
  const sig = { signal: ac.signal };
  const userSignal = opts.signal;
  const throwIfAborted = () => { if (userSignal && userSignal.aborted) { const e = new Error("mount aborted"); e.name = "AbortError"; throw e; } };

  // ------------------------------------------------------------------ DOM: a child host element with a shadow root
  const bare = opts.ui === "none";             // the picture alone: nothing over it, and it takes no input
  const host = document.createElement("div");
  host.className = "r3d-host";
  const HOST_CSS = "display:block!important;position:relative!important;width:100%!important;height:100%!important;" +
    (bare ? "pointer-events:none!important;" : "min-height:200px!important;") + "margin:0!important;padding:0!important;border:0!important;box-sizing:border-box!important;" +
    "overflow:hidden!important;background:#0b0e13!important;outline:none!important;";
  host.style.cssText = HOST_CSS;
  if (!bare) host.tabIndex = 0;
  rootEl.appendChild(host);
  const shadow = host.attachShadow({ mode: "open" });
  const style = document.createElement("style");
  style.textContent = CSS;
  const app = document.createElement("div");
  app.className = "r3d";
  app.innerHTML = TEMPLATE;
  shadow.append(style, app);
  const $ = (cls) => app.querySelector("." + cls);
  if (opts.standalone) app.classList.add("sa");
  if (bare) $("view").removeAttribute("tabindex");
  app.classList.toggle("bare", bare);
  const ui = bare ? { scoreBar: false, timeline: false, chips: false, camera: false, labels: false }
    : Object.assign({ scoreBar: true, timeline: true, chips: true, camera: true, labels: true }, opts.ui || {});
  const followSelected = opts.followSelected === undefined ? !bare : opts.followSelected !== false;
  const hostClock = opts.clock === "host";
  const touchOpt = opts.touch === "orbit" || opts.touch === "scroll-y" ? opts.touch : "auto";
  // a host callback (missing ones are skipped; errors in them are logged, never thrown into our handlers)
  const call = (name, ...args) => {
    const f = opts[name];
    if (typeof f !== "function") return;
    try { f(...args); } catch (e) { console.error(e); }
  };

  // teardown list (filled as things are made); destroy() runs it once
  const cleanups = [];
  let dead = false, raf = 0;
  const status = { ok: false, level: "none", tracks: 0, launches: 0, absent: [], names: false, headings: false, models: {}, balls: "pending", reason: "loading", matchId: null, simulateMs: null };

  // ------------------------------------------------------------------ full screen (works before the data is loaded)
  const fsb = $("fsBtn"), fsClose = $("fsClose");
  const nativeFs = !opts.fullscreenFallback && !!(host.requestFullscreen || host.webkitRequestFullscreen);
  let fallbackOn = false, saved = null;
  const fsElement = () => document.fullscreenElement || document.webkitFullscreenElement || null;
  const isFullscreen = () => fallbackOn || fsElement() === host;
  const shown_ = (v) => (v === "fullscreen" ? isFullscreen() : v !== false);
  const touchScroll = () => touchOpt === "scroll-y" || (touchOpt === "auto" && !opts.standalone && !isFullscreen());
  // classes that follow the mode: our score bar / timeline (ui), the view's touch-action (touch)
  // ovl: no timeline and no chips, so a shown camera menu / labels button are overlay controls; nobot: nothing at the
  // bottom at all. cardDirty: the one-line card (score bar hidden) needs its place and compression worked out again
  let cardDirty = true;
  function applyModes() {
    const time = shown_(ui.timeline), chips = shown_(ui.chips), cam = shown_(ui.camera), labels = shown_(ui.labels);
    app.classList.toggle("noscore", !shown_(ui.scoreBar));
    app.classList.toggle("notime", !time);
    app.classList.toggle("nochips", !chips);
    app.classList.toggle("nocam", !cam);
    app.classList.toggle("nolabels", !labels);
    app.classList.toggle("ovl", !time && !chips && (cam || labels));
    app.classList.toggle("nobot", !time && !chips && !cam && !labels);
    app.classList.toggle("tscroll", touchScroll());
    cardDirty = true;
  }
  applyModes();
  let onResizeHook = null;
  let fsWas = false;
  function fsChanged() {
    if (fallbackOn && fsElement() === host) exitFallback();   // a late real full screen replaces the fallback
    const on = isFullscreen();
    fsb.setAttribute("aria-pressed", String(on));
    fsb.title = on ? "Exit full screen" : "Full screen";
    fsb.setAttribute("aria-label", fsb.title);
    fsClose.hidden = !fallbackOn;
    app.classList.toggle("fb", fallbackOn);
    app.classList.toggle("sa", !!opts.standalone || on);
    applyModes();
    if (onResizeHook) onResizeHook();
    if (on !== fsWas) { fsWas = on; emitState(true); }
  }
  function enterFallback() {
    if (fallbackOn) return;
    const de = document.documentElement, b = document.body;
    saved = { host: host.style.cssText, de: de.style.overflow, body: b ? b.style.overflow : "" };
    host.style.cssText = HOST_CSS + "position:fixed!important;inset:0!important;left:0!important;top:0!important;" +
      "width:100vw!important;height:100vh!important;height:100dvh!important;max-width:none!important;max-height:none!important;" +
      "z-index:2147483000!important;min-height:0!important;";
    de.style.overflow = "hidden";
    if (b) b.style.overflow = "hidden";
    fallbackOn = true;
    fsChanged();
    host.focus({ preventScroll: true });
  }
  function exitFallback() {
    if (!fallbackOn) return;
    host.style.cssText = saved.host;
    document.documentElement.style.overflow = saved.de;
    if (document.body) document.body.style.overflow = saved.body;
    fallbackOn = false;
    fsChanged();
  }
  function enterFullscreen() {
    if (dead || bare || isFullscreen()) return;
    if (!nativeFs) { enterFallback(); return; }
    // Refused (no user gesture, an iframe without allow="fullscreen") or never answered (some embedded browser views
    // leave the request pending): use the fill-the-window mode instead
    let settled = false;
    const timer = setTimeout(() => { if (!settled && !dead && fsElement() !== host) enterFallback(); }, 1500);
    cleanups.push(() => clearTimeout(timer));
    try {
      const p = (host.requestFullscreen || host.webkitRequestFullscreen).call(host);
      if (p && p.then) p.then(() => { settled = true; }, () => { settled = true; clearTimeout(timer); if (!dead) enterFallback(); });
      else settled = true;                                    // old webkit: no promise, fullscreenchange follows
    } catch (_) { clearTimeout(timer); enterFallback(); }
  }
  function exitFullscreen() {
    if (fallbackOn) { exitFallback(); return; }
    if (fsElement() === host) {
      try {
        const p = (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        if (p && p.catch) p.catch(() => {});
      } catch (_) { /* already out */ }
    }
  }
  fsb.addEventListener("click", () => (isFullscreen() ? exitFullscreen() : enterFullscreen()), sig);
  fsClose.addEventListener("click", exitFullscreen, sig);
  document.addEventListener("fullscreenchange", fsChanged, sig);
  document.addEventListener("webkitfullscreenchange", fsChanged, sig);
  // Esc leaves the fill-the-window mode (the browser handles it for real full screen)
  document.addEventListener("keydown", (e) => { if (fallbackOn && e.key === "Escape") { exitFallback(); e.stopPropagation(); } }, { signal: ac.signal, capture: true });

  // state callbacks (set once the clock exists)
  let getState = () => ({ playing: false, rate: 1 });
  function emitState(fsChange) {
    if (dead || !opts.onState || (hostClock && !fsChange)) return;   // host clock: only full-screen changes
    try { opts.onState({ ...getState(), fullscreen: isFullscreen() }); } catch (e) { console.error(e); }
  }

  let ballsEnd;                    // resolves handle.ballsReady
  const ballsReady = new Promise((r) => { ballsEnd = r; });
  let ballWaits = [];              // handle.whenBalls: [{ sec, done }]
  const toldBalls = (upTo) => { ballWaits = ballWaits.filter((w) => w.sec > upTo || w.done()); };
  ballsReady.then(() => toldBalls(Infinity));
  let worker = null;               // the running simulation (sim-worker.js)
  const stopWorker = () => { if (worker) { worker.terminate(); worker = null; } };
  cleanups.push(stopWorker);

  // ------------------------------------------------------------------ the scene objects (for destroy)
  let renderer = null, scene = null, ctl = null, ro = null;
  function disposeScene() {
    if (!scene) return;
    const seen = new Set();
    const freeMat = (m) => {
      if (!m || seen.has(m)) return;
      seen.add(m);
      for (const v of Object.values(m)) if (v && v.isTexture && !seen.has(v)) { seen.add(v); v.dispose(); }
      m.dispose();
    };
    scene.traverse((o) => {
      if (o.geometry && !seen.has(o.geometry)) { seen.add(o.geometry); o.geometry.dispose(); }
      if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(freeMat);
      if (o.isLight && o.shadow && o.shadow.map) o.shadow.map.dispose();
    });
    scene.clear();
    scene = null;
  }
  function destroy() {
    if (dead) return;
    dead = true;
    cancelAnimationFrame(raf);
    if (fallbackOn) exitFallback();
    else if (fsElement() === host) exitFullscreen();
    ac.abort();
    if (ro) ro.disconnect();
    for (const f of cleanups.splice(0)) { try { f(); } catch (e) { console.error(e); } }
    disposeScene();
    if (renderer) {
      renderer.renderLists.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer = null;
    }
    app.innerHTML = "";
    host.remove();
    ballsEnd(status.balls);
  }
  if (userSignal) userSignal.addEventListener("abort", destroy, sig);

  const handle = {
    status, destroy, ballsReady, whenBalls: () => null,
    play: () => {}, pause: () => {}, isPlaying: () => false, seek: () => {}, getTime: () => 0, range: { start: 0, end: 0 },
    setRate: () => {}, getRate: () => 1, setCamera: () => {}, getCamera: () => null, setLook: () => {}, cameras: [], select: () => {}, getSelected: () => null,
    setLabels: () => {}, getLabels: () => true, debugInput: () => null, debugSight: () => null, debugNames: () => null, debugSeen: () => null, debugDraw: () => null,
    enterFullscreen, exitFullscreen, isFullscreen,
    get destroyed() { return dead; },
  };
  const fail = (msg) => {
    status.ok = false; status.level = "none"; status.reason = msg;
    stopWorker();
    status.balls = "failed"; ballsEnd(status.balls);
    const el = $("loading");
    if (el) { el.hidden = false; el.textContent = `Could not load the replay: ${msg}`; }
    return handle;
  };

  // ------------------------------------------------------------------ data
  let m, R;
  try {
    R = await load(opts.replay, "replay", userSignal || undefined);
    if (!R || R.v !== 1 || !(R.game === 2025 || R.game === 2026)) throw new Error("this match has no replay data");
    m = toMatch(R);
  } catch (e) {
    if (e && e.name === "AbortError") { destroy(); throw e; }
    console.error(e);
    return fail(e.message || String(e));
  }
  throwIfAborted();
  if (dead) return handle;
  if (!m || !Number.isFinite(m.fps) || !Number.isFinite(m.frames) || !Number.isFinite(m.f0) || !m.tracks) return fail("the match data is not a replay file");

  // the video's side of the field: +1 the camera stands past y = W (red on the left), -1 past y = 0 (red on the right:
  // sitedata.js redOnRight). The Broadcast and Follow views, the key light and the score bar's order go by it
  const is25 = m.game === 2025;
  app.classList.add(is25 ? "is25" : "is26");
  const side = m.red_right === true ? -1 : 1;
  app.classList.toggle("redright", side < 0);

  let geo, D;
  try {
    geo = is25 ? makeGeo2025() : makeGeo(FIELD_2026);
    D = decode(m, geo);
  } catch (e) {
    console.error(e);
    return fail(`the match data could not be read (${e.message})`);
  }
  if (dead) return handle;
  status.matchId = D.id || null;
  // the CAD models: the field's and those of the robots that play. cad[name]: the model once it is there
  const cad = {}, wanted = { field: opts.models === false ? null : fieldModel(m.game) };
  for (const s of SLOTS) wanted[s] = opts.models === false || (D.absent || {})[s] ? null : robotModel(m.game, D.robots[s].team);
  const coming = Object.fromEntries(Object.entries(wanted).filter(([, name]) => name).map(([k, name]) => [k, loadModel(name, sig.signal).then((x) => (cad[k] = x))]));
  if (Object.keys(coming).length) await Promise.race([Promise.all(Object.values(coming)), new Promise((done) => { setTimeout(done, MODEL_WAIT); })]);
  throwIfAborted();
  if (dead) return handle;
  // time: video frames, fractional, inside; seconds from the match start for the host
  const fps = D.fps, tStart = D.f0, tEnd = D.f1;
  const ev = D.events || {};
  const mStart = Number.isFinite(ev.match_start) ? ev.match_start : tStart;
  const toSec = (f) => (f - mStart) / fps;
  const toFrame = (sec) => Math.max(tStart, Math.min(tEnd, mStart + sec * fps));
  const tFirst = opts.time !== undefined && opts.time !== null && Number.isFinite(+opts.time) ? toFrame(+opts.time) : tStart;

  // ------------------------------------------------------------------ the balls (simulated away from the page)
  // sim: what has come so far (sim.S, final up to frame sim.upTo). onPart: brings a new part into the view, set once the
  // scene exists (nothing arrives before that: from here on mount() does not wait for anything)
  let sim = joinParts(D), onPart = null;
  const NO_BALLS = joinParts(D).S;
  function takePart(part) {
    sim.add(part);
    status.balls = part.last ? "done" : "partial";
    if (part.last) status.simulateMs = Math.round(part.last.ms);
    if (onPart) onPart(part);
    toldBalls(toSec(sim.upTo));
    if (part.last) ballsEnd(status.balls);
  }
  // without the worker: the same on the page, once the field and the robots have been drawn. It starts from the match data
  // again, because a worker that broke off may have changed the headings in D already
  function simulateHere(why) {
    stopWorker();
    console.warn("replay3d: the balls are simulated on the page itself:", why);
    requestAnimationFrame(() => setTimeout(() => {
      if (dead || status.balls === "failed") return;
      sim = joinParts(D);
      try {
        simulateInParts(decode(m, geo), tFirst, takePart);
      } catch (e) {
        console.error(e);
        ballsFailed(e);
      }
    }));
  }
  function ballsFailed(e) {
    sim = joinParts(D);
    status.balls = "failed"; status.ok = false;
    if (status.level === "full") status.level = "partial";
    status.reason = status.reason || `the fuel could not be simulated (${e.message})`;
    showProblem("The fuel could not be simulated.", "Shown: the robots, the field and the score bar.");
    if (onPart) onPart(null);
    ballsEnd(status.balls);
  }
  if (is25) { sim.upTo = Infinity; status.balls = "done"; ballsEnd("done"); }     // autoscout: 2025 simulates nothing
  else try {
    const w = worker = new Worker(new URL("./sim-worker.js", import.meta.url), { type: "module" });
    // (a message can still be on its way when the worker has been stopped)
    w.onmessage = ({ data }) => {
      if (dead || w !== worker) return;
      if (data.error) { simulateHere(data.error); return; }
      if (data.part.last) stopWorker();
      takePart(data.part);
    };
    // its script cannot be loaded, is blocked or is not understood (a browser without module workers)
    w.onerror = (e) => { e.preventDefault(); if (!dead && w === worker) simulateHere(e.message || "the worker could not be started"); };
    w.onmessageerror = () => { if (!dead && w === worker) simulateHere("a message from the worker could not be read"); };
    w.postMessage({ replay: R, start: tFirst });
  } catch (e) { simulateHere(e.message); }

  // absent: no robot shown (no measured track, or did not play); dnp: the team did not play this match (also absent).
  // Did-not-play slots do not count against a full replay
  const absent = D.absent || {}, dnp = D.dnp || {};
  const present = SLOTS.filter((s) => !absent[s]);
  const dnpSlots = SLOTS.filter((s) => dnp[s]);
  const expected = 6 - dnpSlots.length;
  const tracked = present.length;
  const shown = is25 ? m.pieces.length : D.launches.filter((q) => q.lf >= D.f0 && q.lf <= D.f1).length;
  status.tracks = tracked; status.launches = shown; status.absent = dnpSlots;
  status.names = !!D.hasNames;
  status.headings = !!D.hasHeadings;
  const models = Object.fromEntries(SLOTS.map((s) => [s, D.game === 2025 ? (LOOKS_2025[+D.robots[s].team] ? "described" : "plain") : modelOf(D.robots[s].team, D.eventKey)]));
  status.models = models;
  status.ok = tracked === expected && shown > 0;
  status.level = status.ok ? "full" : tracked > 0 ? "partial" : "none";
  status.reason = tracked === 0 ? "no robot positions were measured for this match"
    : tracked < expected ? `robot positions were measured for ${tracked} of ${expected} robots`
    : shown === 0 ? "no scoring or passing was seen in this match" : null;
  // the long text normally; in tiny boxes only the first sentence (CSS), so the middle of the field stays clear
  function showProblem(first, rest) {
    const el = $("msg"), a = document.createElement("span"), b = document.createElement("span");
    a.textContent = first; b.textContent = " " + rest; b.className = "msgMore";
    el.replaceChildren(a, b);
    el.hidden = false;
  }
  if (!status.ok) {
    const [first, rest] = tracked === 0 ? ["No robot positions were measured for this match.", "Shown: the field and what was scored."]
      : tracked < expected ? [`Robot positions were measured for ${tracked} of ${expected} robots.`, "The others are not shown."]
      : ["No scoring was seen in this match.", "Shown: the robots driving."];
    showProblem(first, rest);
  }

  const { L, W } = geo;
  const rect0 = host.getBoundingClientRect();
  const small = Math.min(rect0.width || 800, rect0.height || 600) < 600;

  // ------------------------------------------------------------------ renderer, scene, lights
  const canvas = $("view");
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch (e) {
    console.error(e);
    return fail("WebGL is not available in this browser");
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;      // keeps the alliance colours their own red and blue
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  scene = new THREE.Scene();
  scene.background = new THREE.Color(HALL);
  scene.fog = new THREE.Fog(HALL, 30, 70);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  camera.up.set(0, 0, 1);
  // Light: an even hall light from above (hemisphere), one key light high over the side of the
  // video's camera (so the shadows fall away from it on either side) that casts the shadows, and the environment picture
  // (look.js) for the metal and gloss parts and the robots
  try {
    const env = makeEnvironment(renderer);
    scene.environment = env.texture;
    scene.environmentIntensity = 0.52;
    cleanups.push(() => env.dispose());
  } catch (e) { console.warn("replay3d: no environment light", e); }
  const fill = new THREE.HemisphereLight(0xf6f8ff, 0x877c78, 3.5);
  fill.position.set(0, 0, 1);                         // the floor is XY, even when looking from the other side
  scene.add(fill);
  const sun = new THREE.DirectionalLight(0xfff6ec, 2.7);
  sun.position.set(L / 2 - 2.5 * side, W / 2 + 4.5 * side, 17);
  sun.target.position.set(L / 2, W / 2, 0);
  sun.castShadow = true;
  const sm = small ? 1024 : 2048;
  sun.shadow.mapSize.set(sm, sm);
  Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 8, bottom: -8, near: 2, far: 40 });
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);

  const { root: fieldRoot, refs, useCad } = (is25 ? buildField2025 : buildField)(geo, { small });
  scene.add(fieldRoot);
  // a model at hand is used at once, one still on its way when it comes
  const whenModel = (k, apply) => {
    if (cad[k]) apply(cad[k]);
    else if (coming[k]) coming[k].then((x) => { if (x && !dead) { apply(x); redraw(); } });
  };
  whenModel("field", useCad);

  // ------------------------------------------------------------------ robots
  // fine: rounder parts and more small ones; left out in a phone-size view, where they are not seen
  const fine = Math.min(rect0.width || 800, rect0.height || 600) >= 340, netMap = netTexture();
  const robots = {}, motion = {}, path = {};
  const pieces = is25 ? buildPieces(D, scene) : null;
  // where each robot's carried balls lie in its hopper: a loose heap of its own, the same all match
  const heapOf = (s) => hopperSlots(D.robots[s].type, SLOTS.indexOf(s), undefined, robots[s].hopper), heaps = {};
  if (pieces) computeHeadings(D, pieces.aims);            // robots turn to what they score on
  for (const s of SLOTS) {
    const r = D.robots[s];
    robots[s] = buildRobot(s, r.team, r.alliance, r.type, { fine, netMap, event: D.eventKey, game: m.game });
    heaps[s] = heapOf(s);
    path[s] = drawnPath(D.tracks[s]);
    if (!absent[s]) motion[s] = bodyMotion(D.tracks[s], D.shoot[s], fps, D.f0);
    robots[s].root.visible = !absent[s];
    // did not play: never drawn, labelled, ringed or flashed (root hidden; its parts too, in case anything shows root)
    if (dnp[s]) for (const o of [robots[s].label, robots[s].ring, robots[s].flash]) o.visible = false;
    scene.add(robots[s].root);
  }
  for (const s of SLOTS) whenModel(s, (x) => { robots[s].useCad(x); heaps[s] = heapOf(s); });
  cleanups.push(() => netMap.dispose());                    // not on any robot when none has a net
  // the label textures of the name states not on a sprite at the end (the ones on a sprite go with the scene)
  cleanups.push(() => { for (const s of SLOTS) robots[s].disposeLabels(); });

  // ------------------------------------------------------------------ fuel (instanced)
  function fuelBatch(flying) {
    const g = new THREE.SphereGeometry(BALL_R, fine ? (small ? 12 : 14) : 10, fine ? (small ? 8 : 10) : 7);
    for (const key of ["aFoam", "aShade"]) g.setAttribute(key, new THREE.InstancedBufferAttribute(new Float32Array(4 * MAXB), 4).setUsage(THREE.DynamicDrawUsage));
    const mesh = new THREE.InstancedMesh(g, fuelMaterial(COLORS.fuel, flying), MAXB);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.castShadow = !small;
    if (flying) mesh.renderOrder = -0.25;                  // after robot bodies, before clear walls
    scene.add(mesh);
    return mesh;
  }
  const air = fuelBatch(true), balls = fuelBatch(false), shadePile = pileShade(MAXB, BALL_R);
  // Key by life or storage slot, never the draw index (it changes on every launch). In this hue range only G moves.
  const dye = rng(479), shades = Array.from({ length: 1024 }, () => {
    const v = 1 + (2 * dye() - 1) * 0.17 / 0.7;
    return [v, v * (1 + (2 * dye() - 1) * 0.014 * 6 * (0.7 - 0.075) / 0.445)];
  });
  function uploadFuel(mesh, n) {
    mesh.count = n;
    if (!n) return;
    const { aFoam, aShade } = mesh.geometry.attributes;
    for (const a of [mesh.instanceMatrix, aFoam, aShade]) {
      a.clearUpdateRanges(); a.addUpdateRange(0, n * a.itemSize); a.needsUpdate = true;
    }
  }
  // soft contact shading on the carpet: one patch per ball (the balls' own matrices) and one per robot, two draw calls
  const patch = new THREE.PlaneGeometry(2, 2);
  const ballPatch = new THREE.InstancedMesh(patch, contactMaterial({ half: BALL_R * 1.95, core: 0.24, strength: 0.74, rise: [BALL_R * 1.05, BALL_R * 3] }), 1);
  ballPatch.instanceMatrix = balls.instanceMatrix;
  const botPatch = new THREE.InstancedMesh(patch, contactMaterial({ half: 0.72, core: 0.5, strength: 0.72, rise: [0.05, 0.4], box: true }), 6);
  for (const o of [ballPatch, botPatch]) { o.frustumCulled = false; o.renderOrder = -1; scene.add(o); }
  const botM = new THREE.Matrix4();
  // unsourced launches (the simulation had no ball for them): faint, they vanish when they come down
  const MAXG = 64;
  const ghosts = new THREE.InstancedMesh(balls.geometry, new THREE.MeshBasicMaterial({ color: 0xf5e7a8, transparent: true, opacity: 0.3, depthWrite: false }), MAXG);
  ghosts.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  ghosts.frustumCulled = false;
  scene.add(ghosts);
  if (is25) for (const o of [balls, air, ballPatch, ghosts]) o.count = 0;      // no FUEL in 2025: nothing else sets these

  // contact sparks (pooled)
  const sparks = [];
  for (let k = 0; k < 4; k++) {
    const sp = new THREE.Mesh(new THREE.RingGeometry(0.2, 0.28, 32), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
    sp.visible = false;
    scene.add(sp);
    sparks.push(sp);
  }

  // last score-bar fuel increment per frame (hub flash); they come with the first balls
  const lastInc = {};
  function hubTimes(hubFlash) {
    for (const al of ["red", "blue"]) {
      const a = new Int32Array(D.N).fill(-1e6);
      let j = 0;
      const inc = hubFlash[al];
      for (let f = 0; f < D.N; f++) { while (j < inc.length && inc[j] <= f) j++; a[f] = j ? inc[j - 1] : -1e6; }
      lastInc[al] = a;
    }
  }
  if (!is25) hubTimes(NO_BALLS.hubFlash);

  // ------------------------------------------------------------------ when to draw
  // stale: the picture on screen no longer shows how things are. The time and the camera are compared in loop();
  // everything else that changes what is seen calls redraw()
  let stale = true;
  const redraw = () => { stale = true; };
  // out of view (scrolled away, or hidden by the page) nothing is drawn; without the observer it counts as in view
  let onScreen = true;
  if (typeof IntersectionObserver === "function") {
    const io = new IntersectionObserver((es) => { onScreen = es[es.length - 1].isIntersecting; if (onScreen) redraw(); });
    io.observe(host);
    cleanups.push(() => io.disconnect());
  }
  const inView = () => onScreen || isFullscreen();
  // the browser may have dropped the picture: the graphics context was lost, or the tab was in the background
  canvas.addEventListener("webglcontextrestored", redraw, sig);
  document.addEventListener("visibilitychange", redraw, sig);

  // ------------------------------------------------------------------ camera
  ctl = new OrbitCam(camera, canvas, { bounds: [-3, L + 3, -3, W + 3], signal: ac.signal, still: bare });
  let camMode = "broadcast";
  let selected = null;
  const hud = $("hud"), bar = $("bar"), camSel = $("cam");
  // lenses (vertical angle in degrees, as three.js wants it). The usual lens: 40 degrees, 52 when portrait. The
  // driver-station views have a human-like lens: DS_HFOV degrees across, turned into the vertical angle for the box's
  // shape, at most DS_VCAP degrees so a tall portrait box does not stretch into a near-fisheye
  const DS_HFOV = 105, DS_VCAP = 110;
  // the station eye: metres behind the alliance wall's field face (a driver box allows about 1). Further back than about
  // 0.7 m, station 3's view of the far corner on the depot side passes through the solid TOWER WALL next to it
  const DS_BACK = 0.65;
  const baseFov = (asp) => (asp < 0.9 ? 52 : 40);
  const dsFov = (asp) => Math.min(DS_VCAP, 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(DS_HFOV / 2)) / asp)));
  const isDs = (name) => /^ds_[RB][123]$/.test(name);
  // lensWide: the station lens is on (a station view, or the free camera reached from one by a drag, pinch or wheel)
  // lensOwn: the lens of a look placed by the host (setLook), until a preset is chosen
  let lensWide = false, lensOwn = null;
  const boxAsp = () => (canvas.clientWidth || 1) / (canvas.clientHeight || 1);
  const lensFov = () => (lensOwn !== null ? lensOwn : lensWide ? dsFov(boxAsp()) : baseFov(boxAsp()));
  // a preset as { target, radius, az, pol, fov }; no side effects (also used by debugSight)
  function view(name) {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1, asp = w / h;
    // keep the field clear of the score bar on top and the controls at the bottom
    const hTop = shown_(ui.scoreBar) ? hud.getBoundingClientRect().height * 0.75 : 30, hBot = bar.getBoundingClientRect().height + 10;
    const useH = Math.max(0.3 * h, h - hTop - hBot), lift = (hBot - hTop) / 2;
    const fov = isDs(name) ? dsFov(asp) : baseFov(asp);
    const tv0 = Math.tan(THREE.MathUtils.degToRad(fov / 2)), th = tv0 * asp, tv = tv0 * (useH / h);
    const portrait = asp < 0.9;
    const v = view0(name);
    if (v && !v.fov) v.fov = fov;
    return v;
    function view0(name) {
    // autoscout: the event's real wide camera where it is known, else a made-up one on the side the video is filmed from
    if (name === "broadcast" && m.camera) return broadcastView(m.camera, asp, [L, W], bare ? {} : { free: useH / h, lift: lift / h });
    if (name === "broadcast" || name === "raised") {
      const r = Math.min(42, Math.max(9, ((L / 2 + 0.8) / th) * (asp > 1.9 ? 1.0 : 0.93)));
      return { target: [L / 2, W / 2 + (portrait ? 0 : 0.4 * side), 0], radius: r, az: side * Math.PI / 2, pol: portrait ? 0.72 : 0.98 };
    }
    if (name === "overview") {
      // a raised 3D view that fills the view: along the field when portrait, else from the video's side
      if (!portrait) return view0("raised");
      const pol = 0.62, r = Math.min(40, Math.max((W / 2 + 0.6) / th, ((L / 2) * Math.cos(pol) + 1.2) / tv));
      const d = (lift / h) * 2 * r * tv0;
      return { target: [L / 2 - 0.6 - d, W / 2, 0], radius: r, az: Math.PI, pol };
    }
    if (name === "top") {
      const r = portrait ? Math.max((W / 2 + 0.5) / th, (L / 2 + 0.6) / tv) : Math.max((L / 2 + 0.6) / th, (W / 2 + 0.6) / tv);
      const d = (lift / h) * 2 * r * tv0; // world metres to move the field centre up by `lift` pixels
      if (portrait) return { target: [L / 2 - d, W / 2, 0], radius: r, az: Math.PI, pol: 0.001 };
      return { target: [L / 2, W / 2 + d, 0], radius: r, az: Math.PI / 2, pol: 0.001 };
    }
    if (name === "red" || name === "blue") {
      const o = name === "red" ? 1 : -1;
      const r = Math.min(30, Math.max(8, ((W / 2 + 0.6) / th) * 0.95));
      return { target: [L / 2 + o * (portrait ? 1.0 : 1.6), W / 2, 0], radius: r * 1.22, az: name === "red" ? 0 : Math.PI, pol: 1.06 };
    }
    const ds = /^ds_([RB])([123])$/.exec(name);
    if (ds) {
      // a driver's eye view through the alliance wall's clear sheet, from the centre of the official station span
      // (geo.stations: manual 5.9 Figure 5-14, FE-2026 sheets 3 and 7). Station 1 is at the DEPOT end, 3 next to the
      // OUTPOST, the TOWER WALL between 2 and 3. Eye: a standing driver DS_BACK behind the wall's field face (behind the
      // 12.25 in shelf, in front of the drivers' silhouettes), 1.65 m up (both est.), so the station's posts, top rail
      // and diamond plate frame the view as they would. Aim: halfway (in direction) between the two far corners of the
      // own alliance zone, at the zone's field-side line, so both sides of the zone are in view; the end stations look
      // inward. Nothing is lifted clear of the wall, the hub or the tower.
      const blue = ds[1] === "B", n = +ds[2], o = blue ? -1 : 1, xw = blue ? 0 : L;
      const yc = geo.stations[blue ? "blue" : "red"][n].yc;
      const E = [xw + o * DS_BACK, yc, 1.65];
      const zx = blue ? geo.zb.blue_alliance_zone[1] : geo.zb.red_alliance_zone[0];   // the zone's field-side line
      const u = [0.55, W - 0.55].map((y) => { const dx = zx - E[0], dy = y - E[1], k = Math.hypot(dx, dy); return [dx / k, dy / k]; });
      const ax = u[0][0] + u[1][0], ay = u[0][1] + u[1][1], ak = Math.hypot(ax, ay);
      const reach = (zx - E[0]) / (ax / ak);                                              // along the aim to the zone line
      const T = [E[0] + (ax / ak) * reach, E[1] + (ay / ak) * reach, 0.6];
      const dx = E[0] - T[0], dy = E[1] - T[1], dz = E[2] - T[2], r = Math.hypot(dx, dy, dz);
      return { target: T, radius: r, az: Math.atan2(dy, dx), pol: Math.acos(dz / r) };
    }
    return null;
    }
  }
  // for tests: where the preset `name` puts the eye for the current box shape, whether each point [x, y, z] is inside
  // the frame, and (rays) whether a straight line from the eye reaches it without passing through a solid field piece
  // (glass, nets and other see-through materials, robots and balls do not count)
  function debugSight(name, pts, rays = false) {
    const v = view(name);
    if (!v) return null;
    const cam = new THREE.PerspectiveCamera(v.fov, boxAsp(), 0.1, 200);
    const T = new THREE.Vector3(...v.target), sp = Math.sin(v.pol);
    cam.position.set(T.x + Math.cos(v.az) * sp * v.radius, T.y + Math.sin(v.az) * sp * v.radius, T.z + Math.cos(v.pol) * v.radius);
    cam.up.set(0, 0, 1); cam.lookAt(T); cam.rotateZ(v.roll || 0); cam.updateMatrixWorld();
    if (v.shift) cam.view = { enabled: true, fullWidth: 1, fullHeight: 1, offsetX: v.shift[0], offsetY: v.shift[1], width: 1, height: 1 };
    cam.updateProjectionMatrix();
    let solid = null;
    if (rays) {
      solid = [];
      fieldRoot.updateMatrixWorld(true);
      fieldRoot.traverse((o) => { if (o.isMesh && !(o.material && o.material.transparent) && o.visible) solid.push(o); });
    }
    const rc = new THREE.Raycaster();
    const out = pts.map(([x, y, z]) => {
      const P = new THREE.Vector3(x, y, z), q = P.clone().project(cam);
      const inFrame = q.z < 1 && q.z > -1 && Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1;
      let clear = null;
      if (rays) {
        const d = P.clone().sub(cam.position), dist = d.length();
        rc.set(cam.position, d.normalize()); rc.near = 0; rc.far = dist - 0.03;
        clear = !rc.intersectObjects(solid, false).some((hit) => hit.point.z > 0.02);
      }
      return { inFrame, clear };
    });
    return { fov: v.fov, view: [canvas.clientWidth, canvas.clientHeight], eye: cam.position.toArray().map((k) => +k.toFixed(3)), target: v.target.map((k) => +k.toFixed(3)), points: out };
  }
  // camAuto: no camera chosen yet by the visitor or the host, so a change of shape (e.g. entering full screen on a
  // phone) picks the default for the new shape: overview when portrait, else broadcast
  let camAuto = true, ready = false;
  let camBefore = null;            // the preset to go back to when a robot followed because it was selected is deselected
  const shapeCam = () => (host.clientWidth / Math.max(1, host.clientHeight) < 0.9 ? "overview" : "broadcast");
  // src: "user" (the visitor, inside the replay), "host" (a handle call or an option: no onCamera), "side" (a side
  // effect of something else, e.g. the followed robot deselected), "auto" (the default re-picked for a new shape).
  // onCamera fires once per change of id, for every source but "host"
  // autoscout: in a small box the followed robot sits above its card, not behind it
  const followZ = () => (host.clientHeight < TINY_H ? -0.8 : 0.3);
  function setCam(name, dur = 0.9, src = "auto") {
    if (src === "user" || src === "host") camAuto = false;
    if (name === "follow" && !present.length) name = "broadcast";
    const prev = camMode;
    camMode = name;
    if (name !== "follow") camBefore = null;
    redraw();
    camSel.value = name;
    $("cardFollow").hidden = name === "follow"; cardDirty = true;   // nothing to offer while it follows
    lensWide = isDs(name); lensOwn = name === "broadcast" && m.camera ? view(name).fov : null;   // every preset sets the lens it needs: the station lens, or back to the usual one
    if (name === "follow") {
      if (!selected) select(present[0], "side");
      const s = selected;
      const p = drawnPose(s, t);
      ctl.goTo({ target: [p.x, p.y, followZ()], radius: small ? 7 : 6, az: side * Math.PI / 2, pol: 0.92, fov: lensFov() }, dur); // from the video's side, high: never behind a wall
      ctl.setFollow(() => { const q = drawnPose(s, t); return new THREE.Vector3(q.x, q.y, followZ()); });
    } else {
      ctl.follow = null;
      const v = view(name);
      if (v) ctl.goTo(v, dur);
    }
    if (ready && src !== "host" && name !== prev) call("onCamera", name);
  }
  // a free camera placed by the host (handle.setLook, opts.look); cheap enough for every picture
  function setLook(look, dur = 0) {
    const { target, radius, az, pol, fov = null, roll = 0 } = look || {};
    if (!Array.isArray(target) || target.length !== 3 || ![...target, radius, az, pol, roll].every(Number.isFinite) || radius <= 0) return;
    if (fov !== null && !(fov > 0 && fov < 180)) return;
    if (camMode !== "free") {
      camMode = "free"; camSel.value = "free"; ctl.follow = null; camBefore = null;
      $("cardFollow").hidden = false; cardDirty = true;
    }
    camAuto = false; lensWide = false; lensOwn = fov;
    ctl.goTo({ target, radius, az, pol, roll, fov: lensFov() }, dur > 0 ? dur : 0);
  }
  // the wheel zooms on the stand-alone page and in full screen; embedded in a page it needs ctrl / cmd (opts.wheel)
  ctl.wheelNeedsModifier = () => !(opts.standalone || opts.wheel === "always" || isFullscreen());
  ctl.onUser = () => {
    camAuto = false;
    if (camMode !== "follow" && camMode !== "free") { camMode = "free"; camSel.value = "free"; if (ready) call("onCamera", "free"); }
  };
  ctl.touchScroll = touchScroll;

  // ------------------------------------------------------------------ time
  let t = tFirst, playing = false, speed = 1;
  // Host clock: the page sends whole video frames, 30 a second and not evenly spaced, and a video player's own reports
  // jump a little. Drawn as they come the robots move at half the rate of the camera. So while it plays the drawn time
  // runs on by itself at the page's speed and is steered (a few per cent faster or slower) to the time last sent. A seek
  // (further off than HOST_JUMP_S) and everything while paused is drawn exactly as sent; without news it stops.
  const HOST_JUMP_S = 0.2, HOST_WAIT_S = 0.3;
  const sent = { t: tFirst, at: NaN };
  function hostSeek(f) {
    sent.t = f; sent.at = NaN;
    if (!playing || Math.abs(f - t) > HOST_JUMP_S * fps * Math.max(1, speed)) t = f;
  }
  function hostRun(now, dt) {
    if (!(sent.at === sent.at)) sent.at = now;
    const since = Math.max(0, now - sent.at) / 1000, rate = fps * speed;
    const goal = Math.min(tEnd, sent.t + Math.min(since, HOST_WAIT_S) * rate);
    const next = t + dt * rate * (1 + Math.max(-0.5, Math.min(0.5, (3 * (goal - t)) / rate)));
    t = since > HOST_WAIT_S ? goal : Math.min(tEnd, next);
  }
  getState = () => ({ playing, rate: speed });
  let lastEmit = -1, lastEmitT = NaN;
  function emitTime(force) {
    if (dead || !opts.onTime || hostClock) return;
    const now = performance.now();
    if (!force && (t === lastEmitT || now - lastEmit < 100)) return;
    lastEmit = now; lastEmitT = t;
    try { opts.onTime(toSec(t), { playing, rate: speed }); } catch (e) { console.error(e); }
  }

  // ------------------------------------------------------------------ HUD + controls
  $("mname").textContent = `${D.label || ""}`;
  $("mevent").textContent = `${D.event || ""}`;
  if (opts.standalone) document.title = `${D.label} ${D.event || ""} · 3D replay`;
  const chips = $("chips");
  for (const s of SLOTS) {
    const r = D.robots[s];
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.slot = s;
    if (dnp[s]) {
      // did not play: the number struck through and a small DNP tag (same class names as the 2D site); does nothing
      b.className = `chip ${r.alliance} dnp`;
      const num = document.createElement("span"), tag = document.createElement("span");
      num.className = "pk-t"; num.textContent = r.team || s;
      tag.className = "pk-dnp"; tag.textContent = "DNP";
      b.append(num, tag);
      b.title = `${r.team ? "Team " + r.team : s} (${s}): did not play this match`;
      b.disabled = true;
      chips.appendChild(b);
      continue;
    }
    b.className = `chip ${r.alliance}`;
    b.textContent = r.team || s;
    b.title = `${r.team ? "Team " + r.team : s} (${s})${absent[s] ? ": no measured position" : ""}`;
    b.disabled = !!absent[s];
    b.addEventListener("click", () => select(selected === s ? null : s, "user"), sig);
    chips.appendChild(b);
  }
  for (const s of SLOTS) {
    const op = camSel.querySelector(`option[value="ds_${s}"]`), r = D.robots[s];
    const who = r.team ? " · " + r.team + (dnp[s] ? " DNP" : "") : dnp[s] ? " · DNP" : "";
    if (op) op.textContent = `${r.alliance === "red" ? "Red" : "Blue"} ${s[1]} station${who}`;
  }
  if (!present.length) camSel.querySelector('option[value="follow"]').disabled = true;
  // the camera menu's entries for the host (handle.cameras): same ids as setCamera(), same labels as the menu
  const cameras = Object.freeze([...camSel.querySelectorAll("option")].filter((o) => o.value !== "free")
    .map((o) => Object.freeze(o.disabled ? { id: o.value, label: o.textContent, disabled: true } : { id: o.value, label: o.textContent })));
  // team signs on the driver stations: the team number in the alliance colour (slot order taken as station order)
  for (const s of SLOTS) {
    const r = D.robots[s], mat = refs.dsSign && refs.dsSign[r.alliance] && refs.dsSign[r.alliance][+s[1]];
    if (!mat) continue;
    const c = document.createElement("canvas");
    const w = 256, h = Math.round(256 / refs.dsSignAspect);
    c.width = w; c.height = h;
    const g2 = c.getContext("2d");
    g2.fillStyle = "#08080a"; g2.fillRect(0, 0, w, h);
    g2.fillStyle = r.alliance === "red" ? "#ff4038" : "#4a98ff";
    g2.font = "bold 88px system-ui, sans-serif"; g2.textAlign = "center"; g2.textBaseline = "middle";
    g2.fillText(String(r.team || s), w / 2, h * 0.54, w - 20);
    const tx = new THREE.CanvasTexture(c);
    tx.colorSpace = THREE.SRGBColorSpace;
    mat.map = tx; mat.color.set(0xffffff); mat.needsUpdate = true;
  }
  const about = $("about"), card = $("card");
  let hudKey = "";
  // chips that do not all fit scroll sideways: fade the right edge until the end is reached
  function chipsMore() {
    const more = chips.scrollWidth > chips.clientWidth + 1;
    chips.classList.toggle("more", more);
    chips.classList.toggle("end", more && chips.scrollLeft + chips.clientWidth >= chips.scrollWidth - 2);
  }
  chips.addEventListener("scroll", chipsMore, { passive: true, signal: ac.signal });
  // the scrub bar's painter once it exists (it marks the selected robot's unknown-name stretches)
  let redrawScrub = () => {};
  // src: "user" (the visitor, inside the replay) or "side" (a side effect, e.g. Follow with nothing selected) call
  // onSelect when the selection changes; "host" (handle.select, opts.select) does not
  function select(s, src = "host") {
    if (s && (absent[s] || !SLOTS.includes(s))) s = null;
    const before = selected;
    selected = s || null;
    if (D.hasNames && selected !== before) redrawScrub();
    for (const b of chips.children) b.classList.toggle("on", b.dataset.slot === selected);
    for (const k of SLOTS) robots[k].ring.visible = k === selected;
    card.hidden = !selected;
    if (!selected && camMode === "follow") setCam(camBefore || "broadcast", 0.9, "side");
    else if (selected && camMode === "follow") setCam("follow", 0.6, "side");
    else if (selected && selected !== before && ready && followSelected) {
      const back = camAuto ? shapeCam() : camMode === "free" ? null : camMode;
      setCam("follow", 0.9, "side");
      camBefore = back;
    }
    hudKey = ""; cardDirty = true;
    redraw();
    if (src !== "host" && selected !== before) call("onSelect", selected);
  }
  $("cardClose").addEventListener("click", () => select(null, "user"), sig);
  $("cardFollow").addEventListener("click", () => setCam("follow", 0.9, "user"), sig);
  camSel.addEventListener("change", (e) => { if (e.target.value !== "free") setCam(e.target.value, 0.9, "user"); }, sig);
  const speedBtn = $("speed"), playBtn = $("play");
  // host clock: these only change what our controls show, and emit nothing
  function setSpeed(v) {
    v = Math.min(16, Math.max(0.1, +v || 1));
    if (v === speed) return;
    speed = v;
    speedBtn.textContent = `${v}×`;
    emitState(); emitTime(true);
  }
  speedBtn.addEventListener("click", () => {
    const k = SPEEDS.indexOf(speed);
    const next = SPEEDS[k < 0 ? 1 : (k + 1) % SPEEDS.length];
    if (hostClock) call("onRequestRate", next);
    else setSpeed(next);
  }, sig);
  function setPlaying(p) {
    p = !!p;
    if (p && t >= tEnd - 1 && !hostClock) t = tStart;
    const changed = p !== playing;
    playing = p;
    playBtn.textContent = p ? "❚❚" : "▶";
    playBtn.setAttribute("aria-label", p ? "Pause" : "Play");
    if (hostClock) { sent.at = NaN; if (!p) t = sent.t; }
    if (changed) { emitState(); emitTime(true); }
  }
  const togglePlay = () => {
    if (hostClock) call(playing ? "onRequestPause" : "onRequestPlay");
    else setPlaying(!playing);
  };
  playBtn.addEventListener("click", togglePlay, sig);
  let labelsOn = true;
  const labelsBtn = $("labels");
  function setLabelsOn(v, src) {
    v = !!v;
    if (v === labelsOn) return;
    labelsOn = v;
    labelsBtn.classList.toggle("on", v);
    redraw();
    if (src === "user") call("onLabels", v);
  }
  labelsBtn.addEventListener("click", () => setLabelsOn(!labelsOn, "user"), sig);
  labelsBtn.classList.add("on");
  // on a phone the About panel fills the whole page, above everything of the host page: a modal dialog is in the
  // browser's top layer, so no stacking or clipping of the page can cover it. Elsewhere it lies over the view
  const PHONE = "(max-width: 640px), (max-height: 500px) and (pointer: coarse)";
  function openAbout() {
    about.hidden = false; hudKey = ""; app.classList.add("aboutSeen"); cardDirty = true;
    if (about.showModal && !about.open && window.matchMedia(PHONE).matches) {
      about.classList.add("page");
      try { about.showModal(); } catch (e) { about.classList.remove("page"); }
    }
    about.querySelector(".panel").focus({ preventScroll: true });      // so that Escape closes it, also with keyboard "none"
  }
  function closeAbout() {
    about.hidden = true;
    if (about.open) about.close();
    about.classList.remove("page");
  }
  about.addEventListener("close", closeAbout, sig);      // closed by the browser, e.g. the back gesture
  about.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); closeAbout(); } }, sig);
  $("aboutBtn").addEventListener("click", openAbout, sig);
  $("aboutClose").addEventListener("click", closeAbout, sig);
  about.addEventListener("click", (e) => { if (e.target === about) closeAbout(); }, sig);
  // a click on the view gives the replay the keyboard focus (keyboard: "focus")
  const kb = bare ? "none" : opts.keyboard || "focus";
  canvas.addEventListener("pointerdown", () => { if (kb === "focus" && document.activeElement !== host) host.focus({ preventScroll: true }); }, sig);
  function onKey(e) {
    const tgt = (e.composedPath && e.composedPath()[0]) || e.target;
    if (tgt && (tgt.tagName === "SELECT" || tgt.tagName === "INPUT" || tgt.tagName === "TEXTAREA" || tgt.isContentEditable)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === " " || e.key === "k") { togglePlay(); e.preventDefault(); }
    else if (e.key === "ArrowRight") { userSeek(t + fps * (e.shiftKey ? 1 : 5)); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { userSeek(t - fps * (e.shiftKey ? 1 : 5)); e.preventDefault(); }
    else if (e.key >= "1" && e.key <= "6") { const s = SLOTS[+e.key - 1]; if (!dnp[s]) select(s, "user"); }   // did not play: nothing
    else if (e.key === "Escape" || e.key === "0") { if (!about.hidden) closeAbout(); else select(null, "user"); }
  }
  if (kb === "global") window.addEventListener("keydown", onKey, sig);
  else if (kb === "focus") host.addEventListener("keydown", onKey, sig);

  // about panel: match facts
  const off = m.official || {};
  const played = SLOTS.filter((s) => !dnp[s]), teamsEl = $("aboutTeams");
  const share = R.robots.filter((r) => Number.isFinite(r.seen)).map((r) => `${r.team} ${Math.round(r.seen * 100)}%`);
  teamsEl.textContent = (share.length ? `Seen by a camera, share of the match: ${share.join(", ")}. ` : "") + (R.score.length ? "" : "This match was processed before the running score was kept, so only the final score shows. ") +
    (m.sideKnown ? "" : "Which side the camera filmed from is not recorded for this match.");
  for (const e of app.querySelectorAll(".aboutScore")) e.hidden = !R.score.length;
  function aboutStats() {
    const st = sim.S.stats;        // null until the whole match is simulated
    $("aboutStats").textContent = (status.reason ? `Not a full replay: ${status.reason}. ` : "") + (is25
      ? `${m.pieces.filter((q) => q.kind[0] === "L").length} coral and ${m.pieces.filter((q) => q.kind[0] !== "L").length} algae scored; a camera saw ${m.pieces.filter((q) => q.seen).length} of the coral land.`
      : `${shown} shots and passes seen. ` + (st ? `${st.misses} drawn as misses, ${st.unseenFromRobot} added for credited fuel with no shot seen.` : status.balls === "failed" ? "" : "The fuel is still being simulated."));
  }
  aboutStats();
  $("aboutFacing").hidden = !m.headings;
  $("aboutFloor").hidden = !m.seenFuel;
  for (const e of app.querySelectorAll(".aboutFaced")) e.hidden = !!m.headings;
  $("aboutNames").hidden = !D.hasNames;   // what the label styles mean, only on a match with name states
  app.querySelector(".keyHelp").hidden = opts.keyboard === "none";

  // ------------------------------------------------------------------ scrub bar
  const scrub = $("scrub"), sc = $("scrubc"), headpos = $("headpos");
  const phaseSegs = [];
  {
    const ph = D.ov.phase || [], sn = D.ov.shift_num || [], ra = D.ov.red_arrow || [], ba = D.ov.blue_arrow || [];
    let cur = null, a = tStart;
    const key = (f) => {
      const p = ph[f];
      if (p === "auto") return "AUTO";
      if (p === "teleop") { const k = sn[f]; return k === 1 ? "T" : k >= 2 && k <= 5 ? `S${k - 1}` : k === 6 ? "END" : "T"; }
      if (p === "transition") return "pause";
      return p || "–";
    };
    for (let f = tStart; f <= tEnd + 1; f++) {
      const k = f <= tEnd ? key(f) : null;
      if (k !== cur) {
        if (cur !== null) {
          const mid = Math.floor((a + f) / 2);
          phaseSegs.push({ a, b: f, k: cur, red: ra[mid] === 1, blue: ba[mid] === 1 });
        }
        cur = k; a = f;
      }
    }
  }
  function drawScrub() {
    const dpr = window.devicePixelRatio || 1, w = scrub.clientWidth, h = scrub.clientHeight;
    if (!w || !h) return;
    sc.width = Math.round(w * dpr); sc.height = Math.round(h * dpr);
    const g = sc.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const X = (f) => ((f - tStart) / Math.max(1, tEnd - tStart)) * w;
    for (const s of phaseSegs) {
      const x0 = X(s.a), x1 = X(s.b);
      let c = "#2a2f38";
      if (s.k === "AUTO") c = "#8a6d12";
      else if (s.k === "pause") c = "#1b1f26";
      else if (s.k === "T" || s.k === "END") c = "#5b4a8c";
      else if (s.k.startsWith("S")) c = s.red && !s.blue ? "#8e2430" : s.blue && !s.red ? "#2346a0" : "#5b4a8c";
      g.fillStyle = c; g.fillRect(x0, 0, x1 - x0, h);
      g.fillStyle = "rgba(0,0,0,0.55)"; g.fillRect(x1 - 1, 0, 1, h);
      const lab = s.k === "pause" || s.k === "–" ? "" : s.k;
      if (lab && x1 - x0 > 18) {
        g.fillStyle = "rgba(255,255,255,0.85)"; g.font = "600 10px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "top";
        g.fillText(lab, (x0 + x1) / 2, 2);
      }
    }
    // launch (2025: scoring) ticks: red on top, blue at the bottom
    for (const q of is25 ? m.pieces.map((e) => ({ lf: e.f, al: e.al })) : D.launches) {
      if (q.lf < tStart || q.lf > tEnd) continue;
      const x = X(q.lf);
      g.fillStyle = q.al === "red" ? is25 ? "#ff9a9a" : "rgba(255,150,150,0.55)" : is25 ? "#a9c4ff" : "rgba(160,190,255,0.55)";
      const tw = is25 ? 2 : 1;
      if (q.al === "red") g.fillRect(x, h * 0.42, tw, h * 0.2); else g.fillRect(x, h * 0.68, tw, h * 0.2);
    }
    // the selected robot's unknown-name stretches (smoothed, as its label shows them): a thin light strip along the
    // bottom edge. Nothing with no selection or on a match without name states
    if (selected && D.hasNames) {
      g.fillStyle = "rgba(236,239,244,0.92)";
      for (const [a, b] of unknownRuns(selected)) {
        const x0 = X(Math.max(tStart, a)), x1 = X(Math.min(tEnd + 1, b));
        if (x1 > x0) g.fillRect(x0, h - 2, Math.max(1, x1 - x0), 2);
      }
    }
  }
  redrawScrub = drawScrub;
  // per slot: [[first frame, end frame (exclusive)], ...] where the smoothed name state is U (absolute frames)
  const unknownCache = {};
  function unknownRuns(s) {
    if (unknownCache[s]) return unknownCache[s];
    const nm = D.tracks[s].name, out = [];
    if (nm) for (let i = 0; i < nm.length;) {
      let j = i;
      while (j < nm.length && nm[j] === nm[i]) j++;
      if (nm[i] === "U") out.push([D.f0 + i, D.f0 + j]);
      i = j;
    }
    return (unknownCache[s] = out);
  }
  let scrubbing = false, lastReq = NaN;
  function seekFrame(f) { t = Math.max(tStart, Math.min(tEnd, f)); emitTime(true); }
  // a seek the visitor asked for with our controls: done here (own clock) or requested from the host (host clock; the
  // scrub bar shows the dragged time meanwhile)
  function userSeek(f) {
    f = Math.max(tStart, Math.min(tEnd, f));
    if (!hostClock) { seekFrame(f); return; }
    if (scrubbing) t = f;
    const sec = toSec(f);
    if (Math.abs(sec - lastReq) < 0.5 / fps) return;
    lastReq = sec;
    call("onRequestSeek", sec);
  }
  const seekFromEvent = (e) => {
    const r = scrub.getBoundingClientRect();
    const u = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    userSeek(tStart + u * (tEnd - tStart));
  };
  scrub.addEventListener("pointerdown", (e) => {
    scrubbing = true; lastReq = NaN;
    try { scrub.setPointerCapture(e.pointerId); } catch (_) { /* not an active pointer (synthetic) */ }
    seekFromEvent(e);
  }, sig);
  scrub.addEventListener("pointermove", (e) => { if (scrubbing) seekFromEvent(e); }, sig);
  scrub.addEventListener("pointerup", () => { scrubbing = false; }, sig);
  scrub.addEventListener("pointercancel", () => { scrubbing = false; }, sig);

  // ------------------------------------------------------------------ resize (the container, not the window)
  function resize() {
    if (dead) return;
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    app.classList.toggle("narrow", w <= 700);
    app.classList.toggle("short", h <= 480 && w > 480);
    // small boxes (a phone page under a pinned video): compact controls
    app.classList.toggle("tiny", h < TINY_H || (w < TINY_W && h < TINY_W_H));
    cardDirty = true;
    chipsMore();
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = lensFov();     // the free camera keeps the lens it had (station or usual); presets re-aim below
    camera.updateProjectionMatrix();
    redraw();                   // a new size also empties the canvas
    drawScrub();
  }
  let lastSize = "";
  const onResize = () => {
    const key = `${host.clientWidth}x${host.clientHeight}`;
    if (key === lastSize) return;
    lastSize = key;
    resize();
    if (camAuto && camMode !== "follow") setCam(shapeCam(), 0.3, "auto");
    else if (camMode !== "free" && camMode !== "follow") setCam(camMode, 0.3, "auto");
  };
  onResizeHook = () => requestAnimationFrame(() => { if (dead) return; onResize(); drawScrub(); chipsMore(); });
  ro = new ResizeObserver(onResize);
  ro.observe(host);
  resize();
  lastSize = `${host.clientWidth}x${host.clientHeight}`;
  setCam(shapeCam(), 0.01);

  // ------------------------------------------------------------------ per-frame scene update
  function setBall(k, x, y, z, id, scale = 1, show = 1, mesh = balls) {
    const A = mesh.instanceMatrix.array, o = k * 16;         // starts as identity, never rotated
    A[o] = A[o + 5] = A[o + 10] = scale;
    A[o + 12] = x; A[o + 13] = y; A[o + 14] = z;
    if (mesh === ghosts) return;
    const [v, g] = shades[id & 1023];
    mesh.geometry.attributes.aFoam.setXYZW(k, v, g, v, show);
  }
  const poses = {};
  const isShooting = (s, tt) => D.shoot[s][Math.max(0, Math.min(D.N - 1, Math.floor(tt)))] === 1;
  const bp = [0, 0, 0], carried = new THREE.Vector3();
  // the followed robot's not-seen state at the last frame drawn: when it changes (the robot is seen again and jumps
  // from its ghost spot to the detected position, or a seek crosses a gap) the Follow camera eases over 0.6 s with the
  // cubic ease of the other camera moves instead of its usual quick catch-up
  let followNs = null;
  // poseAt() on the drawn path
  function drawnPose(s, tt) {
    const p = poseAt(D, s, tt), P = path[s], n = D.tracks[s].n, u = Math.max(0, Math.min(n - 1, tt - D.f0)) - p.i, j = Math.min(n - 1, p.i + 1);
    const dh = P.h[j] - P.h[p.i];
    p.x = P.x[p.i] + (P.x[j] - P.x[p.i]) * u; p.y = P.y[p.i] + (P.y[j] - P.y[p.i]) * u;
    p.h = P.h[p.i] + Math.atan2(Math.sin(dh), Math.cos(dh)) * u;
    return p;
  }
  function updateScene(tt) {
    const fi = Math.max(0, Math.min(D.N - 1, Math.floor(tt)));
    const B = tt <= sim.upTo ? sim.S : NO_BALLS;      // no balls where the simulation has not been yet
    // robots
    for (const s of SLOTS) {
      const p = drawnPose(s, tt), R = robots[s];
      poses[s] = p;
      if (absent[s]) { p.shooting = false; p.carry = 0; continue; }
      const c = Math.cos(p.h), sn = Math.sin(p.h);
      const zc = geo.groundZ(p.x, p.y);
      const zf = geo.groundZ(p.x + c * 0.36, p.y + sn * 0.36), zb = geo.groundZ(p.x - c * 0.36, p.y - sn * 0.36);
      const zl = geo.groundZ(p.x - sn * 0.36, p.y + c * 0.36), zr = geo.groundZ(p.x + sn * 0.36, p.y - c * 0.36);
      R.root.position.set(p.x, p.y, 0);
      R.root.rotation.z = p.h;
      R.body.position.z = Math.max(zc, (zf + zb) / 2, (zl + zr) / 2);
      const [wheel, roller, ax, ay] = motion[s](tt);
      R.body.rotation.y = -Math.atan2(zf - zb, 0.72) - (ax * c + ay * sn);
      R.body.rotation.x = Math.atan2(zl - zr, 0.72) + (ay * c - ax * sn);
      // how solid: seen, on an estimate, or not seen (a faint ghost at its last seen position; no flywheel glow, no
      // roller spin, no carried balls, no launch flash), eased over time by sim.js markShown
      p.shade = R.setShown(p.sol, p.gho, p.vis);
      const shooting = isShooting(s, tt), spin = shooting && !p.ns;
      if (pieces) R.lift(p.ns ? 0 : pieces.head(s, tt));
      R.move(p.tur && p.tur.map((a) => a - p.h), wheel, roller, spin ? 1.6 * (1 - p.gho) : 0);
      R.label.visible = labelsOn;
      R.setName(nameAt(D, s, p.i));     // how sure the name is (null: no name states, the label as always)
      p.shooting = shooting;
    }
    SLOTS.forEach((s, i) => {      // contact shading: full under a solid robot, less as it fades, none under a ghost
      const p = poses[s], u = absent[s] ? 0 : p.shade;
      botM.makeRotationZ(p.h).setPosition(p.x, p.y, robots[s].body.position.z);
      for (let j = 8; j < 11; j++) botM.elements[j] *= u;
      botPatch.setMatrixAt(i, botM);
    });
    botPatch.instanceMatrix.needsUpdate = true;
    if (camMode === "follow" && selected) {
      const ns = poses[selected].ns;
      if (followNs !== null && ns !== followNs) ctl.easeFollow(0.6);
      followNs = ns;
    } else followNs = null;
    // flashes on launches
    for (const s of SLOTS) robots[s].flash.visible = false;
    if (pieces) { pieces.update(tt, poses); return; }       // autoscout: the rest is 2026's fuel, hubs and chutes
    let k = 0, kg = 0, ka = 0;
    // flights
    for (const F of B.flights) {
      if (F.lf > tt) break;
      if (tt >= F.lf + F.T) continue;
      const u = (tt - F.lf) / F.T, tau = u * F.Ts;
      const z = F.z0 + F.vz * tau - 4.905 * tau * tau;
      const dx = F.x1 - F.x0, dy = F.y1 - F.y0, x = F.x0 + dx * u, y = F.y0 + dy * u;
      if (F.ghost) { if (kg < MAXG) setBall(kg++, x, y, z, 0, 1, 1, ghosts); }
      else if (ka < MAXB) {
        const d = 1 / (50 * 2 * BALL_R);                   // 1/50 s shutter, in fuel diameters
        air.geometry.attributes.aShade.setXYZ(ka, dx * d / F.Ts, dy * d / F.Ts, (F.vz - 9.81 * tau) * d);
        setBall(ka++, x, y, z, F.lf * 83 + F.lane * 17 + F.x0 * 100, 1, 1, air);
      }
      // the launch flash at the robot's hood; none for a flight from a robot not seen (it starts at the launch point)
      if (!F.hp && F.kind !== "x" && !F.from && !poses[F.src].ns && tt - F.lf < 4) robots[F.src].flashAt(F.lane, 0.9 * (1 - (tt - F.lf) / 4) * poses[F.src].vis);
    }
    // floor fuel: where the camera saw it (l.seen), simulated elsewhere. Balls that come into sight or go out of it fade
    // loose balls: positions from the physics keyframes (computed once, so any time t gives the same state)
    for (const l of B.lives) {
      if (l.t0 > tt) break;
      if (tt < l.t1) {
        ballAt(l, tt, bp);
        if (k + ka < MAXB) setBall(k++, bp[0], bp[1], bp[2], l.id, 1, l.seen ? Math.min(1, (tt - l.t0 + 1) / 6) : 1);
      } else if (l.end === 6 && tt < l.t1 + 8) {
        if (k + ka < MAXB) setBall(k++, l.x, l.y, ballAt(l, l.t1, bp)[2], l.id, 1, 1 - (tt - l.t1) / 8);
      } else if (l.end === 1 && tt < l.t1 + (l.far ? Math.max(7, (l.far / 6) * fps) : 7)) {
        // being taken in: move into the robot's intake (from up to 5 m away when it launched with an empty hopper), or
        // for a launch by a robot not seen, to where that flight starts (tox, toy)
        const dur = l.far ? Math.max(7, (l.far / 6) * fps) : 7;
        const p = poses[SLOTS[l.by]], u = (tt - l.t1) / dur;
        const ix = l.tox !== undefined ? l.tox : p.x + Math.cos(p.h) * 0.4, iy = l.tox !== undefined ? l.toy : p.y + Math.sin(p.h) * 0.4;
        if (k + ka < MAXB) setBall(k++, l.x + (ix - l.x) * u, l.y + (iy - l.y) * u, BALL_R + 0.12 * u, l.id, 1 - 0.5 * u);
      } else if (l.end === 3 && tt < l.t1 + 15) {
        // back into an outpost through its floor opening
        const u = (tt - l.t1) / 15;
        if (k + ka < MAXB) setBall(k++, l.x + (l.ox - l.x) * u, l.y + (l.oy - l.y) * u, BALL_R, l.id, 1 - 0.4 * u);
      }
    }
    // carried (simulated count)
    for (const s of SLOTS) {
      if (absent[s]) continue;
      const slots = heaps[s], seed = 64 * SLOTS.indexOf(s);
      // a robot not seen: its balls still count (fuel tally), none is drawn in the ghost; they fade with the robot
      const p = poses[s], show = (1 - p.gho) * p.vis, n = show < 0.02 ? 0 : Math.min(slots.length, B.hop[s][p.i] || 0);
      const c = Math.cos(p.h), sn = Math.sin(p.h), z0 = robots[s].body.position.z;
      for (let j = 0; j < n && k + ka < MAXB; j++) {
        const { x: lx, y: ly, z: lz } = carried.fromArray(slots[j]).applyQuaternion(robots[s].body.quaternion);
        setBall(k++, p.x + lx * c - ly * sn, p.y + lx * sn + ly * c, z0 + lz, seed + j, 1, show);
      }
      p.carry = B.hop[s][p.i] || 0;
    }
    // chutes (human player stock)
    for (const al of ["red", "blue"]) {
      const ch = refs.chute[al], n = Math.min(30, B.chute[al][fi]);
      for (let j = 0; j < n && k + ka < MAXB; j++) {
        const col = j % 5, row = Math.floor(j / 5), d = 0.09 + row * 0.155;
        setBall(k++, ch.x + ch.out * (0.07 + d * Math.cos(ch.ang)), ch.y + (col - 2) * 0.153, ch.z0 + BALL_R + d * Math.sin(ch.ang), (al === "red" ? 500 : 600) + j);
      }
    }
    shadePile(balls.instanceMatrix.array, balls.geometry.attributes.aShade.array, k);
    uploadFuel(balls, k); uploadFuel(air, ka);
    ballPatch.count = k;
    ghosts.count = kg;
    ghosts.instanceMatrix.needsUpdate = true;
    // hubs: counting state from the score bar arrows, flash on every counted fuel
    const live = ["auto", "teleop"].includes((D.ov.phase || [])[fi]);
    for (const al of ["red", "blue"]) {
      const on = live && (D.ov[`${al}_arrow`] || [])[fi] === 1;
      const since = tt - lastInc[al][fi];
      const flash = since >= 0 && since < 10 ? 1 - since / 10 : 0;
      // the panels are milky white: lit from inside in the alliance colour while the hub counts, plain grey-white when not.
      // A fuel counted just after the hub went off flashes it white, never in its colour: colour means active
      const red = al === "red";
      refs.hubRim[al].emissive.setHex(on ? (red ? 0xffc4bd : 0xb4e2ff) : 0xffffff);
      refs.hubPanels[al].emissive.setHex(on ? (red ? 0xff2a22 : 0x1c62ff) : 0xffffff);
      refs.hubRim[al].emissiveIntensity = (on ? 0.62 : 0) + flash * (on ? 0.5 : 0.3);
      // Keep headroom for the flash under the ceiling light.
      refs.hubRim[al].color.setHex(on ? 0x868a8d : 0xb6b8bc);
      refs.hubPanels[al].emissiveIntensity = (on ? 0.85 : 0) + flash * (on ? 0.6 : 0.25);
      refs.hubPanels[al].color.setHex(on ? (red ? 0xa83832 : 0x3462b8) : 0xa6a9ad);
      refs.hubGlow[al].uniforms.uGlow.value = on ? 0.32 + flash * 0.5 : 0;
    }
    // contacts (from measured positions)
    let si = 0;
    for (const c of sim.S.contacts) {
      if (c.f > tt) break;
      const age = tt - c.f;
      if (age > 12 || si >= sparks.length) continue;
      const sp = sparks[si++];
      sp.visible = true;
      sp.position.set(c.x, c.y, 0.12);
      sp.scale.setScalar(1 + age / 6);
      sp.material.opacity = 0.9 * (1 - age / 12);
    }
    for (; si < sparks.length; si++) sparks[si].visible = false;
  }

  // ------------------------------------------------------------------ HUD text
  const PH = { pre: "PRE-MATCH", auto: "AUTO", transition: "AUTO OVER", teleop: "TELEOP", post: "MATCH OVER" };
  // The end of the match, as the match page's strip shows it (dashboard/js/playback.js, matchLastFrame / liveAt). From
  // the match's last frame on (match_window: the closing step's frame, else the last kept frame) the scores and fuel
  // are the match's final (m.final; a missing value keeps the score bar's): the broadcast's bar can lag, or freeze
  // before the buzzer, and may count the last balls only after it. Where the bar was not seen live up to the buzzer
  // (bar.blind_s), its frozen clock, shift and hub marks are not the buzzer's either: the clock reads 0:00, the period
  // is the end game with 0:00 left, and both hubs count. No match_window (older data, the compact file): as before
  const MW = m.match_window && m.match_window.applied !== false ? m.match_window : null;
  const FIN = m.final || {};
  const endFrame = !MW ? null : Number.isFinite(MW.closing && MW.closing.frame) ? MW.closing.frame
    : Number.isFinite(MW.last_frame) ? MW.last_frame : null;
  const BAR_BLIND_S = 1.5;                       // as the page: the bar not seen live for longer than this
  const blindEnd = endFrame !== null && MW.match_end === endFrame + 1 && !!MW.bar && MW.bar.blind_s > BAR_BLIND_S;
  const E = Object.fromEntries(["phase", "time", "shift", "rs", "bs", "rf", "bf", "rh", "bh", "vt", "cTeam", "cSlot",
    "cSpeed", "cFuelN", "cFuelR", "cTrack", "cType", "cGen", "cShoot", "cMore"].map((k) => [k, $(k)]));
  // the robot card as one line in the top bar (score bar hidden): its place from the About / full-screen buttons, and
  // how far to compress it from the width left of them. Measured with the widest values this robot can show, so the
  // choice (and the card's width) holds while the numbers change; k1 drops the fuel range, k2 the labels (then "≈ n fuel"), k3 the alliance text, k4 tightens
  // the spacing, k5 drops the fuel figure
  const topBtns = $("topbtns"), aboutBtn = $("aboutBtn");
  const KS = ["k1", "k2", "k3", "k4", "k5"];
  // speedNs: the speed's place reads "not seen" for a robot not seen (else a dash): only where the Position line is
  // hidden (the tiny and one-line cards) and "not seen" is no wider there than "88.8 ft/s", the widest speed
  let speedNs = false;
  const textW = (el) => { const rg = document.createRange(); rg.selectNodeContents(el); return rg.getBoundingClientRect().width; };
  function layoutCard() {
    cardDirty = false;
    const line = app.classList.contains("noscore");
    card.classList.toggle("line", line);
    card.classList.remove(...KS);
    card.style.width = "";
    if (card.hidden) return;
    {
      const keepS = E.cSpeed.textContent;
      E.cSpeed.textContent = "88.8 ft/s"; const w88 = textW(E.cSpeed);
      E.cSpeed.textContent = "not seen"; const wNs = textW(E.cSpeed);
      E.cSpeed.textContent = keepS;
      speedNs = getComputedStyle($("cdTrack")).display === "none" && w88 > 0 && wNs <= w88 + 0.5;
    }
    if (!line) return;
    const ar = app.getBoundingClientRect(), tb = topBtns.getBoundingClientRect(), ab = aboutBtn.getBoundingClientRect();
    const left = parseFloat(getComputedStyle(hud).paddingLeft) || 10;
    const avail = Math.max(0, Math.floor(tb.left - ar.left - left - 6));
    const st = app.style;
    st.setProperty("--cT", `${ab.top - ar.top}px`); st.setProperty("--cL", `${left}px`); st.setProperty("--cH", `${ab.height}px`);
    st.setProperty("--cAv", `${avail}px`); st.setProperty("--cFs", getComputedStyle(fsb).fontSize);
    const keep = [E.cSpeed.textContent, E.cFuelN.textContent, E.cFuelR.textContent, E.cTeam.textContent, E.cTrack.textContent];
    // widest values: speed with two digits before the point; fuel figures as wide as this robot's largest in the match;
    // the header as the team number, or the slot label when that is longer (it shows while the name is unknown)
    let fmax = 0;
    for (const fu of D.fuel[selected]) if (fu) fmax = Math.max(fmax, fu[0], fu[1], fu[2]);
    const f8 = "8".repeat(String(fmax).length);
    const tm = String(D.robots[selected].team || selected);
    E.cSpeed.textContent = "88.8 ft/s"; E.cFuelN.textContent = is25 ? "8 coral, 8 algae" : `${f8} fuel`; E.cFuelR.textContent = "";
    E.cTrack.textContent = "not seen 88.8 s";
    if (D.hasViews) {   // or the alliance-camera wording, where that is the wider one
      const wNs = E.cTrack.getBoundingClientRect().width;
      E.cTrack.textContent = VIEW_TEXT;
      if (E.cTrack.getBoundingClientRect().width < wNs) E.cTrack.textContent = "not seen 88.8 s";
    }
    E.cTeam.textContent = tm;
    if (D.hasNames && tm !== selected) {
      const wTeam = E.cTeam.getBoundingClientRect().width;
      E.cTeam.textContent = selected;
      if (E.cTeam.getBoundingClientRect().width < wTeam) E.cTeam.textContent = tm;
    }
    let k = 0, w = card.scrollWidth;
    while (w > avail && k < KS.length) { card.classList.add(KS[k++]); w = card.scrollWidth; }
    card.style.width = `${Math.min(w, avail)}px`;
    [E.cSpeed.textContent, E.cFuelN.textContent, E.cFuelR.textContent, E.cTeam.textContent, E.cTrack.textContent] = keep;
  }
  // (needs nothing of the scene: it goes on while the replay is out of view and nothing is drawn)
  function updateHUD(tt) {
    const fi = Math.max(0, Math.min(D.N - 1, Math.floor(tt)));
    const ov = D.ov;
    const over = endFrame !== null && fi >= endFrame;         // the match's last frame, or after it
    const ph = (ov.phase || [])[fi];
    const blind = over && blindEnd && ph === "teleop";         // the bar froze before the buzzer: end-game values
    const sn = blind ? 6 : (ov.shift_num || [])[fi];
    let phase = PH[ph] || "";
    if (is25 && ph === "teleop") phase = (ov.timer_s || [])[fi] <= 20 ? "END GAME" : "TELEOP";
    else if (ph === "teleop") phase = sn === 1 ? "TRANSITION SHIFT" : sn >= 2 && sn <= 5 ? `SHIFT ${sn - 1}` : sn === 6 ? "END GAME" : "TELEOP";
    const timer = blind ? 0 : (ov.timer_s || [])[fi];
    const stt = blind ? 0 : (ov.shift_timer_s || [])[fi];
    const fin = (k, bar) => (over && Number.isFinite(FIN[k]) ? FIN[k] : bar);
    const rs = fin("red_score", (ov.red_score || [])[fi]), bs = fin("blue_score", (ov.blue_score || [])[fi]);
    const sum = (al) => { const c = pieces.count(al, tt); return [c.L1 + c.L2 + c.L3 + c.L4, c.net + c.processor]; };
    const r5 = is25 ? sum("red") : null, b5 = is25 ? sum("blue") : null;
    const rf = is25 ? r5[0] : (ov.red_fuel || [])[fi], bf = is25 ? b5[0] : (ov.blue_fuel || [])[fi];
    const live = ph === "auto" || ph === "teleop";
    const ra = live && (blind || (ov.red_arrow || [])[fi] === 1), ba = live && (blind || (ov.blue_arrow || [])[fi] === 1);
    let cardKey = "";
    const p = selected && poseAt(D, selected, tt), shooting = !!selected && isShooting(selected, tt);
    // fuel sent from outside the robot's own zone is a pass (G407); a robot not seen may be in either place
    const badge = !shooting ? "" : p.ns ? "SENDING FUEL" : geo.inOwnZone(D.robots[selected].alliance, p.x) ? "SCORING" : "PASSING";
    if (selected) {
      const fu = is25 ? Object.values(pieces.tally(selected, tt)) : D.fuel[selected][fi];
      cardKey = `${selected}|${(p.sp * FT).toFixed(1)}|${fu ? fu.join(",") : ""}|${p.est && p.gho > 0.5}|${p.ns ? nsText(p.nsS) : "-"}|${badge}|${nameAt(D, selected, p.i)}`;
    }
    const key = [phase, timer, stt, rs, bs, rf, bf, r5, b5, ra, ba, cardKey, Math.floor(tt / 3)].join("|");
    if (key === hudKey && !cardDirty) return;
    hudKey = key;
    E.phase.textContent = phase;
    E.time.textContent = ph === "post" ? "0:00" : fmtClock(timer);
    if (refs.timer(/^\d:\d\d$/.test(E.time.textContent) ? `0${E.time.textContent}` : "")) redraw();    // the match timers on the walls
    E.shift.textContent = ph === "teleop" && sn >= 1 && sn <= 6 && Number.isFinite(+stt) ? `shift ${fmtClock(stt)}` : ph === "post" ? `official ${off.red?.score ?? "–"}–${off.blue?.score ?? "–"}` : "";
    E.rs.textContent = rs ?? "–"; E.bs.textContent = bs ?? "–";
    E.rf.textContent = rf ?? "–"; E.bf.textContent = bf ?? "–";
    if (is25) for (const [k, v] of [["ru", r5], ["bu", b5]]) $(k).textContent = ` coral · ${v[1]} algae`;
    E.rh.classList.toggle("on", ra); E.bh.classList.toggle("on", ba);
    E.rh.hidden = E.bh.hidden = is25 || !R.auto_winner;
    E.rh.textContent = ra ? "HUB ACTIVE" : "HUB OFF"; E.bh.textContent = ba ? "HUB ACTIVE" : "HUB OFF";
    E.vt.textContent = fmtClock(toSec(tt));
    if (selected) {
      const r = D.robots[selected];
      const fu = is25 ? null : D.fuel[selected][fi], got = is25 ? pieces.tally(selected, tt) : null;
      // the header shows what the floating label shows: the team number, or the slot label in grey while the name is
      // unknown (name states only)
      const unk = nameAt(D, selected, p.i) === "U";
      E.cTeam.textContent = unk ? selected : r.team || selected;
      E.cTeam.classList.toggle("unk", unk);
      card.classList.toggle("red", r.alliance === "red");
      card.classList.toggle("blue", r.alliance !== "red");
      E.cSlot.textContent = `${r.alliance} ${selected[1]}`;
      if (cardDirty) layoutCard();
      // not seen: no speed (a dash; "not seen" in its place where the Position line is hidden and it fits, layoutCard)
      E.cSpeed.textContent = !p.ns ? `${(p.sp * FT).toFixed(1)} ft/s` : speedNs ? "not seen" : "–";
      E.cFuelN.textContent = got ? `${got.coral} coral, ${got.algae} algae` : fu ? `${fu[0]} fuel` : "–";
      E.cFuelR.textContent = "";
      E.cTrack.textContent = p.ns ? (p.nsS ? `not seen ${nsText(p.nsS)} s` : "not seen yet") : p.est && p.gho > 0.5 ? "not seen (est.)" : "seen";
      const more = `Match: ${r.numbers.map(([k, v]) => `${k} ${v}`).join(" · ")}`;
      if (E.cMore.textContent !== more) E.cMore.textContent = more;
      E.cGen.hidden = true;
      E.cType.textContent = r.type === "low" ? "low (fits under the trench)" : "tall";
      E.cTrack.className = p.ns ? "cTrack ns" : p.est && p.gho > 0.5 ? "cTrack est" : "cTrack";
      E.cShoot.hidden = !shooting;
      E.cShoot.textContent = badge;
    } else if (cardDirty) layoutCard();
  }

  // ------------------------------------------------------------------ start state
  $("loading").hidden = true;
  if (Number.isFinite(+opts.rate)) setSpeed(+opts.rate);
  setPlaying(hostClock ? opts.autoplay === true : opts.autoplay !== false);
  if (opts.select && SLOTS.includes(opts.select)) select(opts.select, "host");
  if (opts.camera && CAMS.includes(opts.camera)) setCam(opts.camera, 0.01, "host");
  if (Array.isArray(opts.look)) {
    const [tx, ty, tz, radius, az, pol] = opts.look.map(Number);
    setLook({ target: [tx, ty, tz], radius, az, pol });
  } else if (opts.look) setLook(opts.look);

  // ------------------------------------------------------------------ loop
  let last = performance.now(), lastPct = -1;
  // perf: log the load times and, every 5 s, the mean interval between animation frames, how many pictures were drawn and
  // the JS + WebGL submit time of one of them (scene update + render call)
  const PERF = !!opts.perf;
  const pf = { n: 0, work: 0, gap: 0, max: 0, pics: 0, t0: performance.now() };
  if (PERF && status.convertMs != null) console.log(`[perf] convert ${status.convertMs} ms`);
  onPart = (part) => {             // more balls have come (null: none will, the simulation failed)
    if (part && part.first) hubTimes(sim.S.hubFlash);
    if (!part || part.last) aboutStats();
    if (PERF && part && part.last) console.log(`[perf] simulate ${part.last.ms.toFixed(0)} ms, ball keyframes ${sim.S.mem.keyframes} (${(sim.S.mem.bytes / 1e6).toFixed(2)} MB)`);
    hudKey = "";
    redraw();
  };
  // the last picture drawn: its time and camera; pictures: how many so far
  const drawn = { t: NaN, pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 0, shift: [0, 0] };
  let pictures = 0, pixelRatio = window.devicePixelRatio;
  // by more than a thousandth of a millimetre or a millionth of a radian: a glide that runs out ends where it should
  const cameraMoved = () => camera.fov !== drawn.fov || ctl.shift.some((q, i) => q !== drawn.shift[i]) || camera.position.distanceToSquared(drawn.pos) > 1e-12 || 1 - Math.abs(camera.quaternion.dot(drawn.quat)) > 1e-13;
  function loop(now) {
    if (dead) return;
    // never negative: the first animation frame can carry a time from before a long load
    const dt = Math.max(0, Math.min(0.1, (now - last) / 1000));
    if (PERF) { pf.gap += now - last; pf.n++; }
    last = now;
    const w0 = PERF ? performance.now() : 0;
    // (its own clock waits where the balls have not come yet)
    if (playing && !scrubbing && !hostClock && (t <= sim.upTo || status.balls === "failed")) {
      t += dt * fps * speed;
      if (t >= tEnd) { t = tEnd; setPlaying(false); }
      emitTime(false);
    }
    if (hostClock && playing && !scrubbing) hostRun(now, dt);
    if (window.devicePixelRatio !== pixelRatio) { pixelRatio = window.devicePixelRatio; redraw(); }
    const show = inView(), moved = t !== drawn.t;
    if (show && (stale || moved)) updateScene(t);
    ctl.update(dt);
    updateHUD(t);                  // before the drawing: it sets the match timers on the walls
    if (show && (stale || moved || cameraMoved())) {
      renderer.render(scene, camera);
      stale = false; pictures++;
      drawn.t = t; drawn.pos.copy(camera.position); drawn.quat.copy(camera.quaternion); drawn.fov = camera.fov; drawn.shift = [...ctl.shift];
      if (PERF) { const w = performance.now() - w0; pf.pics++; pf.work += w; pf.max = Math.max(pf.max, w); }
    }
    if (PERF && now - pf.t0 > 5000) {
      console.log(`[perf] ${canvas.clientWidth}x${canvas.clientHeight}: frame interval ${(pf.gap / pf.n).toFixed(1)} ms, ${pf.pics} pictures in ${((now - pf.t0) / 1000).toFixed(1)} s, ` +
        `work ${(pf.work / Math.max(1, pf.pics)).toFixed(2)} ms mean, ${pf.max.toFixed(1)} ms max, ${balls.count + air.count} balls drawn`);
      Object.assign(pf, { n: 0, work: 0, gap: 0, max: 0, pics: 0, t0: now });
    }
    const pct = ((t - tStart) / Math.max(1, tEnd - tStart)) * 100;
    headpos.style.left = `${pct}%`;
    if (Math.round(pct) !== lastPct) { lastPct = Math.round(pct); scrub.setAttribute("aria-valuenow", lastPct); }
    raf = requestAnimationFrame(loop);
  }
  // every shader is made now, also those of things not shown yet (a ghost's outline, a launch flash), so that nothing
  // hesitates the first time one appears
  renderer.compile(scene, camera);
  raf = requestAnimationFrame(loop);

  Object.assign(handle, {
    play: () => setPlaying(true),
    pause: () => setPlaying(false),
    isPlaying: () => playing,
    // host clock: called every frame; sets the time the next frame draws, or steers to it while playing (hostRun); no
    // events, no layout, no allocation
    seek: hostClock
      ? (sec) => { if (!scrubbing && sec === +sec && sec - sec === 0) hostSeek(toFrame(sec)); }
      : (sec) => { if (Number.isFinite(+sec)) seekFrame(toFrame(+sec)); },
    whenBalls: (sec) => (status.balls === "done" || status.balls === "failed" || toSec(sim.upTo) >= sec ? null : new Promise((done) => { ballWaits.push({ sec, done }); })),
    getTime: () => toSec(t),
    range: { start: toSec(tStart), end: toSec(tEnd) },
    setRate: (x) => setSpeed(x),
    getRate: () => speed,
    cameras,
    setCamera: (name) => { if (CAMS.includes(name)) setCam(name, 0.9, "host"); },
    getCamera: () => camMode,
    setLook,
    select: (s) => select(s || null, "host"),
    getSelected: () => selected,
    setLabels: (on) => setLabelsOn(on, "host"),
    getLabels: () => labelsOn,
    debugSight,
    // autoscout, for scripts/replay_video.py: a picture (data URL) of the "robots" or the "field" alone on a plain background
    debugLayer: (layer, background) => {
      updateScene(t); ctl.update(0);
      const was = scene.children.map((o) => [o, o.visible]), back = scene.background, keep = layer === "field" ? [fieldRoot] : SLOTS.map((s) => robots[s].root);
      for (const [o] of was) if (!o.isLight) o.visible = o.visible && keep.includes(o);
      scene.background = new THREE.Color(background);
      renderer.render(scene, camera);
      const picture = canvas.toDataURL("image/png");
      for (const [o, v] of was) o.visible = v;
      scene.background = back;
      redraw();
      return picture;
    },
    debugNames: () => Object.fromEntries(SLOTS.map((s) => [s, absent[s] ? { state: null, text: null, bumper: null } : robots[s].nameShown()])),
    debugSeen: () => Object.fromEntries(SLOTS.map((s) => {
      const p = poses[s];
      if (absent[s] || !p) return [s, { notSeen: null, forS: null, x: null, y: null }];
      return [s, { notSeen: p.ns, forS: p.ns ? +p.nsS.toFixed(3) : 0, x: robots[s].root.position.x, y: robots[s].root.position.y, est: p.est, view: p.view }];
    })),
    // what one picture costs (its shadows too), and how long n of them take with the graphics card's work waited for
    debugCost: (n = 1) => {
      const px = new Uint8Array(4), gl = renderer.getContext(), t0 = performance.now();
      for (let k = 0; k < n; k++) { updateScene(t); renderer.render(scene, camera); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); }
      return { calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, ms: (performance.now() - t0) / n };
    },
    debugDraw: () => ({ pictures, inView: inView(), ballsTo: sim.upTo < 0 ? -Infinity : toSec(sim.upTo) }),
    debugInput: () => ({
      pointers: ctl.pointers.size, gesture: ctl.gesture, touchAction: getComputedStyle(canvas).touchAction,
      touchScroll: touchScroll(), camera: camMode, az: ctl.az, pol: ctl.pol, radius: ctl.radius, roll: ctl.roll, fov: camera.fov, aspect: camera.aspect,
    }),
  });
  ready = true;
  emitState();
  emitTime(true);
  return handle;
}
