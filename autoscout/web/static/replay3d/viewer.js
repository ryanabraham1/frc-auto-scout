// The one thing a page imports. It is small: three.js and the 3D code are fetched by mountReplay(), when a replay is
// opened, never with the page.
//
//   import { toReplay, mountReplay, followVideo } from ".../viewer.js";
//   const R = toReplay(envelope.match);                     // null: nothing to replay (no paths)
//   const replay = await mountReplay(el, { replay: R, clock: "host", ... });    // options and handle: replay.js mount()
//   const stop = followVideo(replay, videoElement, (videoSeconds) => matchSeconds);
//
// Without WebGL a flat map (flat.js) is mounted instead; it has the handle's basic calls, and handle.flat is true.
export { toReplay } from "./replay-data.js";

export function hasWebGL() {
  try {
    const c = document.createElement("canvas"), gl = c.getContext("webgl2");
    const ok = !!gl;
    if (gl) gl.getExtension("WEBGL_lose_context")?.loseContext();
    return ok;
  } catch (_) { return false; }
}

/** opts: as replay.js mount(); flat: true forces the flat map; fallback: false gives null instead of the flat map. */
export async function mountReplay(rootEl, opts = {}) {
  if (!opts.flat && hasWebGL()) {
    const { mount } = await import("./replay.js");
    const h = await mount(rootEl, opts);
    if (!/WebGL/.test(h.status.reason || "")) return h;
    h.destroy();
  }
  return opts.fallback === false ? null : (await import("./flat.js")).mountFlat(rootEl, opts);
}

/**
 * Makes a <video> the clock of a replay mounted with clock: "host". toMatch(videoSeconds) gives match seconds. Returns a
 * function that stops it. Pass the replay's requests on with the handlers videoControls() returns.
 */
export function followVideo(handle, video, toMatch) {
  let raf = 0, on = true;
  const state = () => { handle.setRate(video.playbackRate); if (video.paused || video.ended || video.readyState < 3) handle.pause(); else handle.play(); };
  const tick = () => { if (!on) return; handle.seek(toMatch(video.currentTime)); raf = requestAnimationFrame(tick); };
  const kinds = ["play", "playing", "pause", "waiting", "ended", "ratechange", "seeked"];
  for (const k of kinds) video.addEventListener(k, state);
  state(); tick();
  return () => { on = false; cancelAnimationFrame(raf); for (const k of kinds) video.removeEventListener(k, state); };
}
/** The replay's own play, scrub and speed controls, acting on the video. toVideo(matchSeconds) gives video seconds. */
export const videoControls = (video, toVideo) => ({
  onRequestPlay: () => { video.play().catch(() => {}); }, onRequestPause: () => video.pause(),
  onRequestSeek: (s) => { video.currentTime = Math.max(0, toVideo(s)); }, onRequestRate: (x) => { video.playbackRate = x; },
});
