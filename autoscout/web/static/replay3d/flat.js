// The replay without WebGL: the field from above on a plain canvas, from the same data. Solid: seen; faded: estimated;
// dashed ring: not seen, waiting where it was last seen. No fuel and no flights: only what was measured.
import { toMatch, SLOTS, PRE_S, FPS } from "./replay-data.js";

const COL = { red: "#e5484d", blue: "#3b82f6" };
const at = (cp, f) => { let v = null; for (const [k, x] of cp || []) { if (k > f) break; v = x; } return v; };
const mmss = (s) => `${s < 0 ? "-" : ""}${Math.floor(Math.abs(s) / 60)}:${String(Math.floor(Math.abs(s) % 60)).padStart(2, "0")}`;

export function mountFlat(rootEl, opts) {
  const R = opts.replay, m = toMatch(R), [L, W] = R.field, host = opts.clock === "host", end = (m.frames - 1) / FPS - PRE_S;
  const box = document.createElement("div");
  box.style.cssText = "display:flex;flex-direction:column;height:100%;background:#0b0e13;color:#e8ebf0;font:600 13px system-ui,sans-serif";
  box.innerHTML = `<div data-s style="text-align:center;padding:6px"></div><canvas style="flex:1;min-height:0;width:100%"></canvas>
    <div style="display:flex;gap:8px;align-items:center;padding:6px 8px"><button type="button" aria-label="Play or pause" style="min-width:44px;min-height:36px">▶</button><input type="range" aria-label="Match timeline" min="${-PRE_S}" max="${end}" step="0.1" style="flex:1"></div>`;
  rootEl.appendChild(box);
  const c = box.querySelector("canvas"), g = c.getContext("2d"), bar = box.querySelector("input"), btn = box.querySelector("button"), top = box.querySelector("[data-s]");
  const call = (k, ...a) => opts[k] && opts[k](...a);
  let t = +opts.time || 0, playing = false, rate = 1, last = performance.now(), dead = false, raf = 0, key = "";
  const right = m.red_right ? 1 : -1;                       // as the camera sees it: blue on the left when red is on the right
  const goals = R.game === 2025 ? { red: [13.059, 4.026], blue: [4.489, 4.026] } : { red: [11.915, 4.0345], blue: [4.626, 4.0345] };
  // no camera sees it: not known where, or an estimate too long to be a blink
  const unseen = (T, f) => { if (T.ns[f]) return true; let a = f, b = f; while (T.est[a - 1]) a--; while (T.est[b + 1]) b++; return !!T.est[f] && b - a >= FPS / 2; };
  function draw() {
    const w = c.clientWidth, h = c.clientHeight, dpr = devicePixelRatio || 1;
    const k = `${t.toFixed(3)}|${w}|${h}|${playing}`;
    if (k === key || !w || !h) return;
    key = k;
    c.width = w * dpr; c.height = h * dpr;
    const s = Math.min(w / (L + 0.6), h / (W + 0.6)), X = (x) => w / 2 + right * (x - L / 2) * s, Y = (y) => h / 2 - right * (y - W / 2) * s;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#3a3d44"; g.fillRect(w / 2 - (L * s) / 2, h / 2 - (W * s) / 2, L * s, W * s);
    g.strokeStyle = "#cfd3da"; g.beginPath(); g.moveTo(X(L / 2), Y(0)); g.lineTo(X(L / 2), Y(W)); g.stroke();
    for (const al of ["red", "blue"]) {
      g.fillStyle = COL[al]; g.fillRect(X(al === "red" ? L : 0) - 2, h / 2 - (W * s) / 2, 4, W * s);
      g.globalAlpha = 0.5; g.beginPath(); g.arc(X(goals[al][0]), Y(goals[al][1]), 0.75 * s, 0, 7); g.fill(); g.globalAlpha = 1;
    }
    const f = Math.max(0, Math.min(m.frames - 1, Math.round((t + PRE_S) * FPS)));
    g.textAlign = "center"; g.textBaseline = "middle";
    for (const slot of SLOTS) {
      const T = m.tracks[slot], r = m.robots[slot];
      if (!T || f < T.from) continue;
      const x = X(T.x[f]), y = Y(T.y[f]), q = Math.max(9, 0.43 * s);
      const lost = unseen(T, f);
      g.globalAlpha = lost ? 0.55 : 1;
      g.fillStyle = lost ? "#8a8f98" : COL[r.alliance]; g.strokeStyle = COL[r.alliance]; g.lineWidth = 2; g.setLineDash([4, 3]);
      g.beginPath(); g.arc(x, y, q, 0, 7); g.fill(); if (lost) g.stroke(); g.setLineDash([]);
      g.fillStyle = "#fff"; g.font = `700 ${Math.max(9, q * 0.72)}px system-ui,sans-serif`; g.fillText(r.team, x, y);
      g.globalAlpha = 1;
    }
    for (const e of m.pieces || []) { const age = (f - e.f) / FPS; if (age >= 0 && age < 1.5) { g.fillStyle = "#fff"; g.font = "700 12px system-ui,sans-serif"; g.fillText(e.kind, X(goals[e.al][0]), Y(goals[e.al][1]) - 0.95 * s); } }
    const ov = m.overlay, sc = (al) => at(ov[`${al}_score`], f) ?? "–";
    top.textContent = `${R.label}  ·  Red ${sc("red")}  –  Blue ${sc("blue")}  ·  ${mmss(at(ov.timer_s, f) ?? 0)}`;
    bar.value = t; btn.textContent = playing ? "❚❚" : "▶";
  }
  function loop(now) {
    if (dead) return;
    if (playing && !host) { t += ((now - last) / 1000) * rate; if (t >= end) { t = end; playing = false; } }
    last = now; draw(); raf = requestAnimationFrame(loop);
  }
  btn.onclick = () => { if (host) call(playing ? "onRequestPause" : "onRequestPlay"); else playing = !playing; };
  bar.oninput = () => { if (host) call("onRequestSeek", +bar.value); else t = +bar.value; };
  raf = requestAnimationFrame(loop);
  return { flat: true, status: { ok: true, level: "flat", reason: null, matchId: R.match_key }, play: () => { playing = true; }, pause: () => { playing = false; }, isPlaying: () => playing,
    seek: (s) => { t = Math.max(-PRE_S, Math.min(end, s)); }, getTime: () => t, range: { start: -PRE_S, end }, setRate: (x) => { rate = x; }, getRate: () => rate,
    select: () => {}, setCamera: () => {}, destroy: () => { dead = true; cancelAnimationFrame(raf); box.remove(); } };
}
