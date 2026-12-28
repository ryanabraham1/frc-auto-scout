// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// Orbit camera for a z-up world: one finger / left mouse drag orbits, two fingers pinch-zoom and pan, wheel zooms,
// right mouse or shift+drag pans. Presets animate smoothly; `follow` keeps the target on a moving point.
//
// Touch in a scrolling page (touchScroll() true; the view's CSS is then touch-action: pan-y): the browser owns
// mostly-vertical one-finger swipes and scrolls the page (it sends pointercancel when it takes the gesture over).
// A mostly-horizontal one-finger drag turns the camera (azimuth only). Two fingers: pinch zooms and pans, as before,
// except that two fingers moving up or down together (little pinch, little sideways) tilt the camera. Mouse and pen
// input never change.
import * as THREE from "./three.js";

// the ease of every animated camera move: cubic in and out over 0..1
const ease3 = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);

export class OrbitCam {
  // signal: an AbortSignal that removes every listener this adds (the replay's destroy())
  // still: no pointer, wheel or touch handling at all
  constructor(camera, el, { bounds, signal, still = false } = {}) {
    this.camera = camera; this.el = el; this.bounds = bounds; this.signal = signal;
    this.target = new THREE.Vector3(8, 4, 0);
    this.radius = 15; this.az = Math.PI / 2; this.pol = 0.9; this.roll = 0;
    this.shift = [0, 0];       // autoscout: a lens not centred on the picture, see _lens()
    this.minR = 1.2; this.maxR = 45; this.minPol = 0.001; this.maxPol = 1.48;
    this.anim = null; this.follow = null; this.onUser = null;
    this.touchScroll = null;   // () => boolean, set by the replay
    this.pointers = new Map();
    this.gesture = null;       // touch-scroll mode: null (not decided yet) | "orbit" | "page" | "tilt" | "pinch"
    this._two = null;          // touch-scroll mode: two-finger movement summed since the gesture started
    if (!still) this._bind();
    this.update(0);
  }
  _bind() {
    const el = this.el, sig = { signal: this.signal };
    const scrollMode = () => !!(this.touchScroll && this.touchScroll());
    const begin = () => { this.anim = null; if (this.onUser) this.onUser(); };
    this._begin = begin;
    el.addEventListener("pointerdown", (e) => {
      try { el.setPointerCapture(e.pointerId); } catch (_) { /* not an active pointer (synthetic) */ }
      const sm = e.pointerType === "touch" && scrollMode();
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, b: e.button, sh: e.shiftKey, sm });
      if (sm) { this.gesture = null; this._two = null; return; }   // decided on the first real movement
      begin();
    }, sig);
    const up = (e) => {
      this.pointers.delete(e.pointerId);
      this._pinch = null; this.gesture = null; this._two = null;
      for (const q of this.pointers.values()) { q.x0 = q.x; q.y0 = q.y; }   // a finger left: the rest start a new gesture
    };
    el.addEventListener("pointerup", up, sig);
    el.addEventListener("pointercancel", up, sig);   // e.g. the browser took a vertical swipe over to scroll the page
    el.addEventListener("lostpointercapture", up, sig);
    el.addEventListener("pointermove", (e) => {
      const p = this.pointers.get(e.pointerId);
      if (!p) return;
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      if (p.sm) { this._scrollModeMove(p, e, dx, dy); return; }
      if (this.pointers.size === 1) {
        if (p.b === 2 || p.sh) this.pan(dx, dy);
        else this.rotate(dx, dy);
      } else if (this.pointers.size === 2) {
        const pts = [...this.pointers.values()];
        const before = { mx: (pts[0].x + pts[1].x) / 2, my: (pts[0].y + pts[1].y) / 2, d: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) };
        p.x = e.clientX; p.y = e.clientY;
        const q = [...this.pointers.values()];
        const after = { mx: (q[0].x + q[1].x) / 2, my: (q[0].y + q[1].y) / 2, d: Math.hypot(q[0].x - q[1].x, q[0].y - q[1].y) };
        if (after.d > 10 && before.d > 10) this.zoom(before.d / after.d);
        this.pan(after.mx - before.mx, after.my - before.my);
        return;
      }
      p.x = e.clientX; p.y = e.clientY;
    }, sig);
    // touch-scroll mode: with two fingers down the page must not scroll or zoom (one finger is left to the browser)
    const multi = (e) => { if (e.touches && e.touches.length >= 2 && e.cancelable && scrollMode()) e.preventDefault(); };
    el.addEventListener("touchstart", multi, { passive: false, signal: this.signal });
    el.addEventListener("touchmove", multi, { passive: false, signal: this.signal });
    el.addEventListener("wheel", (e) => {
      // embedded in a scrolling page: a plain wheel scrolls the page; ctrl / cmd + wheel (and pinch) zooms
      if (this.wheelNeedsModifier && this.wheelNeedsModifier() && !e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      this.anim = null;
      if (this.onUser) this.onUser();
      this.zoom(Math.exp(e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)));
    }, { passive: false, signal: this.signal });
    el.addEventListener("contextmenu", (e) => e.preventDefault(), sig);
  }
  // a touch move in touch-scroll mode (see the top of this file)
  _scrollModeMove(p, e, dx, dy) {
    const n = this.pointers.size;
    if (n === 1) {
      if (!this.gesture) {
        const tx = e.clientX - p.x0, ty = e.clientY - p.y0;
        if (Math.hypot(tx, ty) < 8) return;                     // not decided yet: keep the movement for later
        this.gesture = Math.abs(ty) > Math.abs(tx) ? "page" : "orbit";
        if (this.gesture === "orbit") this._begin();
      }
      if (this.gesture === "orbit") this.rotate(dx, 0);
      p.x = e.clientX; p.y = e.clientY;
      return;
    }
    if (n !== 2) { p.x = e.clientX; p.y = e.clientY; return; }
    let o = null;
    for (const q of this.pointers.values()) if (q !== p) o = q;
    const bmx = (p.x + o.x) / 2, bmy = (p.y + o.y) / 2, bd = Math.hypot(p.x - o.x, p.y - o.y);
    p.x = e.clientX; p.y = e.clientY;
    const amx = (p.x + o.x) / 2, amy = (p.y + o.y) / 2, ad = Math.hypot(p.x - o.x, p.y - o.y);
    const T = this._two || (this._two = { mx: 0, my: 0, dd: 0 });
    T.mx += amx - bmx; T.my += amy - bmy; T.dd += ad - bd;
    if (!this.gesture || this.gesture === "page" || this.gesture === "orbit") {
      if (Math.max(Math.abs(T.mx), Math.abs(T.my), Math.abs(T.dd)) < 10) return;
      this.gesture = Math.abs(T.my) > 2 * Math.abs(T.mx) && Math.abs(T.dd) < 0.6 * Math.abs(T.my) ? "tilt" : "pinch";
      this._begin();
    }
    if (this.gesture === "tilt") this.rotate(0, amy - bmy);
    else {
      if (ad > 10 && bd > 10) this.zoom(bd / ad);
      this.pan(amx - bmx, amy - bmy);
    }
  }
  rotate(dx, dy) {
    const k = 5.5 / Math.max(300, this.el.clientHeight);
    this.az -= dx * k;
    this.pol = THREE.MathUtils.clamp(this.pol - dy * k, this.minPol, this.maxPol);
  }
  zoom(f) { this.radius = THREE.MathUtils.clamp(this.radius * f, this.minR, this.maxR); }
  pan(dx, dy) {
    const s = (2 * this.radius * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2))) / Math.max(1, this.el.clientHeight);
    // screen right and screen up projected on the floor
    const right = new THREE.Vector3(-Math.sin(this.az), Math.cos(this.az), 0);
    const fwd = new THREE.Vector3(-Math.cos(this.az), -Math.sin(this.az), 0);
    const off = right.multiplyScalar(-dx * s).add(fwd.multiplyScalar(dy * s * (this.pol < 0.15 ? 1 : 1 / Math.max(0.35, Math.cos(this.pol)))));
    if (this.follow) this.followOffset.add(off);
    else this.target.add(off);
    this._clampTarget();
  }
  _clampTarget() {
    if (!this.bounds) return;
    const b = this.bounds;
    this.target.x = THREE.MathUtils.clamp(this.target.x, b[0], b[1]);
    this.target.y = THREE.MathUtils.clamp(this.target.y, b[2], b[3]);
  }
  // autoscout: the picture is moved over the line of sight by parts of its width (right) and height (down)
  _lens() {
    const [x, y] = this.shift;
    this.camera.view = x || y ? { enabled: true, fullWidth: 1, fullHeight: 1, offsetX: x, offsetY: y, width: 1, height: 1 } : null;
    this.camera.updateProjectionMatrix();
  }
  // animate to a view {target:[x,y,z], radius, az, pol, fov?, roll?, shift?}; fov (the vertical lens angle in degrees) animates
  // with it when given, else the lens stays as it is; roll (radians, see update()) goes to 0 when not given. dur 0: there
  // at once
  goTo(v, dur = 0.9) {
    const from = { t: this.target.clone(), r: this.radius, az: this.az, pol: this.pol, fov: this.camera.fov, roll: this.roll, shift: [...this.shift] };
    let daz = v.az - this.az;
    daz = Math.atan2(Math.sin(daz), Math.cos(daz));
    const fov = Number.isFinite(v.fov) ? v.fov : this.camera.fov;
    this.anim = { from, to: { t: new THREE.Vector3(...v.target), r: v.radius, az: this.az + daz, pol: v.pol, fov, roll: v.roll || 0, shift: v.shift || [0, 0] }, t: 0, dur };
    if (!dur) this.update(0);
  }
  setFollow(getPoint) {
    this.follow = getPoint;
    this.followOffset = new THREE.Vector3();
    this._fe = null;
  }
  // following: move the target to the followed point over dur seconds with the cubic ease (instead of the usual quick
  // catch-up), e.g. when the followed robot jumps from where it was last seen to where it is detected again
  easeFollow(dur = 0.6) {
    if (this.follow) this._fe = { from: this.target.clone(), t: 0, dur };
  }
  update(dt) {
    if (this.anim) {
      const a = this.anim;
      a.t += dt;
      const u = a.dur ? Math.min(1, a.t / a.dur) : 1, e = ease3(u);
      const ft = this.follow ? this.follow() : null;
      const tt = ft ? ft.clone() : a.to.t;
      this.target.lerpVectors(a.from.t, tt, e);
      this.radius = a.from.r + (a.to.r - a.from.r) * e;
      this.az = a.from.az + (a.to.az - a.from.az) * e;
      this.pol = a.from.pol + (a.to.pol - a.from.pol) * e;
      this.roll = a.from.roll + (a.to.roll - a.from.roll) * e;
      if (a.to.fov !== a.from.fov || a.to.fov !== this.camera.fov || a.to.shift.some((q, i) => q !== this.shift[i])) {
        this.camera.fov = a.from.fov + (a.to.fov - a.from.fov) * e;
        this.shift = a.to.shift.map((q, i) => a.from.shift[i] + (q - a.from.shift[i]) * e);
        this._lens();
      }
      if (u >= 1) this.anim = null;
    } else if (this.follow) {
      const p = this.follow();
      if (p) {
        const goal = p.clone().add(this.followOffset);
        if (this._fe) {
          const a = this._fe;
          a.t += dt;
          const u = Math.min(1, a.t / a.dur);
          this.target.lerpVectors(a.from, goal, ease3(u));
          if (u >= 1) this._fe = null;
        } else this.target.lerp(goal, 1 - Math.exp(-6 * dt));
      }
    }
    const sp = Math.sin(this.pol);
    const off = new THREE.Vector3(Math.cos(this.az) * sp, Math.sin(this.az) * sp, Math.cos(this.pol)).multiplyScalar(this.radius);
    this.camera.position.copy(this.target).add(off);
    // keep "up" sensible when looking straight down: screen up = away from the camera's azimuth
    if (this.pol < 0.02) this.camera.up.set(-Math.cos(this.az), -Math.sin(this.az), 0);
    else this.camera.up.set(0, 0, 1);
    this.camera.lookAt(this.target);
    // roll: the camera turned about its own line of sight, anticlockwise seen from behind it (the picture turns clockwise)
    if (this.roll) this.camera.rotateZ(this.roll);
  }
}
