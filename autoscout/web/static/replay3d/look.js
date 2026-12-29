// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// How the field looks: the light (a small procedural environment map), the drawn textures (carpet, graphics and tags in
// one atlas, net, diamond plate), the clear plastic and the soft contact shading under robots and fuel. Everything is
// drawn in code, always the same (seeded random), and made to be cheap on a phone: textures are drawn once at mount,
// matte things use the plain Lambert material (only metal and gloss parts, and the robots, sample the environment), and
// clear sheets are one small shader instead of physical glass. Colours follow the project's Blender renders of the field
// (experiments/synthetic/field_model.py), judged by eye here. No FIRST artwork: the panels are plain stand-ins.
import * as THREE from "./three.js";

export const HALL = 0x0c0e12;                    // the dark hall behind the field (scene background and fog)

export function rng(a) {                          // mulberry32: the same carpet every time
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function canvasTex(w, h, draw, { repeat = null, srgb = true, aniso = 4 } = {}) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }
  t.anisotropy = aniso;
  return t;
}

// ------------------------------------------------------------------ light
// A dark hall with rows of bright panels in the ceiling and a grey floor, as a 256 x 128 picture of every direction
// (z up, as the field frame), turned into the blurred set of maps the standard materials read. About 0.4 MB on the
// graphics card. The caller sets scene.environment = target.texture and disposes the target.
export function makeEnvironment(renderer) {
  const w = 256, h = 128, half = THREE.DataUtils.toHalfFloat, data = new Uint16Array(w * h * 4);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const el = ((j + 0.5) / h - 0.5) * Math.PI, az = ((i + 0.5) / w - 0.5) * 2 * Math.PI;
    // three.js reads the picture with y up; the field is z up, so the direction is taken as three.js sees it (x, y, z)
    const x = Math.cos(el) * Math.cos(az), y = Math.sin(el), z = Math.cos(el) * Math.sin(az);
    let r = 0.10, g = 0.105, b = 0.115;                                   // walls and stands: dim
    if (z > 0.16) {                                                       // ceiling, one unit up: rows of light panels
      const u = x / z, v = y / z;
      r = g = b = 0.07;
      if (Math.abs(u) < 4.4 && Math.abs(v) < 2.9) {
        const cu = Math.abs(u - 1.1 * Math.round(u / 1.1)), cv = Math.abs(v - 0.95 * Math.round(v / 0.95));
        if (cu < 0.32 && cv < 0.13) { r = 9; g = 9.6; b = 11; }
      }
    } else if (z < -0.05) { r = 0.24; g = 0.22; b = 0.25; }
    else if (z > 0.04 && z < 0.12 && Math.abs(x) > 0.91 && Math.abs(Math.sin(12 * y)) < 0.65) {
      r = 4; g = 4.2; b = 4.7;                                           // low banks behind the stations
    }
    const o = (j * w + i) * 4;
    data[o] = half(r); data[o + 1] = half(g); data[o + 2] = half(b); data[o + 3] = half(1);
  }
  const eq = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.HalfFloatType);
  eq.mapping = THREE.EquirectangularReflectionMapping;
  eq.magFilter = eq.minFilter = THREE.LinearFilter;
  eq.needsUpdate = true;
  const pm = new THREE.PMREMGenerator(renderer);
  const rt = pm.fromEquirectangular(eq);
  pm.dispose(); eq.dispose();
  return rt;
}

// ------------------------------------------------------------------ carpet
// The whole carpet in one low-resolution picture (its colour in patches, the two rolls, scuffs, and the soft darkening
// where walls, hubs, bumps and trenches stand on it), with a small repeating grain multiplied in by the shader.
// size [m]: the carpet's rectangle x0, y0, x1, y1 in the field frame. contacts: [x0, y0, x1, y1, reach, strength].
export function carpetMaterial(size, contacts) {
  const [X0, Y0, X1, Y1] = size, w = 1024, h = Math.round((w * (Y1 - Y0)) / (X1 - X0)), k = w / (X1 - X0);
  const map = canvasTex(w, h, (g) => {
    const R = rng(20261), px = (x) => (x - X0) * k, py = (y) => (Y1 - y) * k;
    g.fillStyle = "#636a73"; g.fillRect(0, 0, w, h);                                  // the cool grey it has in the videos
    g.fillStyle = "rgba(255,251,235,0.025)"; g.fillRect(0, 0, w, h / 2);
    // Broad pools under the lighting banks. Keep the variation at match scale, even at the coarsest mip.
    for (const x of [0.24, 0.5, 0.76]) for (const y of [0.25, 0.75]) {
      const gr = g.createRadialGradient(x * w, y * h, 0, x * w, y * h, 3.6 * k);
      gr.addColorStop(0, "rgba(255,247,231,0.085)"); gr.addColorStop(1, "rgba(255,247,231,0)");
      g.fillStyle = gr; g.fillRect(0, 0, w, h);
    }
    for (let n = 0; n < 420; n++) {                                                   // patches, 0.2 to 1.2 m
      const x = R() * w, y = R() * h, r = (0.1 + R() * 0.5) * k, gr = g.createRadialGradient(x, y, 0, x, y, r);
      const c = R() < 0.65 ? "25,18,14" : "255,245,220", a = 0.025 + R() * 0.05;
      gr.addColorStop(0, `rgba(${c},${a})`); gr.addColorStop(1, `rgba(${c},0)`);
      g.fillStyle = gr; g.fillRect(x - r, y - r, 2 * r, 2 * r);
    }
    g.lineCap = "round";
    for (let n = 0; n < 170; n++) {                                                   // wheel scuffs
      const x = R() * w, y = R() * h, a = R() * 6.28, r = (0.3 + R() * 1.4) * k;
      g.strokeStyle = R() < 0.62 ? `rgba(20,20,22,${0.05 + R() * 0.07})` : `rgba(235,235,230,${0.03 + R() * 0.05})`;
      g.lineWidth = (0.02 + R() * 0.03) * k;
      g.beginPath(); g.arc(x, y, r, a, a + 0.3 + R() * 0.9); g.stroke();
    }
    // The curved double tracks robots leave as they turn, and long folds across the rolls
    for (let n = 0; n < 34; n++) {
      const x = R() * w, y = R() * h, a = R() * 6.28, l = (0.6 + R() * 2.2) * k, b = (R() - 0.5) * l * 0.8, c = Math.cos(a), s = Math.sin(a);
      g.strokeStyle = `rgba(16,14,18,${0.04 + R() * 0.07})`; g.lineWidth = 0.045 * k;
      for (const d of [-0.27 * k, 0.27 * k]) { g.beginPath(); g.moveTo(x - s * d, y + c * d); g.quadraticCurveTo(x + c * l / 2 - s * (d + b), y + s * l / 2 + c * (d + b), x + c * l - s * d, y + s * l + c * d); g.stroke(); }
    }
    for (let n = 0; n < 9; n++) {
      const x = w * R(), y = R() < 0.5 ? 0 : h / 2, e = (R() - 0.5) * 4;
      for (const [o, q] of [[0, "rgba(14,12,18,0.16)"], [1.6, "rgba(235,232,238,0.07)"]]) { g.strokeStyle = q; g.lineWidth = 1.6; g.beginPath(); g.moveTo(x + o, y); g.bezierCurveTo(x + o + 8, y + h * 0.15, x + o - 9, y + h * 0.33, x + o + e, y + h / 2); g.stroke(); }
    }
    // Short creases catch light on one lip. Old tape and loose flecks break up the stretches between scuffs.
    for (let n = 0; n < 240; n++) {
      g.save(); g.translate(R() * w, R() * h); g.rotate(R() * Math.PI);
      if (n < 44) {
        const len = (0.2 + R() * 1.3) * k;
        g.fillStyle = "rgba(15,10,14,0.17)"; g.fillRect(0, 0, len, 1.4);
        g.fillStyle = "rgba(255,243,222,0.09)"; g.fillRect(0, 1.4, len, 0.8);
      } else {
        g.fillStyle = n < 70 ? "rgba(211,198,176,0.15)" : "rgba(244,224,197,0.55)";
        g.fillRect(0, 0, n < 70 ? 4 + R() * 14 : 0.6 + R(), n < 70 ? 2.2 : 0.7);
      }
      g.restore();
    }
    for (const [x0, y0, x1, y1, reach, s] of contacts) {
      const N = 7;
      for (let q = N; q >= 1; q--) {
        const e = (reach * q * q) / (N * N);
        g.fillStyle = `rgba(6,7,9,${s / N})`;
        g.beginPath(); g.roundRect(px(x0 - e), py(y1 + e), (x1 - x0 + 2 * e) * k, (y1 - y0 + 2 * e) * k, e * k); g.fill();
      }
    }
  });
  const grain = canvasTex(256, 256, (g, gw, gh) => {
    const R = rng(77), im = g.createImageData(gw, gh);
    for (let i = 0; i < gw * gh; i++) { const v = 128 + (R() + R() - 1) * 32; im.data.set([v, v, v, 255], i * 4); }
    g.putImageData(im, 0, 0);
    for (let n = 0; n < 900; n++) { g.fillStyle = R() < 0.5 ? "rgba(70,70,70,0.22)" : "rgba(190,190,190,0.2)"; g.fillRect(R() * gw, R() * gh, 2 + R() * 7, 2 + R() * 3); }
  }, { repeat: [1, 1], srgb: false });
  const m = new THREE.MeshLambertMaterial({ map });
  m.grainMap = grain;                              // on the material, so it is freed with the scene
  m.onBeforeCompile = (s) => {
    s.uniforms.grainMap = { value: grain };
    s.uniforms.grainRep = { value: new THREE.Vector2((X1 - X0) / 1.6, (Y1 - Y0) / 1.6) };
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nuniform sampler2D grainMap; uniform vec2 grainRep;")
      .replace("#include <map_fragment>", "#include <map_fragment>\n  diffuseColor.rgb *= 2.0 * texture2D(grainMap, vMapUv * grainRep).r;");
  };
  m.customProgramCacheKey = () => "r3d-carpet";
  return m;
}

// the hall floor round the carpet: grey near the field, fading into the dark. Colours are per vertex: no texture
export function hallFloor(size, reach) {
  const [X0, Y0, X1, Y1] = size, nx = 26, ny = 18;
  const g = new THREE.PlaneGeometry(X1 - X0 + 2 * reach, Y1 - Y0 + 2 * reach, nx, ny);
  g.translate((X0 + X1) / 2, (Y0 + Y1) / 2, -0.02);
  const p = g.attributes.position, col = new Float32Array(p.count * 3), a = new THREE.Color(0x323438), b = new THREE.Color(HALL), c = new THREE.Color();
  for (let i = 0; i < p.count; i++) {
    const dx = Math.max(X0 - p.getX(i), p.getX(i) - X1, 0), dy = Math.max(Y0 - p.getY(i), p.getY(i) - Y1, 0);
    const u = Math.min(1, Math.hypot(dx, dy) / (reach * 0.92));
    c.copy(a).lerp(b, 1 - (1 - u) * (1 - u)).toArray(col, i * 3);
  }
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  return new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false }));
}

// The stands along both sides, full of people: drawn dim and out of focus, so that the field stands before a hall and not
// before nothing. One slope a side facing the field, one mesh, one picture. A side is left out while the camera is over
// it, and both are from high up. mid: the field's middle line (y).
export function stands(size) {
  const [X0, Y0, X1, Y1] = size, mid = (Y0 + Y1) / 2, over = 7, near = 2.6, deep = 9, low = 0.25, high = 5.6, nx = 12;
  const map = canvasTex(512, 256, (g, w, h) => {                         // 14 m of them; few pixels: far off and out of focus
    const R = rng(4414), rows = 9, dy = h / rows, pick = (l) => l[Math.floor(R() * R() * l.length)];
    g.fillStyle = "#101216"; g.fillRect(0, 0, w, h);
    const wear = ["#1a1c21", "#22252c", "#2b2e36", "#16181c", "#383c45", "#1c2f58", "#2a2f3a", "#4a2027", "#254a86", "#23493a", "#7c8088", "#6e2a33", "#8a6f2c", "#b9bcc2"];
    const skin = ["#a97c62", "#8f6249", "#c09a82", "#6e4a36", "#543628"], hair = ["#15110f", "#2a1d15", "#0f1012", "#4d3521", "#75603c"];
    for (let r = 0; r < rows; r++) {                                     // from the back row down, each before the one behind it
      for (let x = -R() * 14; x < w + 10; x += 14 + R() * 9) {
        if (R() < 0.08) continue;                                        // an empty seat
        const t = r * dy + (R() - 0.5) * 7, z = 3.5 + R() * 0.8, lean = (R() - 0.5) * 3;
        g.fillStyle = pick(wear); g.beginPath(); g.roundRect(x - 9 - R(), t + 2 * z, 18 + R() * 3, dy, [7, 7, 0, 0]); g.fill();
        g.fillStyle = "rgba(8,9,12,0.35)"; g.fillRect(x - 10, t + 2 * z + dy * 0.62, 21, dy * 0.4);
        g.fillStyle = pick(hair); g.beginPath(); g.arc(x + lean, t + z * 0.9, z * 1.06, 0, 7); g.fill();
        g.fillStyle = pick(skin); g.beginPath(); g.ellipse(x + lean, t + z * 1.25, z * 0.74, z * 0.86, 0, 0, 7); g.fill();
      }
    }
  }, { repeat: [1, 1] });
  const p = [], uv = [], col = [], ix = [], a = X0 - over, b = X1 + over, hall = new THREE.Color(HALL);
  for (const s of [-1, 1]) for (let k = 0; k <= nx; k++) for (const v of [0, 1]) {
    const u = k / nx, x = a + (b - a) * u, edge = Math.min(1, Math.min(u, 1 - u) * 5), i = p.length / 3;
    p.push(x, (s < 0 ? Y0 : Y1) + s * (v ? deep : near), v ? high : low);
    uv.push((s * (x - a)) / 14 + (s < 0 ? 0.37 : 0), v);
    const lit = edge * (v ? 0.35 : 0.75); col.push(lit, lit, lit * 1.06);
    if (k < nx && !v) s < 0 ? ix.push(i, i + 1, i + 3, i, i + 3, i + 2) : ix.push(i, i + 3, i + 1, i, i + 2, i + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(ix);
  const m = new THREE.MeshBasicMaterial({ map, vertexColors: true, toneMapped: false, side: THREE.DoubleSide });
  m.onBeforeCompile = (s) => {
    s.uniforms.hall = { value: hall };
    s.vertexShader = s.vertexShader.replace("#include <project_vertex>", `#include <project_vertex>
      float over = (cameraPosition.y - ${mid.toFixed(3)}) * sign(position.y - ${mid.toFixed(3)}) - ${((Y1 - Y0) / 2).toFixed(3)};
      if (over > 0.0 || cameraPosition.z > 13.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);`);
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec3 hall;")
      .replace("#include <color_fragment>", "diffuseColor.rgb = diffuseColor.rgb * vColor + hall * (1.0 - vColor);");
  };
  m.customProgramCacheKey = () => `r3d-stands${mid}`;
  const o = new THREE.Mesh(g, m);
  o.frustumCulled = false;
  return o;
}

// ------------------------------------------------------------------ graphics and tags, one atlas
// 36h11 AprilTag cells of ids 1 to 32 (the public tag family), 6 x 6 bits, row by row from the top left, as OpenCV
// draws them. The field's tags are printed half a turn from that (measured by the Blender work on the Ontario
// provincials' video, event_looks.json print_turn_deg), so they are read backwards here.
const TAG36 = ("92d18fe9b 7089014bb 193979e27 44153d3d7 35cd5b8cf a10ba56a0 2b874a608 b57fb8d44 4e20b5a64 61d897f2c ab3469ffc "
  + "594ca45c2 fa1c2d2e2 97c24b972 75928624a 1caafe99a 3236ddc16 884e527d6 5771a8c7e f52925b81 2e59cc1a1 7fa58ab31 eb43384f9 "
  + "3913d5345 d79b1a3b5 0dfbe768d 5cd7a031d b9c8f7a4b 46987e06b 6e0c5d527 5bc567bb4 1e6302bc2").split(" ");
const AW = 1024, AH = 512, TCELL = 5;
const R_TOWER = [4, 4, 300, 252], R_HUB = [312, 4, 400, 254], R_SPON = [4, 268, 640, 55], R_WHITE = [724, 4, 40, 40];
const tagRect = (id) => [4 + ((id - 1) % 16) * 60, 336 + Math.floor((id - 1) / 16) * 60, 50, 50];
const uvOf = ([x, y, w, h]) => [x / AW, 1 - (y + h) / AH, (x + w) / AW, 1 - y / AH];
export const ATLAS = { tower: uvOf(R_TOWER), hub: uvOf(R_HUB), sponsor: uvOf(R_SPON), tag: (id) => uvOf(tagRect(id)),
  white: [(R_WHITE[0] + 20) / AW, 1 - (R_WHITE[1] + 20) / AH] };

export function atlasTexture() {
  return canvasTex(AW, AH, (g) => {
    g.fillStyle = "#fff"; g.fillRect(0, 0, AW, AH);
    // a plain teal panel on black: a dashed line round it and a few blocks (a stand-in, not the printed artwork).
    // pts: the panel's outline, in parts of the rectangle
    const panel = ([x, y, w, h], pts, inset, blocks) => {
      const path = (d) => {
        const cx = 0.5, cy = 0.5, f = (v, c) => c + (v - c) * (1 - d);
        g.beginPath(); pts.forEach(([u, v], i) => g[i ? "lineTo" : "moveTo"](x + f(u, cx) * w, y + f(v, cy) * h)); g.closePath();
      };
      g.fillStyle = "#0c0d0f"; g.fillRect(x - 4, y - 4, w + 8, h + 8);
      g.strokeStyle = "#9caebf"; g.lineWidth = 3; g.setLineDash([17, 5]); path(0.02); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#8198ae"; path(inset); g.fill();
      for (const [u, v, s, c] of blocks) {                              // hexagons
        g.fillStyle = c; g.beginPath();
        for (let q = 0; q < 6; q++) g[q ? "lineTo" : "moveTo"](x + u * w + s * h * Math.sin((q * Math.PI) / 3), y + v * h - s * h * Math.cos((q * Math.PI) / 3));
        g.fill();
      }
    };
    const INK = "#17323d", MID = "#3f8b99";
    panel(R_TOWER, [[0, 0], [1, 0], [1, 1], [0, 1]], 0.075, [[0.5, 0.36, 0.17, INK], [0.5, 0.36, 0.1, "#e9b43a"], [0.32, 0.72, 0.06, MID], [0.5, 0.72, 0.06, INK], [0.68, 0.72, 0.06, MID]]);
    // on the hub the panel's lower edge follows the bump's ridge
    panel(R_HUB, [[0, 0], [1, 0], [1, 1], [0.5, 0.79], [0, 1]], 0.06, [[0.27, 0.4, 0.2, INK], [0.27, 0.4, 0.12, "#e9b43a"], [0.58, 0.4, 0.075, MID], [0.7, 0.4, 0.075, INK], [0.82, 0.4, 0.075, MID]]);
    // the sponsor band of a driver station: a pale strip with plain blocks
    const [sx, sy, sw, sh] = R_SPON;
    g.fillStyle = "#e6e8ea"; g.fillRect(sx, sy, sw, sh);
    [[0.06, 0.1, "#c3c9d1"], [0.21, 0.13, "#d3d8de"], [0.39, 0.08, "#c3c9d1"], [0.52, 0.14, "#d3d8de"], [0.71, 0.09, "#c3c9d1"], [0.84, 0.11, "#d3d8de"]]
      .forEach(([u, l, c]) => { g.fillStyle = c; g.fillRect(sx + u * sw, sy + sh * 0.34, l * sw, sh * 0.32); });
    TAG36.forEach((hex, i) => {
      const [x, y] = tagRect(i + 1), bits = [...hex].map((c) => parseInt(c, 16).toString(2).padStart(4, "0")).join("");
      g.fillStyle = "#0a0a0b"; g.fillRect(x + TCELL, y + TCELL, 8 * TCELL, 8 * TCELL);
      g.fillStyle = "#fff";
      for (let b = 0; b < 36; b++) if (bits[35 - b] === "1") g.fillRect(x + (2 + (b % 6)) * TCELL, y + (2 + Math.floor(b / 6)) * TCELL, TCELL, TCELL);
    });
  }, { aniso: 8 });
}

export const diamondTexture = () => canvasTex(64, 64, (g, w, h) => {
  g.fillStyle = "#d1d2d4"; g.fillRect(0, 0, w, h);
  g.lineCap = "round"; g.lineWidth = 5;
  for (const [x, y, s, c] of [[16, 16, 1, "#eef0f2"], [48, 48, 1, "#eef0f2"], [48, 16, -1, "#a0a3a7"], [16, 48, -1, "#a0a3a7"]]) {
    g.strokeStyle = c; g.beginPath(); g.moveTo(x - 8, y + 8 * s); g.lineTo(x + 8, y - 8 * s); g.stroke();
  }
  const R = rng(913);
  for (let i = 0; i < 85; i++) {
    g.fillStyle = i % 2 ? "rgba(36,28,22,0.2)" : "rgba(255,255,255,0.6)";
    g.fillRect(R() * w, R() * h, 1 + R() * 9, 0.65);
  }
}, { repeat: [1, 1] });

// thin dark cord in a diamond mesh, open between the cords: one cell per tile, faint from afar
export const NET_CELL = 0.064;                    // metres across a tile (a 1.8 in cell set on its corner)
export const netTexture = () => canvasTex(64, 64, (g, w, h) => {
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "rgba(30,31,34,0.9)"; g.lineWidth = 3.4;
  for (const [a, b] of [[[-8, -8], [72, 72]], [[-8, 72], [72, -8]]]) { g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }
}, { repeat: [1, 1], aniso: 8 });

// ------------------------------------------------------------------ clear plastic
// Nearly invisible face on, a pale reflection at a grazing angle. glow (0..1) fills it with the tint, for a hub's
// funnel while the hub is lit. One pass, both sides.
export function clearMaterial({ color = 0xc9d6e2, face = 0.05, edge = 0.34, tint = 0xffffff } = {}) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true,
    uniforms: { uColor: { value: new THREE.Color(color) }, uTint: { value: new THREE.Color(tint) }, uFace: { value: face }, uEdge: { value: edge }, uGlow: { value: 0 }, uFade: { value: 1 } },
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalMatrix * normal; vV = -mv.xyz; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 uColor, uTint; uniform float uFace, uEdge, uGlow, uFade; varying vec3 vN; varying vec3 vV;
      void main() {
        float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
        float a = uFace + uEdge * f * f * f * f;
        gl_FragColor = vec4(mix(uColor * 0.62, uTint, min(1.0, uGlow * 1.6)), uFade * min(0.85, a + uGlow * (0.26 + 0.3 * f)));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
}

// ------------------------------------------------------------------ fuel
// aFoam: linear colour multiplier and visibility. aShade: light blocked by neighbours, or travel during exposure.
// Both effects leave the instance matrices alone, so the shadow pass sees the actual position and radius.
export function fuelMaterial(color, flying) {
  const m = new THREE.MeshLambertMaterial({ color, transparent: flying, depthWrite: !flying });
  if (!flying) {
    // A little broken light on the foam, averaging to white with distance.
    m.map = canvasTex(64, 64, (g, w, h) => {
      const R = rng(433), im = g.createImageData(w, h);
      for (let i = 0; i < w * h; i++) { const v = 217 + R() * 38; im.data.set([v, v, v, 255], 4 * i); }
      g.putImageData(im, 0, 0);
    }, { repeat: [3, 2], srgb: false, aniso: 1 });
    m.color.multiplyScalar(255 / 236);
  }
  m.onBeforeCompile = (s) => {
    const vary = "varying vec4 vFoam;" + (flying ? " varying vec3 vTrail;" : "");
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 aFoam, aShade; " + vary)
      .replace("#include <project_vertex>", `#include <project_vertex>
        vFoam = aFoam;
        ${flying ? `
        // Stretch along projected velocity only. aShade.xyz is travel in diameters.
        vec3 centre = (modelViewMatrix * instanceMatrix[3]).xyz;
        vec3 d = mat3(modelViewMatrix) * aShade.xyz;
        vec2 path = d.xy - centre.xy * (d.z / min(-0.01, centre.z));
        float len = length(path);
        vec2 axis = len > 0.0001 ? path / len : vec2(1.0, 0.0);
        vec2 q = (normalMatrix * normal).xy;
        float along = dot(q, axis);
        vTrail = vec3(along * (1.0 + len), dot(q, vec2(-axis.y, axis.x)), len);
        mvPosition.xy += axis * (along * length(position) * len);
        gl_Position = projectionMatrix * mvPosition;` : `
        float blocked = dot(normal, aShade.xyz) + aShade.w * (1.0 - max(0.0, normal.z));
        vFoam.rgb *= 1.0 - clamp(blocked, 0.0, 0.68);`}`);
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\n" + vary)
      .replace("#include <color_fragment>", `#include <color_fragment>
        diffuseColor.rgb *= vFoam.rgb;
        ${flying ? `
        // Fraction of the shutter interval that the moving disc covered this pixel.
        float chord = sqrt(max(0.0, 1.0 - vTrail.y * vTrail.y)), t = max(0.001, vTrail.z);
        diffuseColor.a *= clamp((min(chord, vTrail.x + t) - max(-chord, vTrail.x - t)) / (2.0 * t), 0.0, 1.0);` : `
        if (vFoam.a < 0.99 && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) > vFoam.a) discard;`}`);
  };
  m.customProgramCacheKey = () => flying ? "r3d-flight" : "r3d-fuel";
  return m;
}

// Sum nearby occluders once per pair in an XY grid. The vector points into the pile, the fourth term darkens
// the sides even when opposite neighbours cancel. No depth buffer reads or history between pictures.
export function pileShade(cap, radius) {
  const reach = 3.2 * radius, grid = new Int16Array(128 * 64), next = new Int16Array(cap);
  return (A, shade, n) => {
    grid.fill(-1); shade.fill(0, 0, 4 * n);
    for (let i = 0; i < n; i++) {
      const a = i * 16, b = i * 4, x = A[a + 12], y = A[a + 13], z = A[a + 14];
      const cell = 128 * (8 + Math.floor(y / reach)) + 16 + Math.floor(x / reach);
      shade[b + 2] -= 0.38 * Math.max(0, 1.6 - z / radius);
      for (let r = cell - 128; r <= cell + 128; r += 128) for (let c = r - 1; c <= r + 1; c++) {
        for (let j = grid[c]; j >= 0; j = next[j]) {
          const p = j * 16, q = j * 4, dx = A[p + 12] - x, dy = A[p + 13] - y, dz = A[p + 14] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= reach * reach) continue;
          const w = Math.min(1, (1 - d2 / (reach * reach)) * 1.64) * A[a] * A[p], f = 0.29 * w / (2 * radius);
          shade[b] += dx * f; shade[b + 1] += dy * f; shade[b + 2] += dz * f; shade[b + 3] += 0.1 * w;
          shade[q] -= dx * f; shade[q + 1] -= dy * f; shade[q + 2] -= dz * f; shade[q + 3] += 0.1 * w;
        }
      }
      next[i] = grid[cell]; grid[cell] = i;
    }
  };
}

// ------------------------------------------------------------------ contact shading under moving things
// One flat dark patch per instance, on the carpet under a ball or a robot. The instance matrix is the ball's own (the
// attribute can be shared) or a robot's floor pose; the patch fades out as the thing rises, and its strength is the
// matrix's z scale. half: half the patch's side in the instance's units; core: how much of it is the solid footprint
export function contactMaterial({ half, core, strength, rise, box = false }) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { uHalf: { value: half }, uCore: { value: core }, uStr: { value: strength }, uRise: { value: rise } },
    vertexShader: `uniform float uHalf, uStr; uniform vec2 uRise; varying vec2 vP; varying float vA;
      void main() {
        vec3 c = instanceMatrix[3].xyz;
        vA = uStr * min(1.0, length(instanceMatrix[2].xyz)) * (1.0 - smoothstep(uRise.x, uRise.y, c.z));
        vP = position.xy;
        vec2 q = (mat2(instanceMatrix[0].xy, instanceMatrix[1].xy) * position.xy) * uHalf;
        gl_Position = vA < 0.01 ? vec4(2.0, 2.0, 2.0, 1.0) : projectionMatrix * viewMatrix * vec4(c.xy + q, 0.006, 1.0);
      }`,
    fragmentShader: `uniform float uCore; varying vec2 vP; varying float vA;
      void main() {
        ${box ? "vec2 d = max(abs(vP) - uCore, 0.0); float r = length(d) / (1.0 - uCore);" : "float r = max(length(vP) - uCore, 0.0) / (1.0 - uCore);"}
        float k = max(0.0, 1.0 - r);
        gl_FragColor = vec4(0.012, 0.013, 0.016, vA * k * k);
      }`,
  });
}
