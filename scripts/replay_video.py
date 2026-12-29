"""The broadcast above, our 3D replay below: the same moment through the same camera, to see how well they line up.

    python scripts/replay_video.py 2026cmptx_f1m3 --video match.mp4 -o out.mp4          the match, with its sound
    python scripts/replay_video.py 2026cmptx_f1m3 --video match.mp4 --from 20 --to 40 -o out.mp4
    python scripts/replay_video.py 2026cmptx_f1m3 --video match.mp4 --still 12 40 90 -o stills/      one picture each
    python scripts/replay_video.py 2026cmptx_f1m3 --video match.mp4 --overlay 12 40 90 -o overlays/  drawn on the broadcast

MATCH is a match key or the path of a saved result. Times are match seconds (0: AUTO starts on our clock). The event
needs a solved wide camera (scripts/calibrate_camera3d.py). The broadcast's wide shot is straightened to the view the
replay draws, so a robot is straight above itself. The replay is drawn by the installed Chrome (or Edge) without a
window, moment by moment and never in real time; no model runs.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's code, whichever is installed

from autoscout import boardsteps, config  # noqa: E402
from autoscout.integration import export_result
from autoscout.replay import wide_camera
from autoscout.video import Video

WIDTH, FPS, BAR = 1920, 30, 64
STATIC = Path(config.__file__).parent / "web" / "static" / "replay3d"
COLOURS = {"red": (60, 60, 255), "blue": (255, 140, 40)}  # BGR
PAGE = """<!doctype html><meta charset=utf8><style>html,body{margin:0;background:#000}#r{width:%dpx;height:%dpx}</style><div id=r></div>
<script type=module>
import { toReplay, mountReplay } from "/replay3d/viewer.js";
import { toMatch, FPS, PRE_S } from "/replay3d/replay-data.js";
const say = (what) => fetch("/log", { method: "POST", body: String(what) });
addEventListener("error", (e) => say(e.message)); addEventListener("unhandledrejection", (e) => say(e.reason && e.reason.stack || e.reason));
const job = await (await fetch("/job.json")).json(), replay = toReplay(job.match), m = toMatch(replay), ov = m.overlay;
const h = await mountReplay(document.getElementById("r"), { replay, clock: "host", autoplay: false, ui: "none", fallback: false, camera: "broadcast" });
if (!h || !h.status.ok) throw new Error("the replay did not start: " + JSON.stringify(h && h.status));
h.setLabels(job.labels);
const frame = () => new Promise((ok) => requestAnimationFrame(ok)), canvas = [...document.querySelectorAll("#r, #r *")].map((e) => (e.shadowRoot || e).querySelector("canvas")).find(Boolean);
const at = (list, t) => { const f = Math.floor((t + PRE_S) * FPS + 1e-6); let v = null; for (const [k, x] of list) { if (k > f) break; v = x; } return v; };
const wait = h.whenBalls(Infinity); if (wait) await wait;
if (h.status.balls !== "done") throw new Error("no balls: " + JSON.stringify(h.status));
for (let i = 0; i < 20; i++) { h.seek(job.times[0] + i / 1000); await frame(); }     // shaders and textures
const send = (k, body, tries = 3) => fetch(`/frame?k=${k}`, { method: "POST", body }).catch((e) => { if (!tries) throw e; return send(k, body, tries - 1); });
let busy = [];
for (let k = 0; k < job.times.length; k++) {
  const t = job.times[k];
  h.seek(t); await frame();        // the replay's own animation frame comes first; its picture is gone after this one
  const head = { board: [ov.timer_s, ov.red_score, ov.blue_score, ov.phase].map((l) => at(l, t)), seen: h.debugSeen() };
  let body;
  if (job.layers) { const L = {}; for (const l of ["robots", "field"]) L[l] = ["#000", "#fff"].map((c) => h.debugLayer(l, c)); body = JSON.stringify({ ...head, layers: L }); }
  else {
    const picture = new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.95));     // of what this animation frame drew
    body = new Blob([JSON.stringify(head), "\\n", await picture]);
  }
  busy.push(send(k, body));
  if (busy.length > 4) await busy.shift();
}
await Promise.all(busy);
</script>"""


class Replay:
    """The replay's pictures at the given moments, in order: iterate for (what the page says of it, picture)."""

    def __init__(self, match: dict, times: list[float], size: tuple[int, int], layers=False, labels=True):
        self.n, self.got, self.came, self.ready, self.error = len(times), {}, set(), threading.Condition(), None
        self.room = threading.Semaphore(40)  # pictures waiting to be used
        job, page = json.dumps({"match": match, "times": times, "layers": layers, "labels": labels}).encode(), (PAGE % size).encode()
        outer, types = self, {".js": "text/javascript", ".json": "application/json"}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # connections stay open

            def log_message(self, *a): ...

            def answer(self, body=b"", kind="text/html", code=200):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/":
                    return self.answer(page)
                if path == "/job.json":
                    return self.answer(job, types[".json"])
                f = (STATIC / path.removeprefix("/replay3d/")).resolve()
                if path.startswith("/replay3d/") and f.is_relative_to(STATIC.resolve()) and f.is_file():
                    return self.answer(f.read_bytes(), types.get(f.suffix, "application/octet-stream"))
                self.answer(code=404)

            def do_POST(self):
                body, url = self.rfile.read(int(self.headers["Content-Length"])), urlsplit(self.path)
                if url.path == "/log":
                    outer.error = body.decode("utf-8", "replace")
                else:
                    k = int(parse_qs(url.query)["k"][0])
                    if k not in outer.came:  # not sent again after a lost connection
                        outer.came.add(k)
                        outer.room.acquire()
                        outer.got[k] = body
                with outer.ready:
                    outer.ready.notify_all()
                self.answer()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda *a: None  # the browser is stopped with its connections open
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.profile = tempfile.mkdtemp(prefix="replay-video-")
        self.chrome = subprocess.Popen(
            [browser(), "--headless=new", f"--user-data-dir={self.profile}", f"--window-size={size[0]},{size[1] + 200}", "--force-device-scale-factor=1",
             "--ignore-gpu-blocklist", "--enable-gpu", *(["--use-angle=d3d11"] if os.name == "nt" else []), "--disable-gpu-vsync",
             "--disable-frame-rate-limit", "--no-first-run", "--mute-audio", f"http://127.0.0.1:{self.server.server_address[1]}/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __iter__(self):
        for k in range(self.n):
            until = time.time() + (180 if k == 0 else 60)
            with self.ready:
                while k not in self.got and not self.error and self.chrome.poll() is None and time.time() < until:
                    self.ready.wait(1)
            if k not in self.got:
                raise RuntimeError(f"the browser gave no picture {k}: {self.error or 'it closed or stopped answering'}")
            body = self.got.pop(k)
            self.room.release()
            if body[-1:] == b"}":  # layers: only JSON
                head = json.loads(body)
                yield head, {k: [unpng(p) for p in v] for k, v in head.pop("layers").items()}
            else:
                head, picture = body.split(b"\n", 1)
                yield json.loads(head), cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)

    def close(self):
        if os.name == "nt":  # with the processes it started
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.chrome.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            self.chrome.terminate()
        self.chrome.wait()
        self.server.shutdown()
        shutil.rmtree(self.profile, ignore_errors=True)


def unpng(url: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)


def browser() -> str:
    roots = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    places = [Path(r) / p for p in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe") for r in roots if r]
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if found := shutil.which(name):
            return found
    for p in [*places, Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]:
        if p.is_file():
            return str(p)
    raise SystemExit("Chrome or Edge is needed to draw the replay")


class Straight:
    """The broadcast's wide shot as the replay's camera would show it: no lens, `tan` from edge to edge."""

    def __init__(self, result: dict, frame_size: tuple[int, int]):
        if (found := wide_camera(result)) is None:
            raise SystemExit(f"{result['event_key']} has no solved wide camera (scripts/calibrate_camera3d.py)")
        self.cam, _, (l, t, r, b) = found
        self.size = WIDTH, 2 * round(WIDTH * (b - t) / (r - l) / 2)
        x, y = np.meshgrid(l + (np.arange(self.size[0]) + 0.5) / self.size[0] * (r - l), t + (np.arange(self.size[1]) + 0.5) / self.size[1] * (b - t))
        rays = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ self.cam.R  # rows of R: right, down, forward
        px = np.asarray(self.cam.project(self.cam.centre + 5 * rays), np.float32).reshape(self.size[1], self.size[0], 2)
        self.maps = [px[..., i] * (frame_size[i] / self.cam.size[i]) for i in (0, 1)]
        self.tan = l, t, r, b

    def __call__(self, frame):
        return cv2.remap(frame, *self.maps, cv2.INTER_LANCZOS4)

    def place(self, xyz) -> tuple[int, int]:
        """Where a point of the field is in the straightened picture."""
        x, y, z = self.cam.R @ (np.asarray(xyz, float) - self.cam.centre)
        l, t, r, b = self.tan
        return round((x / z - l) / (r - l) * self.size[0]), round((y / z - t) / (b - t) * self.size[1])


def board_strip(layout, frame):
    """The rows of the frame with the scoreboard."""
    boxes = [layout.timer, layout.red_score, layout.blue_score]
    top, bottom = min(b[1] for b in boxes), max(b[1] + b[3] for b in boxes)
    pad = round(0.35 * (bottom - top))
    strip = frame[max(0, top - pad): bottom + pad]
    return cv2.resize(strip, (WIDTH, round(strip.shape[0] * WIDTH / strip.shape[1])), interpolation=cv2.INTER_AREA)


def text(img, s, x, y, size=1.0, colour=(235, 235, 235), centre=False, thick=2):
    if centre:
        x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0] // 2
    cv2.putText(img, s, (round(x), round(y)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def replay_bar(head, t, red_left):
    """The replay's own clock and score, to compare with the broadcast's above: each alliance on the same side."""
    img, mid = np.full((BAR, WIDTH, 3), 22, np.uint8), WIDTH // 2
    timer, red, blue, phase = head["board"]
    text(img, "3D REPLAY", 24, 43, 0.95)
    if red is not None and blue is not None:
        text(img, str(red), mid + (-170 if red_left else 170), 45, 1.25, COLOURS["red"], True, 3)
        text(img, str(blue), mid + (170 if red_left else -170), 45, 1.25, COLOURS["blue"], True, 3)
    text(img, "0:00" if phase == "post" or timer is None else f"{timer // 60}:{timer % 60:02d}", mid, 45, 1.25, centre=True, thick=3)
    text(img, f"{t:.1f} s", WIDTH - 150, 43, 0.8, (150, 150, 150))
    return img


def over(picture, layer, solid):
    """A layer of the replay, drawn on black and on white, over the picture; `solid`: how opaque it gets."""
    black, white = layer
    alpha = np.clip(1 - (white - black).mean(axis=2, keepdims=True) / 255, 0, 1)
    return picture * (1 - solid * alpha) + solid * black, alpha[..., 0]


def draw_overlay(picture, head, layers, slots, straight, t):
    """Three pictures of one moment: the broadcast, the replay's robots over it, the replay's field over it."""
    robots, alpha = over(picture.astype(np.float32), layers["robots"], 0.5)
    robots = np.ascontiguousarray(np.clip(robots, 0, 255).astype(np.uint8))
    edges, _ = cv2.findContours((alpha > 0.2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(robots, edges, -1, (0, 255, 255), 1, cv2.LINE_AA)
    for slot, s in head["seen"].items():
        if s["x"] is None:
            continue
        x, y = straight.place((s["x"], s["y"], 1.0))
        lost = " lost" if s["notSeen"] else " est." if s.get("est") else ""
        text(robots, slots.get(slot, slot) + lost, x, y - 8, 0.55, (0, 0, 0), True, 4)
        text(robots, slots.get(slot, slot) + lost, x, y - 8, 0.55, (0, 255, 255), True, 1)
    field = np.clip(over(picture.astype(np.float32), layers["field"], 0.5)[0], 0, 255).astype(np.uint8)
    plain = picture.copy()
    for img, name in ((plain, f"broadcast, {t:.1f} s"), (robots, "robots of the replay over it"), (field, "field of the replay over it")):
        text(img, name, 16, 30, 0.7, (0, 0, 0), thick=4)
        text(img, name, 16, 30, 0.7, (255, 255, 255), thick=1)
    return np.vstack([plain, robots, np.ascontiguousarray(field)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--video", required=True)
    ap.add_argument("--from", dest="start", type=float)
    ap.add_argument("--to", dest="stop", type=float)
    ap.add_argument("--still", type=float, nargs="+", metavar="T")
    ap.add_argument("--overlay", type=float, nargs="+", metavar="T")
    ap.add_argument("-o", "--out", required=True, help="the video, or the folder for the pictures")
    a = ap.parse_args()

    path = Path(a.match) if a.match.endswith(".json") else config.DATA_DIR / "results" / f"{a.match}.json"
    result, video = json.loads(path.read_text(encoding="utf-8")), Video(a.video)
    layout = find_layout(result, video)
    if not result.get("scoreboard_steps"):
        result["scoreboard_steps"] = steps_of(result, video, layout, a.video)
    match, clock = export_result(result)["match"], result["clock"]
    start = clock["auto_end_vt"] - clock["auto_len"]  # match second 0 in the video
    straight = Straight(result, (video.width, video.height))
    slots = {f"{al[0].upper()}{i + 1}": str(t).removeprefix("frc") for al in ("red", "blue") for i, t in enumerate(match[al][:3])}
    out = Path(a.out)

    if times := a.overlay or a.still:
        out.mkdir(parents=True, exist_ok=True)
        times = sorted(times)
        replay = Replay(match, times, straight.size, layers=bool(a.overlay))
        try:
            for t, (vt, frame), (head, drawn) in zip(times, video.iter_at([start + t for t in times]), replay):
                img = (draw_overlay(straight(frame), head, drawn, slots, straight, t) if a.overlay else
                       np.vstack([board_strip(layout, frame), straight(frame), replay_bar(head, t, layout.red_score[0] < layout.blue_score[0]), drawn]))
                name = out / f"{result['match_key']}_{'overlay' if a.overlay else 'still'}_{t:05.1f}.png"
                cv2.imwrite(str(name), img)
                print(name)
        finally:
            replay.close()
        return

    first = max(-start, a.start if a.start is not None else -1.5)
    last = min(video.duration - start, a.stop if a.stop is not None else clock["teleop_end_vt"] - start + 3)
    times = [round(first + k / FPS, 4) for k in range(int((last - first) * FPS))]
    replay, encoder, began = Replay(match, times, straight.size), None, time.time()
    try:
        for k, (t, (vt, frame), (head, drawn)) in enumerate(zip(times, video.iter_at([start + t for t in times]), replay)):
            img = np.vstack([board_strip(layout, frame), straight(frame), replay_bar(head, t, layout.red_score[0] < layout.blue_score[0]), drawn])
            img = img[: img.shape[0] // 2 * 2]
            if encoder is None:
                encoder = subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{img.shape[1]}x{img.shape[0]}", "-r", str(FPS), "-i", "-",
                     "-ss", f"{start + first:.4f}", "-t", f"{len(times) / FPS:.4f}", "-i", a.video, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)],
                    stdin=subprocess.PIPE)
            encoder.stdin.write(img.tobytes())
            if k and k % 300 == 0:
                print(f"{t:.0f} s ({k / (time.time() - began):.0f} pictures a second)", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("ffmpeg failed")
        print(out)
    finally:
        replay.close()
        if encoder and encoder.poll() is None:
            encoder.kill()


def find_layout(result, video):
    from autoscout import overlay
    from autoscout.field import Calibration

    cal = Calibration.load(result["event_key"])
    if cal and cal.overlay and tuple(cal.overlay.get("frame_size", ())) == (video.width, video.height):
        return overlay.OverlayLayout.from_dict(cal.overlay)
    return overlay.detect_layout(video)


def steps_of(result, video, layout, source) -> dict:
    """The scoreboard's changes, for a result analyzed before they were kept: read once from the video."""
    kept = config.DATA_DIR / "scoreboard_steps" / f"{result['match_key']}_{Path(source).stem}.json"
    if kept.exists():
        return json.loads(kept.read_text())
    timeline = boardsteps.saved_timeline(result)
    if timeline is None:
        return {}
    print("reading the scoreboard from the video ...", flush=True)
    steps = boardsteps.read_video(video, layout, timeline)
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(steps))
    return steps


if __name__ == "__main__":
    main()
