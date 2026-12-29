"""Video download (yt-dlp) and frame access."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import config, interlace

VIDEO_DIR = config.DATA_DIR / "videos"


def match_video(match, height: int = 1080) -> Path:
    """Resolve a TBA video or a documented local broadcast excerpt."""
    if match.local_video:
        path = Path(match.local_video)
        if not path.is_file():
            raise FileNotFoundError(f"Local match video is missing: {path}")
        return ensure_decodable(path)
    if not match.videos:
        raise RuntimeError(f"No video for {match.key}")
    return download(match.videos[0], height=height)


def download(youtube_id: str, out_dir: Path | None = None, height: int = 720) -> Path:
    """Download a YouTube video (H.264 preferred so OpenCV can decode it everywhere)."""
    out_dir = out_dir or VIDEO_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("mp4", "mkv", "webm"):
        p = out_dir / f"{youtube_id}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return ensure_decodable(p)
    fmt = (
        f"bv*[height<={height}][vcodec^=avc1]+ba/bv*[height<={height}][vcodec^=avc1]/"
        f"bv*[height<={height}]+ba/b[height<={height}]/b"
    )
    cmd = [
        sys.executable, "-m", "yt_dlp", "-q", "--no-progress", "--no-playlist",
        "-f", fmt, "--merge-output-format", "mp4",
        "-o", str(out_dir / "%(id)s.%(ext)s"),
        "--js-runtimes", "node", "--remote-components", "ejs:github",
    ]
    login: list[str] = []
    if cookies := config.yt_cookies():
        login = ["--cookies", str(cookies)]
    elif browser := config.yt_cookies_browser():
        login = ["--cookies-from-browser", browser]
    cmd += login
    cmd.append(f"https://www.youtube.com/watch?v={youtube_id}")
    last_err = ""
    # When YouTube answers the default client with "confirm you're not a bot" (it does after many
    # downloads from one address), other player clients usually still work: web_embedded serves
    # 1080p H.264, mweb/android_vr are further fallbacks.
    # YouTube sometimes hides the formats from a signed-in account only, so the last try is signed out.
    tries = [(client, True) for client in (None, "web_embedded", "mweb", "android_vr")]
    if login:
        tries.append((None, False))
    for client, signed_in in tries:
        args = list(cmd)
        if not signed_in:
            i = args.index(login[0])
            del args[i : i + 2]
        if client:
            args[-1:-1] = ["--extractor-args", f"youtube:player_client={client}"]
        res = subprocess.run(args, capture_output=True, text=True)
        for ext in ("mp4", "mkv", "webm"):
            p = out_dir / f"{youtube_id}.{ext}"
            if p.exists() and p.stat().st_size > 0:
                return ensure_decodable(p)
        last_err = res.stderr[-2000:]
        # yt-dlp's --js-runtimes flag is unknown to old versions; retry without it.
        if "no such option" in last_err and "--js-runtimes" in cmd:
            i = cmd.index("--js-runtimes")
            del cmd[i : i + 4]
    raise RuntimeError(f"download failed for {youtube_id}: {last_err}")


# What OpenCV's decoder calls the codecs it reads everywhere (its "fourcc"), as ffprobe names them.
_OPENCV_CODECS = {"h264": "h264", "avc1": "h264", "x264": "h264", "hevc": "hevc", "hvc1": "hevc", "hev1": "hevc",
                  "h265": "hevc", "mp4v": "mpeg4", "fmp4": "mpeg4", "xvid": "mpeg4", "divx": "mpeg4"}


def _codec(path: Path) -> str:
    """The video stream's codec, as ffprobe names it. A file OpenCV opens and names as one of the codecs
    it decodes everywhere needs no ffprobe: starting that program can take many seconds (18 s on one
    Windows PC, per match), and the answer is the same."""
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            code = int(cap.get(cv2.CAP_PROP_FOURCC))
            name = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ").lower()
            if name in _OPENCV_CODECS:
                return _OPENCV_CODECS[name]
    finally:
        cap.release()
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return res.stdout.strip()


def ensure_decodable(path: Path) -> Path:
    """OpenCV's bundled FFmpeg can't decode AV1/VP9 everywhere; transcode those to H.264 once."""
    path = Path(path)
    if _codec(path) in ("h264", "hevc", "mpeg4", ""):
        return path
    out = path.with_name(path.stem + ".h264.mp4")
    if not out.exists():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "18", "-c:a", "aac", str(out)], check=True)
    path.unlink(missing_ok=True)
    final = path.with_suffix(".mp4") if path.suffix != ".mp4" else path
    out.rename(final)
    return final


SPARSE = 4  # fewer than one frame in this many wanted: the frames in between are left undecoded where they can be
CONVERTERS = 4  # threads that turn decoded pictures into BGR, for each sequential read


class _Sequence:
    """Frames of a file from index `first` on, decoded in order, the same pixels as cv2.VideoCapture's.

    OpenCV decodes 1080p H.264 at about 1,600 frames a second on an i9 but hands out 225: it converts every
    picture to BGR on the thread that asked for it. Here PyAV decodes, and the pictures somebody wants are
    converted a few at a time on threads of their own, by the same FFmpeg routine with the same settings
    (bicubic chroma, BT.601 whatever the file's tag says), so they come out bit for bit the same.
    `iter` yields (index, frame) for the indices `wanted` says yes to.

    `sparse`: for a reader that wants few of the frames. Those that no other frame is made from and nobody asked for
    are then not decoded at all: a third to two thirds of the work, on 2026 broadcasts."""

    def __init__(self, path: str, first: int, fps: float, sparse: bool = False):
        import av

        self.box = av.open(path)
        self.stream = self.box.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.first, self.fps, self.sparse = first, fps, sparse
        self.start = float((self.stream.start_time or 0) * self.stream.time_base)
        self.local = threading.local()
        if first:
            # the key frame at or before the frame before `first`: seeking lands on key frames only
            t = max(0.0, (first - 1) / fps) + self.start
            self.box.seek(int(t / self.stream.time_base), stream=self.stream, backward=True)

    def _bgr(self, picture) -> np.ndarray:
        from av.video.reformatter import Colorspace, Interpolation, VideoReformatter

        if not hasattr(self.local, "convert"):
            self.local.convert = VideoReformatter()
        out = self.local.convert.reformat(picture, format="bgr24", interpolation=Interpolation.BICUBIC,
                                          src_colorspace=Colorspace.ITU601)
        plane = out.planes[0]
        rows = np.frombuffer(plane, np.uint8).reshape(out.height, plane.line_size)
        return rows[:, :out.width * 3].reshape(out.height, out.width, 3).copy()  # writable, and its own memory

    def _index(self, pts: int) -> int:
        return int(round((float(pts * self.stream.time_base) - self.start) * self.fps))

    def _pictures(self, wanted) -> Iterator[tuple[int, object]]:
        """(index, decoded picture) from the first index on, in order: every one, or with `sparse` at least the wanted."""
        expect = None
        if not self.sparse:
            for picture in self.box.decode(self.stream):
                idx = self._index(picture.pts)
                if idx < self.first:
                    continue
                if expect is not None and idx != expect:
                    raise _Irregular(f"frame {idx} came where {expect} was due")
                expect = idx + 1
                yield idx, picture
            return
        codec, fed, expect = self.stream.codec_context, set(), self.first
        for packet in self.box.demux(self.stream):
            if packet.pts is not None:
                idx = self._index(packet.pts)
                if idx in fed:
                    raise _Irregular(f"two frames {idx}")
                fed.add(idx)
                codec.skip_frame = "DEFAULT" if idx >= self.first and wanted(idx) else "NONREF"
            for picture in packet.decode():
                idx = self._index(picture.pts)
                if idx < self.first:
                    continue
                # frames come out in order, so the packets of all before this one have gone in: each index once,
                # and none of those left out was asked for
                if idx < expect or any(j not in fed or wanted(j) for j in range(expect, idx)):
                    raise _Irregular(f"frame {idx} came where {expect} was due")
                fed = {j for j in fed if j >= idx}
                expect = idx + 1
                yield idx, picture

    def iter(self, wanted, last: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        waiting: deque = deque()
        with ThreadPoolExecutor(CONVERTERS, thread_name_prefix="video-bgr") as pool:
            try:
                for idx, picture in self._pictures(wanted):
                    if last is not None and idx > last:
                        break
                    if not wanted(idx):
                        continue
                    waiting.append((idx, pool.submit(self._bgr, picture)))
                    if len(waiting) > 2 * CONVERTERS:
                        i, job = waiting.popleft()
                        yield i, job.result()
                while waiting:
                    i, job = waiting.popleft()
                    yield i, job.result()
            finally:
                for _, job in waiting:
                    job.cancel()
                self.box.close()


class _Irregular(RuntimeError):
    """A file whose frames are not evenly timed: OpenCV counts them as they come, so it reads them."""


class Video:
    """Random + sequential frame access with time in seconds."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.n_frames / self.fps if self.fps else 0.0

    def frame_at(self, t: float) -> np.ndarray | None:
        rows = interlace.rows_of(self.path)
        if rows:
            idx = max(0, int(round(t * self.fps)))
            return next((f for _, f in self._repaired(idx, idx.__eq__, idx, rows)), None)
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = self.cap.read()
        return frame if ok else None

    def _repaired(self, first: int, wanted, last: int | None, rows: tuple, sparse: bool = False) -> Iterator[tuple[int, np.ndarray]]:
        """The wanted frames of a video whose picture is woven from two instants, that undone (interlace.py)."""
        near = {}
        for idx, frame in self._read(max(0, first - 1), lambda i: wanted(i - 1) or wanted(i) or wanted(i + 1),
                                     None if last is None else last + 1, sparse):
            near = {k: f for k, f in near.items() if k >= idx - 2}
            near[idx] = frame
            i = idx - 1
            if i >= first and i in near and wanted(i):
                yield i, interlace.undo(near.get(i - 1, near[i]), near[i], frame, rows)
        i = max(near, default=-1)  # the file's last frame has none after it
        if i >= first and wanted(i) and (last is None or i <= last):
            yield i, interlace.undo(near.get(i - 1, near[i]), near[i], near[i], rows)

    def _both(self, first: int, wanted, clean) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """(index, frame, the same frame unwoven where `clean`(index) asks for it), read one frame ahead."""
        rows = interlace.rows_of(self.path)
        if not rows:
            yield from ((i, f, f) for i, f in self._read(first, wanted, None))
            return
        def out(held, after):
            i, before, frame = held
            return i, frame, interlace.undo(before, frame, after, rows) if clean(i) else frame

        last, held = (-2, None), None  # the frame read before; the wanted one that waits for the frame after it
        for idx, frame in self._read(max(0, first - 1), lambda i: wanted(i) or any(wanted(j) and clean(j) for j in (i - 1, i + 1)), None):
            if held is not None:
                yield out(held, frame if idx == held[0] + 1 else held[2])
            held = (idx, last[1] if last[0] == idx - 1 else frame, frame) if wanted(idx) else None
            last = idx, frame
        if held is not None:
            yield out(held, held[2])

    def iter_both(self, t0: float, t1: float, step: int, clean) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
        """iter_frames, with each frame both as the file has it and unwoven (interlace.py). Unweaving costs more than
        decoding, so it is done only for the frames `clean` picks, by their number since t0; the others come twice as
        they are. The same picture twice for a video that is not woven."""
        t1 = min(t1, self.duration)
        first = max(0, int(round(t0 * self.fps)))
        for idx, frame, fixed in self._both(first, lambda i: i >= first and (i - first) % step == 0, lambda i: clean(i - first)):
            if idx / self.fps > t1:
                break
            yield idx / self.fps, frame, fixed

    def _sequence(self, first: int, wanted, last: int | None, sparse: bool = False) -> Iterator[tuple[int, np.ndarray]]:
        """(index, frame) of the wanted frames from `first` to `last`. sparse: they are few (_Sequence)."""
        rows = interlace.rows_of(self.path)
        return self._repaired(first, wanted, last, rows, sparse) if rows else self._read(first, wanted, last, sparse)

    def _read(self, first: int, wanted, last: int | None, sparse: bool = False) -> Iterator[tuple[int, np.ndarray]]:
        """(index, frame) of the wanted frames from `first` to `last`, as the file has them. Read by _Sequence once it has shown
        that it starts on the same frame as OpenCV, and by OpenCV from wherever that stops being possible."""
        done = first - 1
        if os.environ.get("AUTOSCOUT_VIDEO", "av") != "opencv" and wanted(first):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            ok, check = self.cap.read()
            try:
                for idx, frame in _Sequence(self.path, first, self.fps, sparse).iter(wanted, last) if ok else ():
                    if check is not None and not (idx == first and np.array_equal(frame, check)):
                        break
                    check = None
                    yield idx, frame
                    done = idx
                else:
                    if ok and check is None:
                        return
            except (ImportError, _Irregular, ValueError, TypeError, OSError):
                pass  # no PyAV, or a file it reads otherwise than OpenCV
        idx = done + 1
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        while (last is None or idx <= last) and self.cap.grab():
            if wanted(idx):
                ok, frame = self.cap.retrieve()
                if not ok:
                    break
                yield idx, frame
            idx += 1

    def iter_frames(self, t0: float = 0.0, t1: float | None = None, step: int = 1) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time_s, frame) for every `step`-th frame between t0 and t1 (decodes sequentially)."""
        t1 = self.duration if t1 is None else min(t1, self.duration)
        first = max(0, int(round(t0 * self.fps)))
        for idx, frame in self._sequence(first, lambda i: (i - first) % step == 0, None, sparse=step >= SPARSE):
            if idx / self.fps > t1:
                break
            yield idx / self.fps, frame

    def iter_at(self, times) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time, frame) for each of `times`, in order, decoding sequentially. Frames nobody asked
        for are only stepped over, which is much cheaper than reading them out."""
        want: dict[int, list[float]] = {}
        for t in sorted(times):
            want.setdefault(max(0, int(round(t * self.fps))), []).append(t)
        if not want:
            return
        for idx, frame in self._sequence(min(want), want.__contains__, max(want), sparse=(max(want) - min(want)) >= SPARSE * len(want)):
            for t in want[idx]:
                yield t, frame

    @contextmanager
    def prefetched_frames(self, t0: float = 0.0, t1: float | None = None, step: int = 1, clean=None):
        """Decode one frame ahead while the caller processes the current frame.

        Uses the same sequential decoder, pixels, timestamps and sampling as iter_frames.
        The context joins the decoder on errors or early exit, before the capture can be reused.
        Only one worker touches the capture; callers must not seek it inside this context.
        With `clean`, what iter_both yields instead.
        """
        source = self.iter_frames(t0, t1, step) if clean is None else self.iter_both(t0, self.duration if t1 is None else t1, step, clean)
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-decode") as pool:
                pending = pool.submit(next, source, None)

                def frames():
                    nonlocal pending
                    while True:
                        item = pending.result()
                        if item is None:
                            return
                        pending = pool.submit(next, source, None)
                        yield item

                stream = frames()
                try:
                    yield stream
                finally:
                    stream.close()
                    pending.cancel()
        finally:
            source.close()

    def close(self) -> None:
        self.cap.release()
