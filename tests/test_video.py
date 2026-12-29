"""Prefetch must preserve frames and safely relinquish the shared capture."""
import threading

import cv2
import numpy as np
import pytest

from autoscout.video import Video
from autoscout.vision.trajectories import LaunchDetector


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "frames.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    for _ in range(30):
        writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    writer.release()
    v = Video(path)
    yield v
    v.close()


@pytest.mark.parametrize("t0,t1,step", [(0, None, 1), (.13, .8, 3), (.9, .2, 1), (0, 5, 7)])
def test_prefetch_preserves_every_pixel_and_timestamp(video, t0, t1, step):
    expected = list(video.iter_frames(t0, t1, step))
    with video.prefetched_frames(t0, t1, step) as frames:
        actual = list(frames)
    assert len(actual) == len(expected)
    for (ta, a), (tb, b) in zip(actual, expected):
        assert ta == tb
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("fail", [False, True])
def test_prefetch_joins_on_early_exit_and_consumer_error(video, fail):
    expected = video.frame_at(.4)
    try:
        with video.prefetched_frames() as frames:
            next(frames)
            if fail:
                raise ValueError("processing failed")
    except ValueError:
        assert fail
    np.testing.assert_array_equal(video.frame_at(.4), expected)


def test_prefetch_overlaps_decode_and_propagates_decoder_errors(monkeypatch, video):
    ahead = threading.Event()
    released = threading.Event()

    def source(*args):
        try:
            yield 0, np.zeros((1, 1, 3), np.uint8)
            ahead.set()
            raise RuntimeError("decode failed")
        finally:
            released.set()

    monkeypatch.setattr(video, "iter_frames", source)
    with video.prefetched_frames() as frames:
        next(frames)
        assert ahead.wait(2), "next frame should decode while consumer holds the current frame"
        with pytest.raises(RuntimeError, match="decode failed"):
            next(frames)
    assert released.is_set()


def test_blob_collection_is_identical_without_live_tracking():
    live = LaunchDetector((40, 100, 100), (80, 255, 255), (0, 0, 160, 100), lag=2)
    offline = LaunchDetector((40, 100, 100), (80, 255, 255), (0, 0, 160, 100), lag=2)
    offline.online = False
    for i in range(24):
        frame = np.zeros((100, 160, 3), np.uint8)
        cv2.circle(frame, (10 + i * 5, 60 - i), 5, (0, 255, 0), -1)
        if i == 12:  # camera cuts reset the reference mask
            live.prev = offline.prev = None
        live.step(i / 60, frame)
        offline.step(i / 60, frame)
    assert live.blobs
    assert live.blobs == offline.blobs
    assert not offline.tracks


def test_download_supports_browser_session_and_prefers_explicit_cookie_file(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from autoscout import config
    from autoscout import video as module

    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        (tmp_path / 'video.mp4').write_bytes(b'cached video')
        return SimpleNamespace(returncode=0, stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(module, 'ensure_decodable', lambda p:p)
    monkeypatch.setattr(config, 'yt_cookies', lambda:None)
    monkeypatch.setenv('YT_COOKIES_BROWSER', 'firefox:C:/Profile With Spaces')
    assert module.download('video',tmp_path).name == 'video.mp4'
    assert calls[-1][calls[-1].index('--cookies-from-browser')+1] == 'firefox:C:/Profile With Spaces'
    (tmp_path/'video.mp4').unlink()
    cookies=tmp_path/'cookies.txt'
    monkeypatch.setattr(config, 'yt_cookies', lambda:cookies)
    module.download('video',tmp_path)
    assert '--cookies-from-browser' not in calls[-1]
    assert calls[-1][calls[-1].index('--cookies')+1] == str(cookies)


def test_iter_at_gives_the_frames_a_full_read_gives(tmp_path):
    import cv2
    import numpy as np

    from autoscout.video import Video

    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for k in range(90):
        w.write(np.full((48, 64, 3), (k * 2) % 255, np.uint8))
    w.release()
    full = dict(Video(path).iter_frames())
    ts = sorted(full)
    want = [round(ts[k], 3) for k in (7, 8, 31, 80)]
    got = list(Video(path).iter_at(want))
    assert [t for t, _ in got] == want
    assert all(np.array_equal(f, full[ts[k]]) for (_, f), k in zip(got, (7, 8, 31, 80)))
    assert list(Video(path).iter_at([])) == []


@pytest.mark.parametrize("step", [4, 7, 30])
def test_few_frames_come_out_as_a_full_read_gives_them(tmp_path, monkeypatch, step):
    """Leaving the frames nobody asked for undecoded changes none of those somebody did (H.264 with B-frames)."""
    import av

    from autoscout import video as module

    path = tmp_path / "b.mp4"
    rng = np.random.default_rng(7)
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"bf": "3", "g": "40", "b-pyramid": "none"})
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        noise = rng.integers(0, 256, (96, 400, 3), dtype=np.uint8)
        for k in range(100):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(noise[:, 2 * k: 2 * k + 160].copy(), format="bgr24")))
        box.mux(stream.encode())
    full = [f for _, f in Video(path).iter_frames()]
    assert len(full) == 100

    skips, real = [], module._Sequence._pictures

    def watched(self, wanted):
        for got in real(self, wanted):
            skips.append(got[0])
            yield got

    monkeypatch.setattr(module._Sequence, "_pictures", watched)
    for t0 in (0.0, 0.5):
        first = round(t0 * 30)
        got = list(Video(path).iter_frames(t0, step=step))
        assert [round(t * 30) for t, _ in got] == list(range(first, 100, step))
        assert all(np.array_equal(f, full[round(t * 30)]) for t, f in got)
    assert 0 < len(skips) < 185  # some were in fact left out


def test_download_tries_signed_out_last(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from autoscout import config, video as module

    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "--cookies-from-browser" not in cmd:
            (tmp_path / "video.mp4").write_bytes(b"video")
        return SimpleNamespace(returncode=1, stderr="Requested format is not available")

    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(module, "ensure_decodable", lambda p: p)
    monkeypatch.setattr(config, "yt_cookies", lambda: None)
    monkeypatch.setenv("YT_COOKIES_BROWSER", "firefox:C:/Profile With Spaces")
    assert module.download("video", tmp_path).name == "video.mp4"
    assert len(calls) == 5 and "firefox:C:/Profile With Spaces" not in calls[-1]
    assert calls[-1][-1].endswith("v=video")


def test_a_start_before_the_video_does_not_shift_its_clock(video):
    early, whole = list(video.iter_frames(-0.4, 0.5)), list(video.iter_frames(0, 0.5))
    assert [t for t, _ in early] == [t for t, _ in whole]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(early, whole))
