"""A picture woven from two instants is found and taken apart; a normal one is handed out untouched."""
import cv2
import numpy as np
import pytest

from autoscout import interlace
from autoscout.video import Video

H, W = 240, 320


def scene(k: float) -> np.ndarray:
    """A textured block driving over a textured floor, at instant k."""
    rng = np.random.default_rng(0)
    im = cv2.GaussianBlur(rng.integers(60, 120, (H, W, 3)).astype(np.uint8), (0, 0), 4)
    x = int(10 + 6 * k)
    block = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (120, 90, 3)).astype(np.uint8), (0, 0), 3)
    im[60:180, x:x + 90] = cv2.normalize(block, None, 0, 255, cv2.NORM_MINMAX)
    return im


def woven(k: int) -> np.ndarray:
    im = scene(k)
    im[1::2] = scene(k + 0.5)[1::2]
    return im


@pytest.fixture(params=[True, False], ids=["woven", "plain"])
def clip(request, tmp_path):
    p = tmp_path / f"{request.param}.avi"
    out = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"FFV1"), 30, (W, H))
    assert out.isOpened()
    for k in range(30):
        out.write(woven(k) if request.param else scene(k))
    out.release()
    yield p, request.param
    interlace._woven.clear()


def test_find_and_undo(clip):
    p, is_woven = clip
    v = Video(p)
    raw = dict(enumerate(f for _, f in v.iter_frames()))
    combs = interlace.find(v, {"wide": (0, H)}, 0.1, 0.8)
    assert (combs["wide"] > interlace.COMB) == is_woven
    got = {round(t * v.fps): f for t, f in v.iter_frames(0.2, 0.7, step=5)}
    assert sorted(got) == [6, 11, 16, 21]
    for k, f in got.items():
        if not is_woven:
            assert np.array_equal(f, raw[k])
            continue
        off = lambda im: np.abs(im.astype(int) - scene(k)).mean()  # noqa: E731
        assert off(f) < 0.35 * off(raw[k])
        assert np.array_equal(f, v.frame_at(k / v.fps))  # the same frame however it is asked for
    assert len(list(v.iter_frames())) == 30  # first and last frame too
    assert [round(t * v.fps) for t, _ in v.iter_at([0, 0.5, 29 / 30])] == [0, 15, 29]
