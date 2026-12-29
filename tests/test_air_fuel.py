"""Balls in the air while a video is processed (vision/air_fuel.py): faults of streams. No model runs."""
import numpy as np
import pytest

from autoscout.vision import camera3d, fuel_flights as ff
from autoscout.vision.air_fuel import AirFuel, one_moment

torch = pytest.importorskip("torch")


class Middles:
    """Stands in for the network: the middle of each yellow patch, one a picture."""
    device = "cpu"

    def peaks(self, x, sure):
        q = [(n, *(p.float().mean(0) + 0.5)) for n in range(len(x)) if len(p := torch.nonzero(x[n, 1] > 128))]
        n, y, x = (torch.tensor([float(a[k]) for a in q]) for k in range(3))
        return n.long(), x, y, torch.ones(len(q))


def picture(x, y, size=(400, 640), r=9):
    im = np.full((*size, 3), 40, np.uint8)
    b, a = np.ogrid[:size[0], :size[1]]
    im[(a - x) ** 2 + (b - y) ** 2 < r * r] = (20, 220, 220)
    return im


def test_a_ball_that_moves_is_marked_and_one_that_lies_still_is_not():
    A = AirFuel(Middles())
    A.look([(k / 30, 0.0, picture(100 + 20 * k, 90)) for k in range(6)])
    A.look([(k / 30, 0.0, picture(300, 90)) for k in range(6, 12)])
    T = A.table((10, 5))
    assert T["n"].tolist() == [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert np.abs(T["marks"][:5, :2] - np.c_[10 + 100 + 20 * np.arange(1, 6), np.full(5, 95)]).max() < 1


def test_repeated_pictures_are_as_old_as_the_first_of_them():
    g = np.random.default_rng(0)
    A, shown = AirFuel(Middles()), [g.integers(0, 255, (400, 640, 3), np.uint8) for _ in range(40)]
    seq = list(range(30)) + [29, 29, 32]
    assert [round(A.see(k, shown[i]), 6) for k, i in enumerate(seq)] == [0] * 30 + [1, 2, 0]


@pytest.mark.parametrize("h", [400, 401])
def test_woven_pictures_are_taken_apart(h):
    A = AirFuel(Middles())
    woven = []
    for k in range(8):
        im, late = picture(100 + 40 * k, 90, (h, 640)), picture(120 + 40 * k, 90, (h, 640))
        im[1::2] = late[1::2]
        woven.append((k / 30, 0.0, im))
    A.look(woven)
    assert A.woven[0] > A.woven[1]
    assert np.abs(A.table()["marks"][:, 0] - (100 + 40 * np.arange(1, 8))).max() < 1  # the first moment's place, not between
    x = torch.from_numpy(picture(100, 90, (h, 640))).permute(2, 0, 1)[None]
    assert (one_moment(x)[:, :, ::2] == x[:, :, ::2]).all()


def test_flights_in_a_stream_that_repeats_pictures():
    cam, fps = camera3d.load_event_camera("2026cmptx"), 30.0
    X = np.array([[14.8, 2.3, 0.57, -3.1, 1.9, 6.6]])
    F = np.arange(20, 56)
    late = np.where(F % 4 == 1, 0.5, 0.0)  # every fourth picture shows what was half a picture earlier
    uv = cam.project(ff.fly(X, (F - late - 19.3)[None] / fps)[0][0])
    keep = (uv[:, 1] > 3) & (uv[:, 1] < 697)
    F, uv = F[keep], uv[keep]
    behind = np.zeros(120)
    behind[F] = late[keep] / fps
    table = {"t": np.arange(120) / fps, "n": np.bincount(F, minlength=120), "marks": np.c_[uv, np.ones(len(F))]}
    tracks = {f"{a}{i}": [(k / 10, 14.8, 2.3, True, None) if (a, i) == ("red", 0) else (k / 10, 8.0, 0.7 + 3 * i, True, None)
                          for k in range(40)] for a in ("red", "blue") for i in range(3)}
    got = ff.launches({**table, "behind": behind}, cam, tracks, (1920, 1080), (0, 0, 1920, 700))
    assert len(got) == 1 and got[0].arc["slot"] == "red0"
    assert abs(got[0].arc["t"] - 19.3 / fps) < 0.02 and np.hypot(*(np.array(got[0].arc["p"][:2]) - X[0, :2])) < 0.15


def test_a_camera_of_half_the_streams_pictures_has_even_steps():
    g = np.random.default_rng(0)
    for doubled in (True, False):
        A = AirFuel(Middles())
        shown = [g.integers(0, 255, (400, 640, 3), np.uint8) for _ in range(120)]
        for k in range(120):
            age = A.see(k / 60, shown[k // 2 * 2 if doubled or k == 81 else k])
            if k % 2:
                A.behind.append(age)
        assert (A.ages() > 0).sum() == (0 if doubled else 1)
