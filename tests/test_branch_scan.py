"""The 2025 branch scan in two steps: the video while robots are being labelled, their covers after."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from autoscout import pipeline
from autoscout.vision import branch_scan, camera3d

CLOCK = {"auto_end_vt": 17.0, "auto_len": 15, "teleop_end_vt": 20.0}
MODEL = pipeline.config.ROOT / "models" / "reef-branches-2025.pt"


class _Video:
    fps = 30.0

    def iter_frames(self, t0, t1, step=1):
        rng = np.random.default_rng(0)
        for i in range(int((t1 - t0) * self.fps / step)):
            yield t0 + i * step / self.fps, rng.integers(0, 255, (1080, 1920, 3), np.uint8)


def _match():
    cam = camera3d.load_event_camera("2025casj")
    spots = branch_scan.BranchPatches("x", {"clock": CLOCK, "event_key": "2025casj", "raw_tracks": {}},
                                      None, None, cam).spots
    wide = next(box for *_, v, box in spots if v == "wide")
    near = next(box for a, *_, v, box in spots if v == "cam" and a == "blue")
    tracks = {"blue0": [(t, 3.0, 4.0, True, tuple(wide)) for t in np.arange(5.0, 9.0, 0.1)]}
    aux = [[t, "blue_reef", *near, "blue", None, 0.0] for t in (10.0, 10.25, 10.5)]
    ctx = SimpleNamespace(clock=SimpleNamespace(to_dict=lambda: CLOCK), match=SimpleNamespace(event_key="2025casj", key="x"),
                          cam3d=cam, tracks=tracks, aux_boxes=aux)
    return ctx, cam


@pytest.mark.skipif(not MODEL.exists(), reason="no branch model")
def test_robots_can_be_added_after_the_video_was_read(monkeypatch):
    monkeypatch.setattr(pipeline.config, "device", lambda: "cpu")
    ctx, cam = _match()
    read = branch_scan.scan(CLOCK, "2025casj", "x", cam, _Video(), lambda f: f, MODEL)
    late = branch_scan.finish(read, ctx.tracks, ctx.aux_boxes)
    assert late == branch_scan.scan_match(ctx, _Video(), lambda f: f, MODEL)
    cover = np.array([s["cover"] for s in late["spots"]])
    t = np.array(late["times"])
    assert cover.shape == (len(late["spots"]), len(t)) and cover[:, (t > 5) & (t < 9)].max() == 1.0
    assert cover[:, (t > 11)].max() == 0.0


def test_the_scan_follows_the_coral_pass_on_the_same_decoder(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_branch_model", lambda event: MODEL)
    done = []

    def coral():
        (tmp_path / "k_coral.json").write_text(json.dumps([[1.0, 2, 3]]))
        done.append("coral")

    monkeypatch.setattr(branch_scan, "scan", lambda *a: done.append("branches") or "read")
    m, clock = SimpleNamespace(event_key="2025casj"), SimpleNamespace(to_dict=lambda: CLOCK)
    with ThreadPoolExecutor(2) as work:
        camera = work.submit(lambda: "camera")
        job = work.submit(pipeline._scan_branches, "k", m, clock, None, None, work.submit(coral), camera)
        assert job.result(timeout=10) == "read"
        assert done == ["coral", "branches"]
        # nothing to read without coral sightings, without a camera, or when it has been read before
        no_camera = work.submit(lambda: None)
        assert pipeline._scan_branches("k", m, clock, None, None, work.submit(lambda: None), no_camera) is None
        assert pipeline._scan_branches("other", m, clock, None, None, work.submit(lambda: None), camera) is None
        (tmp_path / "k_spots.json").write_text("{}")
        assert pipeline._scan_branches("k", m, clock, None, None, work.submit(lambda: None), camera) is None
    assert done == ["coral", "branches"]
