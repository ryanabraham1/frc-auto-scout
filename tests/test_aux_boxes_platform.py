"""Close-up robot boxes must not depend on which OCR the platform has."""
from types import SimpleNamespace

import numpy as np
import pytest

from autoscout import ocr, pipeline
from autoscout.vision.detect import Det


class _Video:
    width, height, fps = 200, 200, 4.0

    def iter_frames(self, t0, t1, step):
        yield 1.0, np.zeros((200, 200, 3), np.uint8)


@pytest.mark.parametrize("parallel", [False, True])
def test_boxes_are_collected_when_apple_vision_is_available(monkeypatch, parallel):
    monkeypatch.setattr(ocr, "has_vision", lambda: True)
    monkeypatch.setattr(pipeline, "_aux_detector", lambda: lambda pane, conf: [Det(10, 100, 90, 190, .9, "blue")])
    monkeypatch.setattr(pipeline, "reader", lambda: SimpleNamespace(read_many=lambda crops, teams: [{1351: .9}]))
    cal = SimpleNamespace(event_key="test", aux_views={"blue_reef": (0, 0, 200, 200)}, frame_size=(200, 200))
    timeline = SimpleNamespace(clock=None, samples=[SimpleNamespace(t=0.0), SimpleNamespace(t=5.0)])
    boxes: list = []

    reads = pipeline.collect_aux_reads(_Video(), cal, timeline, {"red": [254], "blue": [1351]}, 0.25, boxes, parallel)

    assert [b[1:6] + b[7:8] for b in boxes] == [["blue_reef", 10, 100, 90, 190, 1351]]
    assert reads == [(1.0, "blue_reef", 1351, .9)]


def test_parallel_reads_preserve_frame_order_and_propagate_errors(monkeypatch):
    class Video(_Video):
        def iter_frames(self, t0, t1, step):
            for index in range(16):
                yield index / 4, np.full((200, 200, 3), index, np.uint8)

    def read(crops, teams):
        return [{1351: float(crops[0][0][0, 0, 0]) / 16}]

    monkeypatch.setattr(pipeline, "_aux_detector", lambda: lambda pane, conf: [Det(10, 100, 90, 190, .9, "blue")])
    monkeypatch.setattr(pipeline, "reader", lambda: SimpleNamespace(read_many=read))
    cal = SimpleNamespace(event_key="test", aux_views={"blue_reef": (0, 0, 200, 200)}, frame_size=(200, 200))
    timeline = SimpleNamespace(clock=None, samples=[SimpleNamespace(t=0.0), SimpleNamespace(t=5.0)])
    args = Video(), cal, timeline, {"red": [254], "blue": [1351]}, 0.25
    sequential, parallel = [], []
    assert pipeline.collect_aux_reads(*args, sequential) == pipeline.collect_aux_reads(*args, parallel, True)
    assert sequential == parallel and len(parallel) == 16

    def fail(crops, teams):
        raise RuntimeError("failed read")

    monkeypatch.setattr(pipeline, "reader", lambda: SimpleNamespace(read_many=fail))
    with pytest.raises(RuntimeError, match="failed read"):
        pipeline.collect_aux_reads(*args, [], True)


def test_frames_handed_over_are_the_ones_it_reads_itself(monkeypatch):
    """The frame loop hands over the frames AuxReads.wants says yes to: those its own run through the video takes."""
    from autoscout.vision.aux_views import AuxViewNormalizer  # noqa: F401  (imported before it is patched around)

    class Video(_Video):
        fps, duration = 30.0, 9.0

        def iter_frames(self, t0, t1, step):
            first = int(round(t0 * self.fps))
            for idx in range(first, int(self.duration * self.fps) + 1, step):
                if idx / self.fps > min(t1, self.duration):
                    return
                yield idx / self.fps, np.full((200, 200, 3), idx % 200, np.uint8)

    monkeypatch.setattr(pipeline, "_aux_detector", lambda: lambda pane, conf: [Det(10, 100, 90, 190, .9, "blue")])
    monkeypatch.setattr(pipeline, "reader", lambda: SimpleNamespace(
        read_many=lambda crops, teams: [{1351: float(crops[0][0][0, 0, 0]) / 200}]))
    cal = SimpleNamespace(event_key="test", aux_views={"blue_reef": (0, 0, 200, 200)}, frame_size=(200, 200))
    timeline = SimpleNamespace(clock=None, samples=[SimpleNamespace(t=1.21), SimpleNamespace(t=8.47)])
    args = Video(), cal, timeline, {"red": [254], "blue": [1351]}, 0.25
    own, fed = [], []
    want = pipeline.collect_aux_reads(*args, own)
    with pipeline.AuxReads(*args, fed, True) as aux:
        for idx in range(280):
            if aux.wants(idx):
                aux.look(idx / 30.0, np.full((200, 200, 3), idx % 200, np.uint8))
        assert aux.finish() == want
    assert fed == own and len(own) > 25
