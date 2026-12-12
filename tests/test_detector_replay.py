import threading
from types import SimpleNamespace

import pytest
import torch

from autoscout.vision.replay import DetectorReplay


class Detector:
    def __init__(self, device):
        self.device = torch.device(device)
        self.model = SimpleNamespace(format="pt", end2end=False)
        self.args = SimpleNamespace(task="detect", augment=False, embed=None, visualize=False)
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def predictor(self):
        return self

    def preprocess(self, images):
        return torch.stack(images).to(self.device)

    def inference(self, inputs):
        return [inputs.square() + 2]

    def postprocess(self, predictions, inputs, images):
        return predictions.add_(1)

    def predict(self, images, **options):
        self.calls += 1
        inputs = self.preprocess(images)
        return self.postprocess(self.inference(inputs)[0], inputs, images)


def test_cpu_detector_never_attempts_capture():
    detector = Detector("cpu")
    replay = DetectorReplay()
    sample = torch.arange(16, dtype=torch.float32)
    replay.predict(detector, [sample])
    replay.prepare(detector, sample)
    assert replay.graph is None
    assert torch.equal(replay.predict(detector, [sample]), sample.square()[None] + 3)
    assert detector.calls == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a GPU")
@pytest.mark.parametrize("change", ["options", "shape", "batch", "dtype"])
def test_graph_replays_new_pixels_and_falls_back_on_change(change):
    detector = Detector("cuda")
    replay = DetectorReplay()
    sample = torch.arange(16, dtype=torch.float32)
    replay.predict(detector, [sample], conf=0.1)
    replay.prepare(detector, sample)
    assert replay.graph is not None
    results = [replay.predict(detector, [sample + offset], conf=0.1) for offset in (1, 2)]
    for index, result in enumerate(results, start=1):
        assert torch.equal(result.cpu(), (sample + index).square()[None] + 3)
    assert detector.calls == 1
    images = {"options": [sample], "shape": [sample[:5]], "batch": [sample, sample],
              "dtype": [sample.double()]}[change]
    output = replay.predict(detector, images, conf=0.2 if change == "options" else 0.1)
    assert torch.equal(output.cpu(), torch.stack(images).square() + 3)
    assert detector.calls == 2 and replay.graph is None
