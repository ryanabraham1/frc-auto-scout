"""Reuse the CUDA launch sequence for a fixed-shape YOLO detector without changing its inputs."""
from __future__ import annotations

class DetectorReplay:
    def __init__(self):
        self.predictor = None
        self.graph = None
        self.options = None

    def predict(self, model, images, **options):
        predictor = self.predictor
        if (self.graph is None or predictor is not model.predictor or options != self.options
                or len(images) != self.inputs.shape[0]):
            self.graph = None
            self.options = options
            return model.predict(images, **options)
        import torch

        with predictor._lock, torch.inference_mode():
            inputs = predictor.preprocess(images)
            if (inputs.shape == self.inputs.shape and inputs.dtype == self.inputs.dtype
                    and inputs.device == self.inputs.device):
                self.inputs.copy_(inputs)
                self.graph.replay()
                return predictor.postprocess(self.predictions.clone(), inputs, images)
            self.graph = None
        return model.predict(images, **options)

    def prepare(self, model, images):
        """Only capture in the serial setup phase, before other threads start using CUDA."""
        import torch

        predictor = model.predictor
        backend = predictor.model
        if (self.graph is not None or getattr(backend, "format", None) != "pt" or getattr(backend, "end2end", False)
                or getattr(predictor.device, "type", None) != "cuda"
                or predictor.args.task != "detect" or predictor.args.augment or predictor.args.embed
                or predictor.args.visualize or not hasattr(predictor, "_lock")):
            return
        with predictor._lock, torch.inference_mode():
            self._capture(predictor, predictor.preprocess(images if isinstance(images, list) else [images]))

    def _capture(self, predictor, inputs):
        import torch

        try:
            stream = torch.cuda.Stream(device=inputs.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                sample = inputs.clone()
                for trial in range(3):
                    eager = predictor.inference(sample)
            torch.cuda.current_stream().wait_stream(stream)
            if not isinstance(eager, (list, tuple)) or not eager or not isinstance(eager[0], torch.Tensor):
                return
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = predictor.inference(sample)[0]
            graph.replay()
            if not torch.equal(captured, eager[0]):
                return
        except (RuntimeError, TypeError):
            return
        self.graph, self.inputs, self.predictions = graph, sample, captured
        self.predictor = predictor
