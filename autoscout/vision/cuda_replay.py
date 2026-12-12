"""Coordinate CUDA graph capture between the close-up and wide-shot workers."""
from contextlib import contextmanager
from functools import wraps
import logging
import os
from threading import RLock, local
from weakref import WeakMethod


class _CudaWork:
    def __init__(self):
        self.lock = RLock()
        self.worker = local()
        self.active = 0

    def shared(self, function):
        @wraps(function)
        def run(*args, **kwargs):
            with self.lock:
                self.worker.depth = getattr(self.worker, 'depth', 0) + 1
                self.active += 1
            try:
                return function(*args, **kwargs)
            finally:
                with self.lock:
                    self.worker.depth -= 1
                    self.active -= 1
        return run

    @contextmanager
    def capture(self):
        """Defer capture rather than waiting on another predictor's lock."""
        with self.lock:
            yield self.active == 1 and getattr(self.worker, 'depth', 0) == 1


cuda_work = _CudaWork()


class _ReplayInference:
    """Replay only fixed-shape YOLO forwards. NMS still runs on each new prediction."""

    def __init__(self, inference, head):
        self.method = WeakMethod(inference)
        self.head = head
        self.graphs = {}

    def __call__(self, image, *args, **kwargs):
        import torch

        inference = self.method()
        if args or kwargs or not image.is_cuda or image.shape[0] != 1:
            return inference(image, *args, **kwargs)
        key = image.device, image.dtype, image.shape, image.stride()
        if key not in self.graphs:
            if len(self.graphs) >= 2:
                return inference(image)
            expected = inference(image)
            prediction = expected[0] if isinstance(expected, (tuple, list)) else expected
            if not isinstance(prediction, torch.Tensor):
                return expected
            with cuda_work.capture() as ready, torch.cuda.device(image.device):
                if not ready:
                    return expected
                self.graphs[key] = None
                try:
                    source = image.clone()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        inference(source)
                        anchors = self.head.anchors, self.head.strides
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(capture_error_mode='thread_local')
                        try:
                            result = inference(source)
                            output = result[0] if isinstance(result, (tuple, list)) else result
                        finally:
                            graph.capture_end()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph.replay()
                    if torch.equal(output, prediction):
                        self.graphs[key] = graph, source, output, anchors
                except RuntimeError as error:
                    logging.getLogger(__name__).debug('CUDA replay unavailable: %s', error)
            return expected
        entry = self.graphs[key]
        if entry is None:
            return inference(image)
        graph, source, output, _anchors = entry
        source.copy_(image)
        graph.replay()
        return output.clone()


def enable_replay(model):
    predictor = getattr(model, 'predictor', None)
    if (predictor is None or isinstance(predictor.inference, _ReplayInference)
            or model.task != 'detect' or os.getenv('AUTOSCOUT_CUDA_GRAPHS') != '1'):
        return
    from ultralytics.nn.modules import Detect

    layers = getattr(getattr(predictor.model, 'model', None), 'model', None)
    if layers is not None and type(layers[-1]) is Detect:
        predictor.inference = _ReplayInference(predictor.inference, layers[-1])
