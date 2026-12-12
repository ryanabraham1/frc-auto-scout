"""Exact-equivalence checks for processing optimizations."""
import bisect
import copy
import itertools
from concurrent.futures import ThreadPoolExecutor
import threading

import cv2
import numpy as np
import pytest
import torch

from autoscout import games
from autoscout.games.base import track_window
from autoscout.digits import DigitReader
from autoscout.pipeline import _launch_steps
from autoscout.vision.cuda_replay import _CudaWork, _ReplayInference, cuda_work
from autoscout.vision.trajectories import _moving_components
from autoscout.vision.bumper_ocr import _greedy_logprobs, _recognize_with_memory, _prep, _prep_many
from autoscout.vision.tracker import RobotTracker, Tracklet


def test_capture_defers_when_another_worker_is_active():
    work = _CudaWork()

    @work.shared
    def attempt():
        with work.capture() as ready:
            return ready

    @work.shared
    def concurrent():
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(attempt).result(timeout=5)
        assert not attempt()

    with work.capture() as ready:
        assert not ready
    concurrent()
    assert attempt()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graphs')
def test_replay_retains_each_scale_and_returns_independent_predictions():
    class Predictor:
        anchors = None
        strides = None

        def inference(self, image):
            if self.anchors is None or self.anchors.shape != image.shape:
                self.anchors = torch.full_like(image, image.shape[-1])
                self.strides = torch.full_like(image, 2)
            return (image + self.anchors) * self.strides, None

    predictor = Predictor()
    replay = _ReplayInference(predictor.inference, predictor)
    run = cuda_work.shared(replay)
    with torch.inference_mode():
        for width in (16, 32):
            run(torch.zeros((1, width), device='cuda'))
        assert len(replay.graphs) == 2 and all(replay.graphs.values())
        for width in (16, 32, 16, 32):
            image = torch.randn((1, width), device='cuda')
            result = run(image)
            run(torch.zeros_like(image))
            assert torch.equal(result, (image + width) * 2)
        batch = torch.zeros((2, 16), device='cuda')
        assert torch.equal(run(batch)[0], (batch + 16) * 2)


def test_digit_scores_match_scalar_after_learning():
    reader = DigitReader()
    random = np.random.default_rng(42)
    glyph = random.random((30, 20), dtype=np.float32)
    templates = reader.templates['score'] = []
    assert reader._match('score', glyph, 0.5) == (None, -1.0)
    for index in range(12):
        template = glyph if index >= 10 else random.random(glyph.shape, dtype=np.float32)
        templates.append((str(index), template, 0.5))
        for aspect in (0.5, 0.75, 0.751):
            best = None, -1.0
            for label, candidate, ratio in templates:
                if abs(ratio - aspect) > 0.25:
                    continue
                query = glyph - glyph.mean()
                centered = candidate - candidate.mean()
                norm = np.sqrt((query * query).sum() * (centered * centered).sum())
                score = float((query * centered).sum() / (norm + 1e-6))
                if score > best[1]:
                    best = label, score
            assert reader._match('score', glyph, aspect) == best


@pytest.mark.parametrize('spacing', [0, 5, 30])
def test_moving_components_match_full_lookup(spacing):
    mask = np.zeros((120, 120), np.uint8)
    if spacing:
        for top in range(0, 120, spacing):
            for left in range(0, 120, spacing):
                mask[top:top + 2, left:left + 2] = 255
        cv2.rectangle(mask, (24, 24), (36, 36), 255, 1)
    motion = mask.copy()
    motion[:10] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    seeds = np.bincount(labels[motion > 0], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    active = (seeds >= 2) & (seeds >= 0.05 * area) & (area <= 4096)
    active[0] = False
    expected = np.where(active[labels], 255, 0).astype(np.uint8)
    actual = _moving_components(mask, motion)
    if actual is None:
        assert not expected.any()
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('debug', [True, False])
def test_launch_steps_preserve_cuts_and_drain(debug):
    seen = []

    class Recorder:
        prev = None

        def step(self, timestamp, view):
            seen.append((timestamp, self.prev))
            self.prev = view

    with _launch_steps([Recorder()], debug) as submit:
        for timestamp in range(20):
            submit(timestamp, None if timestamp == 9 else timestamp)
    assert seen == [(timestamp, None if timestamp in (0, 10) else timestamp - 1)
                    for timestamp in range(20) if timestamp != 9]


@pytest.mark.parametrize('debug', [True, False])
def test_element_steps_follow_order_and_ignore_cuts(debug):
    seen = []

    class Watcher:
        def due(self, timestamp):
            return len(seen) % 2 == 0

        def step(self, timestamp, normalized):
            seen.append((timestamp, normalized))

    with _launch_steps([], debug, Watcher(), lambda frame, render: (frame, render)) as submit:
        submit(0, 0, 'first')
        submit(1, None)
        submit(2, 2, 'last')
    assert seen == [(0, ('first', True)), (2, ('last', False))]


def test_track_window_includes_duplicate_boundaries():
    track = [(timestamp, index) for index, timestamp in enumerate([0, 1, 1, 2, 3, 3, 4])]
    assert track_window(track, 1, 3) == track[1:-1]
    assert track_window(track, 1, 1) == track[1:3]
    assert not track_window(track, 4, 2)


@pytest.mark.parametrize('name', ['blue_reef', 'red_processor', 'blue_net_zone'])
def test_field_distances_match_scalar(name):
    field = games.get(2025).field
    points = np.random.default_rng(25).uniform(-1, 18, (2048, 2))
    expected = [field.dist_to_element(point, name) for point in points]
    np.testing.assert_array_equal(field.distances_to_element(points, name), expected)


def test_launch_steps_propagate_worker_error():
    class Broken:
        def step(self, timestamp, view):
            raise ValueError('mask failure')

    with pytest.raises(ValueError, match='mask failure'):
        with _launch_steps([Broken()], False) as submit:
            submit(0, object())


def legacy_swap(self, chains, max_rounds=30, max_span=45.0):
    """Original exhaustive interval search, retained as an independent oracle."""
    def cost(team, chain):
        return self._chain_cost(chain) + sum(self._unary(x, team) for x in chain)
    for _ in range(max_rounds):
        best, best_gain = None, 1e-6
        for ta, tb in itertools.combinations(self.all_teams, 2):
            A, B = chains[ta], chains[tb]
            base = cost(ta, A) + cost(tb, B)
            ts = sorted({x.t0 for x in A + B}) + [float('inf')]
            for i, T1 in enumerate(ts[:-1]):
                j = bisect.bisect_right(ts, T1 + max_span, i + 1)
                for T2 in ts[i + 1:j] + ([ts[-1]] if j < len(ts) else []):
                    na = [x for x in A if not T1 <= x.t0 < T2] + [x for x in B if T1 <= x.t0 < T2]
                    nb = [x for x in B if not T1 <= x.t0 < T2] + [x for x in A if T1 <= x.t0 < T2]
                    na.sort(key=lambda x: x.t0)
                    nb.sort(key=lambda x: x.t0)
                    if not (self._disjoint(na) and self._disjoint(nb)):
                        continue
                    gain = base - cost(ta, na) - cost(tb, nb)
                    if gain > best_gain:
                        best, best_gain = (ta, tb, na, nb), gain
        if best is None:
            break
        ta, tb, na, nb = best
        chains[ta], chains[tb] = na, nb
        for x in na:
            x.team = ta
        for x in nb:
            x.team = tb
    self.stats['identity_swaps'] = _ if best is None else max_rounds


@pytest.mark.parametrize('seed', range(16))
def test_interval_search_preserves_exhaustive_result(seed):
    rng = np.random.default_rng(seed)
    tracker = RobotTracker(None, None, {'red': [1, 2, 3], 'blue': [4, 5, 6]})
    chains = {t: [] for t in tracker.all_teams}
    for tid in range(24):
        team = int(rng.integers(1, 7))
        start = float(rng.integers(0, 12))  # shared starts and empty chains
        duration = float(rng.choice([0.1, 0.15, 0.5, 2.0]))
        tr = Tracklet(tid, team=team, obs=[(start, float(rng.uniform(0, 16)), 2., (0, 0, 1, 1), 'red'),
                                         (start + duration, float(rng.uniform(0, 16)), 2., (0, 0, 1, 1), 'red')])
        tr.reads = {int(rng.integers(1, 7)): float(rng.uniform(0, 3))}
        chains[team].append(tr)
    for ch in chains.values():
        ch.sort(key=lambda x: x.t0)
    outputs = []
    for method in (legacy_swap, RobotTracker._swap_suffixes):
        candidate = copy.deepcopy(chains)
        tracker._uc, tracker._lc = {}, {}
        method(tracker, candidate, max_rounds=3, max_span=4.)
        outputs.append(({k: [t.id for t in v] for k, v in candidate.items()}, dict(tracker.stats)))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_greedy_sums_are_bit_exact(dtype):
    gen = torch.Generator().manual_seed(42)
    logits = torch.randn(12, 9, 8, generator=gen, dtype=dtype)
    logits[0, 0, 0] = 100  # immediate EOS
    logits[1, :, 0] = -100  # no EOS
    logits[2, -1, 0] = 100  # final EOS
    logits[3, :, 0] = 100  # repeated EOS
    greedy = logits.log_softmax(-1)
    g = greedy.max(-1)
    expected = []
    for b in range(len(logits)):
        e = (g.indices[b] == 0).nonzero()
        n = int(e[0]) + 1 if len(e) else g.indices.shape[1]
        expected.append(float(g.values[b, :n].sum()))
    assert _greedy_logprobs(greedy, 0) == expected
    assert _greedy_logprobs(greedy[:, :0], 0) == [0.0] * len(greedy)


@pytest.mark.parametrize('count', [1, 8, 64, 256])
def test_batched_preprocessing_is_bit_exact(count):
    rng = np.random.default_rng(42)
    # Include narrow crops and noncontiguous views, as produced by bumper_windows.
    images = [rng.integers(0, 256, (13 + i % 30, 42 + i % 60, 3), dtype=np.uint8)[:, ::2]
              for i in range(count)]
    expected = torch.stack([_prep(c) for c in images])
    actual = _prep_many(images)
    assert actual.is_contiguous()
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


class Recognizer(torch.nn.Module):
    def __init__(self, barrier=None, fail=False):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.encoder = torch.nn.Linear(3, 4)
        self.model.encode = self.model.encoder
        self.barrier, self.fail = barrier, fail

    def forward(self, x):
        if self.barrier:
            self.barrier.wait(timeout=5)
        mem = self.model.encode(x)
        if self.fail:
            raise ValueError('failed')
        return mem.square()


def test_encoder_reused_without_changing_logits():
    model = Recognizer().eval()
    x = torch.ones(2, 3)
    calls = []
    hook = model.model.encoder.register_forward_hook(lambda *args: calls.append(1))
    expected = model(x)
    calls.clear()
    logits, mem = _recognize_with_memory(model, x)
    assert len(calls) == 1
    assert torch.equal(logits, expected)
    assert torch.equal(mem, model.model.encode(x))
    hook.remove()
    assert not model.model.encoder._forward_hooks


def test_encoder_capture_isolated_between_threads():
    model = Recognizer(threading.Barrier(2)).eval()
    inputs = [torch.zeros(2, 3), torch.ones(2, 3)]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda x: _recognize_with_memory(model, x), inputs))
    for x, (logits, mem) in zip(inputs, results):
        assert torch.equal(mem, model.model.encode(x))
        assert torch.equal(logits, mem.square())
    assert not model.model.encoder._forward_hooks


def test_encoder_hook_removed_on_error():
    model = Recognizer(fail=True)
    with pytest.raises(ValueError, match='failed'):
        _recognize_with_memory(model, torch.ones(2, 3))
    assert not model.model.encoder._forward_hooks
