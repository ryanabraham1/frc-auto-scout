"""Exact-equivalence checks for processing optimizations."""
import bisect
import copy
import itertools
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import torch

from autoscout.vision.bumper_ocr import _greedy_logprobs, _greedy_text, _recognize_with_memory, _prep, _prep_many
from autoscout.vision.tracker import RobotTracker, Tracklet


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


def test_greedy_text_preserves_ties_and_first_eos():
    class Tokenizer:
        eos_id = 0

        @staticmethod
        def _ids2tok(ids):
            return ''.join(str(index) for index in ids)

    rows = torch.tensor([[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                         [[0, 1, 1], [1, 0, 0], [1, 0, 0]],
                         [[0, 0, 1], [0, 1, 0], [0, 0, 1]]])
    assert _greedy_text(Tokenizer(), rows) == ['', '1', '212']


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_parseq_attention_exact_across_digits_and_batches(device, monkeypatch):
    from autoscout.vision.parseq_attention import ImageAttention, image_projections

    source = torch.nn.MultiheadAttention(48, 4, batch_first=True, device=device).eval()
    optimized = ImageAttention(source)
    project = torch.nn.functional._in_projection_packed
    calls = []

    def record(*args):
        calls.append(1)
        return project(*args)

    monkeypatch.setattr(torch.nn.functional, "_in_projection_packed", record)
    with torch.no_grad():
        inputs = [torch.randn(7, length, 48, device=device) for length in (1, 1, 26)]
        images = [torch.randn(7, 32, 48, device=device) for batch in range(2)]
        expected = [source(query, image, image) for image in images for query in inputs]
        calls.clear()
        with image_projections():
            actual = [optimized(query, image, image) for image in images for query in inputs]
        assert len(calls) == 2
        for reference, result in zip(expected, actual):
            assert all(torch.equal(left, right) for left, right in zip(reference, result))
        with image_projections():
            optimized(inputs[0], images[-1], images[-1])
        assert len(calls) == 3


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


# ---- a match's frames worked on by several threads: the same results as one frame at a time ----------

def _piece_frames(n=90, seed=3):
    """Small frames with a few yellow balls flying over a grey field, and some that sit still."""
    import cv2

    rng = np.random.default_rng(seed)
    balls = [(rng.uniform(10, 200), rng.uniform(20, 100), rng.uniform(-9, 9), rng.uniform(-7, 2), int(rng.integers(0, n - 20)))
             for _ in range(14)]
    frames = []
    for k in range(n):
        f = np.full((120, 220, 3), 90, np.uint8)
        cv2.circle(f, (30, 100), 6, (0, 220, 255), -1)  # a piece on the floor: never moves
        for x, y, vx, vy, k0 in balls:
            if k0 <= k < k0 + 20:
                d = k - k0
                cv2.circle(f, (int(x + vx * d), int(y + vy * d + 0.35 * d * d)), 4, (0, 220, 255), -1)
        frames.append(f)
    return frames


def _detector(lag):
    from autoscout.vision.trajectories import LaunchDetector

    d = LaunchDetector((18, 90, 110), (38, 255, 255), (0, 0, 220, 120), lag=lag)
    d.online = False
    return d


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_parallel_blob_steps_match_one_frame_at_a_time(lag):
    from autoscout.vision.trajectories import ParallelSteps

    frames = _piece_frames()
    cuts = {17, 18, 40, 71}  # frames skipped at a camera cut: the next frame starts over
    plain, piped = _detector(lag), _detector(lag)
    fed = []
    with ThreadPoolExecutor(4) as pool:
        steps = ParallelSteps(piped, pool, ahead=5)
        steps.each = fed.append
        for k, f in enumerate(frames):
            if k in cuts:
                plain.prev = None
                steps.reset()
                continue
            plain.step(k / 30, f)
            steps.step(k / 30, f)
        steps.finish()
    assert len(plain.blobs) > 50
    assert piped.blobs == plain.blobs
    assert [type(v) for b in piped.blobs for v in b] == [type(v) for b in plain.blobs for v in b]
    # each frame's blobs were also handed on, in frame order, as the rows the saved array holds
    assert np.array_equal(np.concatenate(fed), np.array(plain.blobs, dtype=np.float32).reshape(-1, 6))
    assert all(len(set(rows[:, 0].tolist())) == 1 for rows in fed)


def test_parallel_blob_steps_refuse_a_detector_that_links_as_it_goes():
    from autoscout.vision.trajectories import LaunchDetector, ParallelSteps

    with pytest.raises(ValueError):
        ParallelSteps(LaunchDetector((18, 90, 110), (38, 255, 255), (0, 0, 220, 120)), None)


def _flight_blobs(n=40, seed=5, rate=30.0):
    """Blob rows (t, x, y, area, w, h) of balls thrown in arcs (60 px to the metre), several in the air at
    once, with stray blobs and a gap with nothing in view."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        k0, x0, y0 = int(rng.integers(0, 260)), rng.uniform(100, 800), rng.uniform(300, 420)
        vx, vy = rng.uniform(-240, 240), rng.uniform(-420, -260)
        for d in range(int(rng.integers(9, 22))):
            k = k0 + d
            if 120 <= k < 131 or rng.random() < 0.06:  # nothing seen at all for a while; a frame missed
                continue
            h = d / rate
            rows.append((k / rate, x0 + vx * h + rng.normal(0, 0.4), y0 + vy * h + 0.5 * 9.8 * 60 * h * h + rng.normal(0, 0.4),
                         150.0 + rng.normal(0, 8), 14.0, 14.0))
    for _ in range(150):  # strays, and slivers the size filter drops
        rows.append((int(rng.integers(0, 280)) / rate, rng.uniform(0, 900), rng.uniform(0, 500),
                     float(rng.choice([150.0, 12.0])), 14.0, float(rng.choice([14.0, 3.0]))))
    rows.sort(key=lambda r: r[0])
    return np.array(rows, dtype=np.float32)


def _launch_dump(launches):
    return [(l.to_dict(), l.pts) for l in launches]


@pytest.mark.parametrize("rate, used", [(30.0, True), (12.0, False)])
def test_launches_linked_frame_by_frame_are_extract_s(rate, used):
    """Linking while the frames come in gives extract()'s launches; a wrong guess of the frame rate is
    noticed at the end and the match is linked again the plain way."""
    from autoscout.vision.launches import LaunchExtractor, StreamingExtractor

    B = _flight_blobs()
    plain = LaunchExtractor((0, 0, 900, 500))
    want = plain.extract(B)
    assert want  # there are flights to compare
    ex = LaunchExtractor((0, 0, 900, 500))
    stream = StreamingExtractor(ex, rate)
    for t in np.unique(B[:, 0]):
        stream.feed(B[B[:, 0] == t])
    got = stream.finish(B)
    assert stream.used is used
    assert _launch_dump(got) == _launch_dump(want)
    assert ex.stats == plain.stats and (ex.max_miss, ex.min_dur) == (plain.max_miss, plain.min_dur)


def test_launches_fed_out_of_order_fall_back_to_extract():
    from autoscout.vision.launches import LaunchExtractor, StreamingExtractor

    B = _flight_blobs()
    want = LaunchExtractor((0, 0, 900, 500)).extract(B)
    stream = StreamingExtractor(LaunchExtractor((0, 0, 900, 500)), 30.0)
    times = np.unique(B[:, 0])
    for t in list(times[:40]) + [times[10]] + list(times[40:]):
        stream.feed(B[B[:, 0] == t])
    assert _launch_dump(stream.finish(B)) == _launch_dump(want) and stream.used is False


def test_in_order_runs_jobs_first_in_first_out_and_holds_the_caller_back():
    import time

    from autoscout.workers import InOrder

    line = InOrder("test", ahead=2)
    seen, gate = [], threading.Event()
    line(lambda: (gate.wait(5), seen.append(0)))
    line(seen.append, 1)
    late = threading.Thread(target=lambda: line(seen.append, 2))  # a third job: no room until one ends
    late.start()
    time.sleep(0.05)
    assert late.is_alive() and seen == []
    gate.set()
    late.join(5)
    line.wait()
    assert seen == [0, 1, 2]
    line.close()


def test_in_order_raises_a_job_s_error_in_the_caller():
    from autoscout.workers import InOrder

    line = InOrder("test")
    line(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        line.wait()
    line(lambda: 1 / 0).exception()  # wait for it to fail
    with pytest.raises(ZeroDivisionError):
        line(print)  # the next job handed in reports it
    line.close()


def test_codec_read_from_the_file_without_starting_ffprobe(tmp_path, monkeypatch):
    import cv2

    from autoscout import video

    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    monkeypatch.setattr(video.subprocess, "run", lambda *a, **k: pytest.fail("ffprobe started"))
    assert video._codec(path) == "mpeg4"


def test_codec_asks_ffprobe_about_a_file_opencv_cannot_name(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from autoscout import video

    path = tmp_path / "v.webm"
    path.write_bytes(b"not a video")
    monkeypatch.setattr(video.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="av1\n"))
    assert video._codec(path) == "av1"


@pytest.mark.parametrize("end", ["finished", "killed", "extractor fails"])
def test_launches_linked_in_their_own_process_are_extract_s(end, recwarn):
    """The other process gives extract()'s launches, stats and all; when it dies the launches are made here."""
    from autoscout.vision.launch_process import LaunchProcess
    from autoscout.vision.launches import LaunchExtractor

    B = _flight_blobs()
    plain = LaunchExtractor((0, 0, 900, 500))
    want = plain.extract(B)
    ex = LaunchExtractor((0, 0, 900, 500))
    line = LaunchProcess(ex, 30.0)
    worker = line.worker
    for n, t in enumerate(np.unique(B[:, 0])):
        if n == 30 and end == "killed":
            worker.kill()
            worker.wait()
        if n == 30 and end == "extractor fails":
            line.feed(np.array("not blobs"))
        line.feed(B[B[:, 0] == t])
    assert _launch_dump(line.finish(B)) == _launch_dump(want)
    assert ex.stats == plain.stats
    assert (line.failed is None) is (end == "finished") and line.used is (True if end == "finished" else None)
    assert worker.poll() is not None  # no process is left behind
    line.close()  # twice does no harm


def test_ahead_gives_everything_in_order_and_its_errors_where_they_were_due():
    from autoscout.workers import ahead

    assert list(ahead(range(50))) == list(range(50)) == list(ahead(iter(range(50)), room=2))

    def some():
        yield 1
        raise ValueError("no more")

    got = ahead(some())
    assert next(got) == 1
    with pytest.raises(ValueError, match="no more"):
        next(got)


def test_ahead_stops_its_thread_when_the_reader_stops():
    from autoscout.workers import ahead

    closed = threading.Event()

    def endless():
        try:
            yield from itertools.count()
        finally:
            closed.set()

    got = ahead(endless(), room=2)
    assert [next(got), next(got)] == [0, 1]
    got.close()
    assert closed.is_set() and not [t for t in threading.enumerate() if t.name == "ahead"]
