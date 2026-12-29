"""Work handed to another thread, kept in the order it was given.

Processing a match is a chain of steps that mostly wait on different things: the video decoder, the
GPU, plain Python. Run back to back, each waits for all the others. `InOrder` gives a step a thread of
its own: jobs run one at a time, first in first out, so everything a step keeps from frame to frame
(a tracker, a suppressor's counts) sees the frames in the order it always did, and the results are the
same as running the steps back to back.
"""
from __future__ import annotations

import queue
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor


class InOrder:
    """Runs jobs one at a time, in the order given, on a thread of its own.

    At most `ahead` jobs wait: the caller blocks past that, so a slow step holds the fast ones before
    it back instead of letting frames pile up in memory. A job that raised raises again in the caller,
    at the next job handed in or at `wait`."""

    def __init__(self, name: str, ahead: int = 8):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix=name)
        self.room = threading.BoundedSemaphore(ahead)
        self.jobs: deque[Future] = deque()

    def __call__(self, fn, *args, **kwargs) -> Future:
        self.check()
        self.room.acquire()

        def run():
            try:
                return fn(*args, **kwargs)
            finally:
                self.room.release()

        try:
            job = self.pool.submit(run)
        except BaseException:
            self.room.release()
            raise
        self.jobs.append(job)
        return job

    def check(self) -> None:
        """Raise what a finished job raised; forget the jobs that finished well."""
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft().result()

    def wait(self) -> None:
        """Until every job handed in has run."""
        while self.jobs:
            self.jobs.popleft().result()

    def close(self) -> None:
        """Stop without running what has not started (after an error, or when all is done)."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.jobs.clear()


def ahead(items, room: int = 0):
    """`items` in order, worked out on a thread of their own as fast as they come, `room` of them waiting at most
    (0: any number). An error in them is raised where the item was due; stopping early stops them too."""
    ready: queue.Queue = queue.Queue(room)
    stop, end = threading.Event(), object()

    def hand(what) -> bool:
        while not stop.is_set():
            try:
                ready.put(what, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def run():
        try:
            for item in items:
                if not hand((item, None)):
                    return
            hand((end, None))
        except BaseException as e:
            hand((end, e))
        finally:
            if hasattr(items, "close"):
                items.close()

    worker = threading.Thread(target=run, name="ahead", daemon=True)
    worker.start()
    try:
        while True:
            item, error = ready.get()
            if error is not None:
                raise error
            if item is end:
                return
            yield item
    finally:
        stop.set()
        worker.join()


class InBatches:
    """Runs `fn(items) -> results` on `size` items at a time, in the order given, on a thread of its own.

    A model looks at eight pictures at once in far less time than at eight one after another. Batches are
    always filled in order (never "whatever is waiting"), so a run groups the same frames the same way
    every time and gives the same numbers. Each item gets its own future. `flush` runs what is left over:
    a caller that waits for an item of an unfilled batch without it waits for ever."""

    def __init__(self, name: str, fn, size: int = 8):
        self.fn, self.size = fn, max(1, size)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix=name)
        self.room = threading.BoundedSemaphore(2)  # batches handed over and not finished
        self.items: list = []
        self.open: set[Future] = set()
        self.lock = threading.Lock()

    def __call__(self, item) -> Future:
        f = Future()
        with self.lock:
            self.open.add(f)
        self.items.append((item, f))
        if len(self.items) == self.size:
            self.flush()
        return f

    def flush(self) -> None:
        if not self.items:
            return
        batch, self.items = self.items, []
        self.room.acquire()
        try:
            self.pool.submit(self._run, batch)
        except BaseException:
            self.room.release()
            raise

    def _run(self, batch) -> None:
        try:
            results = list(self.fn([item for item, _ in batch]))
            if len(results) != len(batch):
                raise RuntimeError(f"{len(results)} results for a batch of {len(batch)}")
            for (_, f), r in zip(batch, results):
                f.set_result(r)
        except BaseException as e:  # raised again wherever an item's result is asked for
            for _, f in batch:
                if not f.done():
                    f.set_exception(e)
        finally:
            with self.lock:
                self.open.difference_update(f for _, f in batch)
            self.room.release()

    def close(self) -> None:
        """Stop without running what has not started; whoever waits for one of those is told so."""
        self.items = []
        self.pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            left, self.open = self.open, set()
        for f in left:
            f.cancel()
