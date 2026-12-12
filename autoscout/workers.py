"""Work handed to another thread, kept in the order it was given.

Processing a match is a chain of steps that mostly wait on different things: the video decoder, the
GPU, plain Python. Run back to back, each waits for all the others. `InOrder` gives a step a thread of
its own: jobs run one at a time, first in first out, so everything a step keeps from frame to frame
(a tracker, a suppressor's counts) sees the frames in the order it always did, and the results are the
same as running the steps back to back.
"""
from __future__ import annotations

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
