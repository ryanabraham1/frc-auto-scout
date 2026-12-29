"""Pieces in the air linked into flights in a process of their own, while the match is still being read.

Linking is plain Python and numpy over some 300,000 blobs of a 2026 match. On a thread it takes turns with the
tracker and everything else that runs Python, so it holds the frames up; the last part of it, which needs every blob,
came after them. In a process of its own it costs the match nothing until its launches are asked for.

`LaunchProcess` stands where launches.StreamingExtractor does and gives what it gives: the other side is one. Should
the process fail, the launches are worked out here from the blobs, as they are without it."""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import warnings

import numpy as np

from .. import config


class LaunchProcess:
    def __init__(self, extractor, frame_rate: float):
        self.real = extractor
        self.failed = None  # why the process could not be used
        self.used = None  # as StreamingExtractor.used
        path = os.pathsep.join([str(config.ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
        try:
            self.worker = subprocess.Popen([sys.executable, "-m", "autoscout.vision.launch_process"], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": path},
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._send((extractor, frame_rate))
        except (OSError, pickle.PicklingError) as e:
            self._fail(e)

    def _send(self, what) -> None:
        pickle.dump(what, self.worker.stdin, pickle.HIGHEST_PROTOCOL)
        self.worker.stdin.flush()

    def _fail(self, why) -> None:
        self.failed = why
        warnings.warn(f"launches are linked in this process, their own failed: {why!r}", RuntimeWarning)
        self.close()

    def feed(self, rows: np.ndarray) -> None:
        """One frame's blobs, as StreamingExtractor.feed takes them."""
        if self.failed is None:
            try:
                self._send(np.asarray(rows))
            except OSError as e:
                self._fail(e)

    def finish(self, blobs: np.ndarray) -> list:
        """The launches of all the blobs: LaunchExtractor.extract's."""
        if self.failed is None:
            try:
                self._send(("finish", blobs))
                launches, self.real.stats, self.used, error = pickle.load(self.worker.stdout)
                if error is None:
                    self.close()
                    return launches
                self._fail(error)
            except (OSError, EOFError, pickle.UnpicklingError) as e:
                self._fail(e)
        return self.real.extract(blobs)

    def close(self) -> None:
        """End the process, done or not. It also ends by itself when this one does: its input closes."""
        worker, self.worker = getattr(self, "worker", None), None
        if worker is None:
            return
        worker.kill()  # it has nothing left to tell; first, so that nobody waits on its pipes
        worker.wait()
        for pipe in (worker.stdin, worker.stdout):
            try:
                pipe.close()
            except OSError:
                pass


def main() -> None:
    source, answer = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # nothing printed may get between the answers
    from .launches import StreamingExtractor

    try:
        extractor, frame_rate = pickle.load(source)
        stream, error = StreamingExtractor(extractor, frame_rate), None
        while True:
            got = pickle.load(source)
            if isinstance(got, tuple):
                break
            if error is None:
                try:
                    stream.feed(got)
                except Exception as e:
                    error = repr(e)
        launches = []
        if error is None:
            try:
                launches = stream.finish(got[1])
            except Exception as e:
                error = repr(e)
        pickle.dump((launches, extractor.stats, stream.used, error), answer, pickle.HIGHEST_PROTOCOL)
        answer.flush()
    except EOFError:  # the match ended early
        pass


if __name__ == "__main__":
    main()
