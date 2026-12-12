"""Time, memory and convergence of a single fit.

These functions run **inside the child process** that executes exactly one job (see
``worker.py``). Because each job is a fresh process, the process peak is the job's peak,
including C/C++ allocations in libsvm and BLAS that ``tracemalloc`` cannot see.

Peak RSS by operating system:
- Windows: ``psutil`` ``peak_wset`` (peak working set), bytes.
- Linux: ``resource.getrusage(RUSAGE_SELF).ru_maxrss``, **kilobytes**.
- macOS: ``ru_maxrss``, **bytes**.

Reading the numbers: ``baseline_mem_mb`` is the RSS just before ``fit`` (Python, libraries and
training data); ``peak_fit_mem_mb`` is the process peak at the end of ``fit`` (the training
cost); ``peak_mem_mb`` is the peak of the whole job, including ``predict`` on the evaluation set
(which dominates for feature maps: RFF/Nystroem transform all 50k test rows to n_test x D).
The training algorithm's own extra memory is roughly ``peak_fit_mem_mb - baseline_mem_mb``.
"""

from __future__ import annotations

import sys
import time
import warnings
from types import TracebackType

import psutil

_MB = 2**20


class Timer:
    """A ``perf_counter`` stopwatch used as a context manager.

    >>> with Timer() as t:
    ...     pass
    >>> t.elapsed >= 0
    True

    ``cpu`` is the process CPU time summed over threads; ``cpu / elapsed`` approximates the
    number of threads actually used.
    """

    def __init__(self) -> None:
        self.elapsed: float = float("nan")
        self.cpu: float = float("nan")
        self._t0 = 0.0
        self._c0 = 0.0

    def __enter__(self) -> Timer:
        self._c0 = time.process_time()
        self._t0 = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.elapsed = time.perf_counter() - self._t0
        self.cpu = time.process_time() - self._c0


def current_rss_mb() -> float:
    """Current RSS of the process, MB."""
    return psutil.Process().memory_info().rss / _MB


def peak_rss_mb() -> float:
    """Peak RSS of the process since it started, MB."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows only
    if peak is not None:
        return peak / _MB

    import resource  # not available on Windows

    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return maxrss / _MB
    return maxrss / 1024  # Linux: KB


class ConvergenceMonitor:
    """Capture sklearn ``ConvergenceWarning`` during a fit.

    The warnings are kept in ``messages`` for logging but are not printed.

    >>> with ConvergenceMonitor() as cm:
    ...     pass
    >>> cm.converged
    True
    """

    def __init__(self) -> None:
        self.messages: list[str] = []
        self._ctx: warnings.catch_warnings | None = None

    @property
    def converged(self) -> bool:
        return not self.messages

    def __enter__(self) -> ConvergenceMonitor:
        from sklearn.exceptions import ConvergenceWarning

        self._ctx = warnings.catch_warnings(record=True)
        self._records = self._ctx.__enter__()
        warnings.simplefilter("always", ConvergenceWarning)
        self._category = ConvergenceWarning
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._ctx is not None
        records = list(self._records)
        self._ctx.__exit__(exc_type, exc, tb)
        self.messages = [str(r.message) for r in records if issubclass(r.category, self._category)]
        # other (non-convergence) warnings are re-emitted as usual
        for r in records:
            if not issubclass(r.category, self._category):
                warnings.warn_explicit(r.message, r.category, r.filename, r.lineno)
