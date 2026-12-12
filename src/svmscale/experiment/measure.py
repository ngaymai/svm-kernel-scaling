"""Đo thời gian, bộ nhớ và hội tụ của một lần fit.

Các hàm ở đây được gọi **bên trong tiến trình con** chạy đúng một job (xem ``worker.py``).
Vì mỗi job là một tiến trình mới, bộ nhớ đỉnh của tiến trình chính là bộ nhớ đỉnh của job đó,
kể cả phần cấp phát trong C/C++ của libsvm và BLAS mà ``tracemalloc`` không thấy.

Bộ nhớ đỉnh (peak RSS) theo hệ điều hành:
- Windows: ``psutil`` ``peak_wset`` (peak working set), byte.
- Linux: ``resource.getrusage(RUSAGE_SELF).ru_maxrss``, **kilobyte**.
- macOS: ``ru_maxrss``, **byte**.

Cách đọc số liệu: ``baseline_mem_mb`` là RSS ngay trước ``fit`` (đã gồm Python, thư viện và dữ
liệu train); ``peak_mem_mb`` là đỉnh của cả tiến trình. Phần do thuật toán tốn thêm xấp xỉ
``peak_mem_mb - baseline_mem_mb``.
"""

from __future__ import annotations

import sys
import time
import warnings
from types import TracebackType

import psutil

_MB = 2**20


class Timer:
    """Đồng hồ ``perf_counter`` dùng làm context manager.

    >>> with Timer() as t:
    ...     pass
    >>> t.elapsed >= 0
    True

    ``cpu`` là thời gian CPU của tiến trình (cộng mọi luồng), dùng để thấy mức song song thực tế:
    ``cpu / elapsed`` xấp xỉ số luồng đã chạy.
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
    """RSS hiện tại của tiến trình, MB."""
    return psutil.Process().memory_info().rss / _MB


def peak_rss_mb() -> float:
    """Bộ nhớ đỉnh (peak RSS) của tiến trình từ lúc khởi động đến giờ, MB."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # chỉ có trên Windows
    if peak is not None:
        return peak / _MB

    import resource  # không có trên Windows

    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return maxrss / _MB
    return maxrss / 1024  # Linux: KB


class ConvergenceMonitor:
    """Bắt ``ConvergenceWarning`` của sklearn trong lúc fit.

    Cảnh báo vẫn được giữ lại (``messages``) để ghi log, nhưng không in ra màn hình.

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
        # cảnh báo khác (không phải hội tụ) được phát lại như bình thường
        for r in records:
            if not issubclass(r.category, self._category):
                warnings.warn_explicit(r.message, r.category, r.filename, r.lineno)
