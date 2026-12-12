"""Chạy các job song song, mỗi job trong một tiến trình con mới, có timeout.

Vì sao một tiến trình cho mỗi job (``docs/architecture.md`` mục 3):
- bộ nhớ đỉnh đo được là của riêng lần fit đó, kể cả phần C/C++ của libsvm và BLAS;
- quá thời gian thì dừng được (không có cách an toàn để dừng ``fit`` trong cùng tiến trình);
- một job tràn bộ nhớ không làm sập cả lượt chạy.

Có hai giới hạn thời gian, cùng giá trị ``timeout_s``:
- **fit**: tính từ lúc worker báo đã nạp xong dữ liệu (``started``);
- **predict** trên tập đánh giá: tính từ lúc fit xong (``fitted``). Tách riêng vì SVC dự đoán
  chậm (tỉ lệ với số support vector) và câu hỏi chính là "huấn luyện được đến n nào". Predict
  quá giờ thì dòng kết quả vẫn có ``t_fit_s``.
Job ``(n, seed)`` **fit** quá thời gian thì mọi job chưa chạy cùng seed với n lớn hơn được đánh
dấu ``skipped``: n lớn hơn chắc chắn còn chậm hơn, không cần thử. Predict quá thời gian thì không
bỏ, để đường cong thời gian fit không bị cắt cụt.

Số luồng BLAS của mỗi job (``OMP_NUM_THREADS``...) được đặt trong biến môi trường **trước khi**
tiến trình con khởi động, vì numpy chỉ đọc chúng lúc import.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from svmscale.experiment.jobs import Job
from svmscale.utils.logging import get_logger

log = get_logger(__name__)

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
POLL_S = 0.1
START_TIMEOUT_S = 900.0  # tối đa cho việc khởi động và nạp dữ liệu trước khi fit


@dataclass
class Summary:
    counts: Counter = field(default_factory=Counter)
    wall_s: float = 0.0

    def __str__(self) -> str:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items())) or "không có job"
        return f"{parts} ({self.wall_s:.1f} s)"


@contextmanager
def thread_env(n_threads: int) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in THREAD_ENV_VARS}
    os.environ.update({k: str(n_threads) for k in THREAD_ENV_VARS})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def default_threads_per_job(n_workers: int) -> int:
    import psutil

    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    return max(1, cores // max(1, n_workers))


@dataclass
class _Running:
    job: Job
    proc: Any
    conn: Any
    spawned_at: float
    started_at: float | None = None
    fitted_at: float | None = None
    fit_info: dict[str, Any] = field(default_factory=dict)


def _kill(proc: Any) -> None:
    proc.terminate()
    proc.join(5)
    if proc.is_alive():
        proc.kill()
        proc.join(5)


def execute(
    jobs: Sequence[Job],
    make_payload: Callable[[Job], Mapping[str, Any]],
    on_result: Callable[[Job, dict[str, Any]], None],
    *,
    n_workers: int,
    timeout_s: float,
    threads_per_job: int | None = None,
) -> Summary:
    """Chạy ``jobs`` theo thứ tự đã cho, tối đa ``n_workers`` job cùng lúc.

    ``on_result(job, result)`` được gọi ở tiến trình chính, ngay khi mỗi job kết thúc
    (``status`` ∈ ok, error, timeout, skipped).
    """
    from svmscale.experiment.worker import run_job

    ctx = mp.get_context("spawn")
    threads = threads_per_job or default_threads_per_job(n_workers)
    pending: deque[Job] = deque(jobs)
    running: list[_Running] = []
    summary = Summary()
    t0 = time.perf_counter()

    def finish(job: Job, result: dict[str, Any]) -> None:
        summary.counts[result["status"]] += 1
        level = log.info if result["status"] == "ok" else log.warning
        extra = (
            f"acc={result['acc']:.4f} t_fit={result['t_fit_s']:.2f}s"
            if result["status"] == "ok"
            else (str(result.get("error", "")).strip().splitlines() or [""])[-1]
        )
        level("n=%d seed=%d %s %s", job.n_train, job.seed, result["status"], extra)
        on_result(job, result)

    def skip_larger(timed_out: Job) -> None:
        keep: deque[Job] = deque()
        for j in pending:
            if j.seed == timed_out.seed and j.n_train > timed_out.n_train:
                finish(
                    j,
                    {
                        "status": "skipped",
                        "error": f"bỏ qua vì n={timed_out.n_train} (seed {j.seed}) "
                        "đã quá thời gian",
                    },
                )
            else:
                keep.append(j)
        pending.clear()
        pending.extend(keep)

    log.info(
        "Chạy %d job: %d worker, %d luồng BLAS/job, timeout %.0f s",
        len(jobs),
        n_workers,
        threads,
        timeout_s,
    )
    try:
        while pending or running:
            while pending and len(running) < n_workers:
                job = pending.popleft()
                recv, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=run_job, args=(dict(make_payload(job)), send), daemon=True
                )
                with thread_env(threads):
                    proc.start()
                send.close()  # tiến trình chính chỉ đọc
                running.append(_Running(job, proc, recv, time.perf_counter()))

            time.sleep(POLL_S)
            now = time.perf_counter()
            still: list[_Running] = []
            for r in running:
                result: dict[str, Any] | None = None
                try:
                    while r.conn.poll():
                        kind, value = r.conn.recv()
                        if kind == "started":
                            r.started_at = time.perf_counter()
                        elif kind == "fitted":
                            r.fitted_at = time.perf_counter()
                            r.fit_info = value
                        elif kind == "result":
                            result = value
                except (EOFError, OSError):
                    pass  # tiến trình con đã đóng đầu ống

                if result is not None:
                    r.proc.join(10)
                    finish(r.job, result)
                elif not r.proc.is_alive():
                    code = r.proc.exitcode
                    finish(
                        r.job,
                        {
                            "status": "error",
                            "error": f"tiến trình con kết thúc bất thường (exit code {code}); "
                            "thường do thiếu RAM",
                        },
                    )
                elif (r.fitted_at is None and r.started_at is not None
                      and now - r.started_at > timeout_s):  # fmt: skip
                    _kill(r.proc)
                    finish(r.job, {"status": "timeout", "error": f"fit quá {timeout_s:.0f} s"})
                    skip_larger(r.job)
                elif r.fitted_at is not None and now - r.fitted_at > timeout_s:
                    _kill(r.proc)
                    finish(
                        r.job,
                        {
                            **r.fit_info,
                            "status": "timeout",
                            "error": f"predict quá {timeout_s:.0f} s",
                        },
                    )
                    # không bỏ n lớn hơn: câu hỏi chính là fit được đến n nào
                elif r.started_at is None and now - r.spawned_at > START_TIMEOUT_S:
                    _kill(r.proc)
                    finish(
                        r.job,
                        {"status": "error", "error": "quá lâu chưa nạp xong dữ liệu"},
                    )
                else:
                    still.append(r)
                    continue
                r.conn.close()
            running = still
    except BaseException:
        for r in running:
            _kill(r.proc)
        raise
    finally:
        summary.wall_s = time.perf_counter() - t0
    return summary
