"""Run jobs in parallel, each in a fresh child process, with a timeout.

Why one process per job (``docs/architecture.md``, section 3):
- the measured peak memory belongs to that fit alone, including libsvm and BLAS C/C++ memory;
- a job that runs too long can be stopped (a ``fit`` cannot be stopped safely in-process);
- a job that runs out of memory does not bring down the whole run.

Two time limits, both equal to ``timeout_s``:
- **fit**: counted from when the worker reports its data is loaded (``started``);
- **predict** on the evaluation set: counted from the end of fit (``fitted``). Separate because
  SVC prediction is slow (proportional to the number of support vectors) and the main question
  is "up to which n can we train". A predict timeout still records ``t_fit_s``.
If job ``(n, seed)`` times out during **fit**, every pending job with the same seed and a larger
n is marked ``skipped``: a larger n can only be slower. A predict timeout skips nothing, so the
fit-time curve is not cut short.

BLAS thread counts per job (``OMP_NUM_THREADS``...) are set in the environment **before** the
child starts, because numpy reads them only at import time.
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
START_TIMEOUT_S = 900.0  # max time for start-up and data loading before fit


@dataclass
class Summary:
    counts: Counter = field(default_factory=Counter)
    wall_s: float = 0.0

    def __str__(self) -> str:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items())) or "no jobs"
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


def _drop_doomed(
    running: list[_Running],
    fit_timeouts: Sequence[Job],
    finish: Callable[[Job, dict[str, Any]], None],
) -> list[_Running]:
    """Stop running jobs whose seed already timed out in fit at a smaller n.

    Fit time grows with n, so such a job would only occupy a worker until its own timeout.
    It is recorded as ``skipped``, like the larger-n jobs that had not started yet.
    """
    keep: list[_Running] = []
    for r in running:
        cause = next(
            (t for t in fit_timeouts if t.seed == r.job.seed and t.n_train < r.job.n_train), None
        )
        if cause is None:
            keep.append(r)
            continue
        _kill(r.proc)
        r.conn.close()
        finish(
            r.job,
            {
                "status": "skipped",
                "error": f"stopped because n={cause.n_train} (seed {cause.seed}) timed out",
            },
        )
    return keep


def execute(
    jobs: Sequence[Job],
    make_payload: Callable[[Job], Mapping[str, Any]],
    on_result: Callable[[Job, dict[str, Any]], None],
    *,
    n_workers: int,
    timeout_s: float,
    threads_per_job: int | None = None,
) -> Summary:
    """Run ``jobs`` in the given order, at most ``n_workers`` at a time.

    ``on_result(job, result)`` is called in the main process as soon as each job ends
    (``status`` in ok, error, timeout, skipped).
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

    summary_timeouts: list[Job] = []  # fit timeouts: larger n of the same seed cannot finish

    def skip_larger(timed_out: Job) -> None:
        summary_timeouts.append(timed_out)
        keep: deque[Job] = deque()
        for j in pending:
            if j.seed == timed_out.seed and j.n_train > timed_out.n_train:
                finish(
                    j,
                    {
                        "status": "skipped",
                        "error": f"skipped because n={timed_out.n_train} (seed {j.seed}) timed out",
                    },
                )
            else:
                keep.append(j)
        pending.clear()
        pending.extend(keep)

    log.info(
        "Running %d jobs: %d workers, %d BLAS threads/job, timeout %.0f s",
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
                send.close()  # the main process only reads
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
                    pass  # the child closed its end of the pipe

                if result is not None:
                    r.proc.join(10)
                    finish(r.job, result)
                elif not r.proc.is_alive():
                    code = r.proc.exitcode
                    finish(
                        r.job,
                        {
                            "status": "error",
                            "error": f"child process exited abnormally (exit code {code}); "
                            "usually out of memory",
                        },
                    )
                elif (r.fitted_at is None and r.started_at is not None
                      and now - r.started_at > timeout_s):  # fmt: skip
                    _kill(r.proc)
                    finish(r.job, {"status": "timeout", "error": f"fit exceeded {timeout_s:.0f} s"})
                    skip_larger(r.job)
                elif r.fitted_at is not None and now - r.fitted_at > timeout_s:
                    _kill(r.proc)
                    finish(
                        r.job,
                        {
                            **r.fit_info,
                            "status": "timeout",
                            "error": f"predict exceeded {timeout_s:.0f} s",
                        },
                    )
                    # do not skip larger n: the question is up to which n fit succeeds
                elif r.started_at is None and now - r.spawned_at > START_TIMEOUT_S:
                    _kill(r.proc)
                    finish(
                        r.job,
                        {"status": "error", "error": "data loading took too long"},
                    )
                else:
                    still.append(r)
                    continue
                r.conn.close()
            running = _drop_doomed(still, summary_timeouts, finish)
    except BaseException:
        for r in running:
            _kill(r.proc)
        raise
    finally:
        summary.wall_s = time.perf_counter() - t0
    return summary
