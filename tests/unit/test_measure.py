import multiprocessing as mp
import time
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from svmscale.experiment.measure import ConvergenceMonitor, Timer, current_rss_mb, peak_rss_mb


def test_timer_measures_wall_time():
    with Timer() as t:
        time.sleep(0.05)
    assert 0.04 < t.elapsed < 1.0
    assert t.cpu >= 0


def test_rss_is_positive_and_peak_not_below_current():
    assert current_rss_mb() > 1
    assert peak_rss_mb() >= current_rss_mb() * 0.99


def _allocate_and_report(size_mb: int, q) -> None:
    # Baseline is the CURRENT RSS before allocating (like the worker's baseline_mem_mb), not the
    # earlier peak: on Linux the peak reached while importing libraries can exceed current RSS.
    before = current_rss_mb()
    a = np.ones(size_mb * 2**20 // 8)  # actually touch every page
    a.sum()
    del a
    after = peak_rss_mb()
    q.put((before, after, current_rss_mb()))


def test_peak_captures_freed_allocation_in_child_process():
    """Allocate 300 MB and free it: the peak must rise by about 300 MB although RSS drops again.

    Runs in a fresh (spawned) child process, exactly as the worker measures a job.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_allocate_and_report, args=(300, q))
    p.start()
    before, after, current = q.get(timeout=120)
    p.join(timeout=60)
    assert after - before > 250, (before, after)  # peak >= previous RSS + the allocation
    assert current < after - 200  # freed, but the peak stays


def test_convergence_monitor_flags_non_converged():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    with ConvergenceMonitor() as cm:
        LogisticRegression(max_iter=1).fit(X, y)
    assert not cm.converged
    assert cm.messages

    with ConvergenceMonitor() as cm:
        LogisticRegression(max_iter=1000).fit(X, y)
    assert cm.converged


def test_convergence_monitor_reemits_other_warnings():
    with pytest.warns(UserWarning, match="khac"), ConvergenceMonitor() as cm:
        warnings.warn("canh bao khac", UserWarning, stacklevel=1)
    assert cm.converged
