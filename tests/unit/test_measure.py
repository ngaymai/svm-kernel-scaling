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
    # Mốc là RSS HIỆN TẠI trước khi cấp phát (như baseline_mem_mb của worker), không phải peak
    # trước đó: trên Linux peak lúc import thư viện có thể đã cao hơn RSS hiện tại.
    before = current_rss_mb()
    a = np.ones(size_mb * 2**20 // 8)  # ghi thật vào từng trang nhớ
    a.sum()
    del a
    after = peak_rss_mb()
    q.put((before, after, current_rss_mb()))


def test_peak_captures_freed_allocation_in_child_process():
    """Cấp phát 300 MB rồi giải phóng: peak phải tăng khoảng 300 MB dù RSS hiện tại đã giảm.

    Chạy trong tiến trình con mới (spawn), đúng như cách worker đo một job.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_allocate_and_report, args=(300, q))
    p.start()
    before, after, current = q.get(timeout=120)
    p.join(timeout=60)
    assert after - before > 250, (before, after)  # peak ≥ RSS trước + phần cấp phát
    assert current < after - 200  # đã giải phóng nhưng peak vẫn giữ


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
