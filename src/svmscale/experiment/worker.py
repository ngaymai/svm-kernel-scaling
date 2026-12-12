"""Code chạy BÊN TRONG tiến trình con: một tiến trình, một job.

Giao tiếp với executor qua một đầu ``Connection`` (``multiprocessing.Pipe``), theo thứ tự:

1. ``("started", None)``: đã nạp xong dữ liệu, bắt đầu fit. Đồng hồ timeout của fit tính từ
   đây, nên thời gian khởi động tiến trình và import thư viện không bị tính.
2. ``("fitted", {t_fit_s, t_fit_cpu_s, ...})``: fit xong, bắt đầu predict. Đồng hồ timeout của
   predict tính từ đây. Nếu predict quá giờ, executor vẫn ghi được thời gian fit.
3. ``("result", dict)``: kết quả; ``status`` là ``ok`` hoặc ``error``.

Hàm không bao giờ ném lỗi ra ngoài: mọi lỗi thành ``status=error`` kèm thông điệp rút gọn.
Payload là dict thường (pickle được với ``spawn`` trên Windows); worker tự nạp dữ liệu từ đĩa.

Payload gồm: ``dataset``, ``data_root``, ``split_part``, ``n_train``, ``seed``,
``preprocess_steps``, ``model_steps``, ``preds_path`` (``None`` thì không lưu dự đoán).
"""

from __future__ import annotations

import traceback
from typing import Any

MAX_ERROR_CHARS = 1500


def _short_traceback(exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return text if len(text) <= MAX_ERROR_CHARS else "...\n" + text[-MAX_ERROR_CHARS:]


def _run(payload: dict[str, Any], conn: Any) -> dict[str, Any]:
    import numpy as np

    from svmscale.data.sampling import nested_subsample
    from svmscale.data.splits import load_part
    from svmscale.experiment.measure import (
        ConvergenceMonitor,
        Timer,
        current_rss_mb,
        peak_rss_mb,
    )
    from svmscale.experiment.metrics import classification_metrics, model_stats
    from svmscale.models.builder import build_pipeline
    from svmscale.tracking.results import save_predictions

    X_pool, y_pool = load_part(payload["dataset"], "pool", payload["data_root"], mmap=True)
    idx = nested_subsample(np.asarray(y_pool), payload["n_train"], payload["seed"])
    X_train = np.asarray(X_pool[idx])
    y_train = np.asarray(y_pool[idx])
    X_eval, y_eval = load_part(
        payload["dataset"], payload["split_part"], payload["data_root"], mmap=False
    )
    del X_pool, y_pool

    model = build_pipeline(payload["preprocess_steps"], payload["model_steps"], payload["seed"])
    baseline = current_rss_mb()
    conn.send(("started", None))

    with ConvergenceMonitor() as conv, Timer() as t_fit:
        model.fit(X_train, y_train)
    fit_info = {
        "t_fit_s": t_fit.elapsed,
        "t_fit_cpu_s": t_fit.cpu,
        "baseline_mem_mb": baseline,
        "peak_mem_mb": peak_rss_mb(),
        "converged": conv.converged,
    }
    conn.send(("fitted", fit_info))
    with Timer() as t_pred:
        y_pred = model.predict(X_eval)

    result: dict[str, Any] = {
        "status": "ok",
        **fit_info,
        "t_pred_s": t_pred.elapsed,
        "peak_mem_mb": peak_rss_mb(),
        **classification_metrics(y_eval, y_pred),
        **model_stats(model),
    }
    if payload.get("preds_path"):
        save_predictions(payload["preds_path"], y_pred)
    return result


def run_job(payload: dict[str, Any], conn: Any) -> None:
    """Điểm vào của tiến trình con."""
    try:
        result = _run(payload, conn)
    except MemoryError as e:
        result = {"status": "error", "error": f"MemoryError: {e}"}
    except BaseException as e:  # noqa: BLE001 - mọi lỗi đều phải về được executor
        result = {"status": "error", "error": _short_traceback(e)}
    try:
        conn.send(("result", result))
    finally:
        conn.close()
