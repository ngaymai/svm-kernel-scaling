"""Chỉ số chất lượng và thống kê mô hình sau khi fit.

- ``classification_metrics``: accuracy, macro-F1, balanced accuracy (Covertype mất cân bằng lớp
  nên accuracy một mình không đủ, playbook §3).
- ``model_stats``: kích thước và cấu trúc của mô hình đã học, dùng cho biểu đồ F7 và để giải
  thích chi phí dự đoán (#SV của SVC so với D của RFF).
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _final_estimator(model: Any) -> Any:
    return model.steps[-1][1] if hasattr(model, "steps") else model


def _steps(model: Any) -> list[Any]:
    return [s for _, s in model.steps] if hasattr(model, "steps") else [model]


def _n_learned_params(est: Any) -> int | None:
    """Số tham số học được của bộ phân loại cuối. ``None`` nếu không áp dụng (ví dụ SVC kernel)."""
    if hasattr(est, "coefs_"):  # MLP
        return int(sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_))
    if hasattr(est, "support_vectors_"):  # SVC: mô hình là tập support vector, xem n_sv
        return None
    coef = getattr(est, "coef_", None)
    if coef is not None:
        intercept = np.atleast_1d(getattr(est, "intercept_", np.zeros(0)))
        return int(np.asarray(coef).size + intercept.size)
    return None


def _n_iter(est: Any) -> int | None:
    n_iter = getattr(est, "n_iter_", None)
    if n_iter is None:
        return None
    return int(np.max(n_iter))  # LogisticRegression trả mảng, SVC trả mảng theo cặp lớp


def _d_or_m(model: Any) -> int | None:
    """Số chiều đặc trưng xấp xỉ: D của RFF, m của Nyström (tham số ``n_components``)."""
    for step in _steps(model)[:-1]:
        n = getattr(step, "n_components", None)
        if isinstance(n, (int, np.integer)):
            return int(n)
    return None


def model_bytes(model: Any) -> int:
    """Kích thước mô hình khi pickle (byte): xấp xỉ bộ nhớ cần để lưu và triển khai."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def model_stats(model: Any) -> dict[str, int | None]:
    """Thống kê của mô hình (một estimator hoặc một ``Pipeline``) đã fit."""
    est = _final_estimator(model)
    n_support = getattr(est, "n_support_", None)
    return {
        "n_sv": None if n_support is None else int(np.sum(n_support)),
        "n_params": _n_learned_params(est),
        "n_iter": _n_iter(est),
        "D_or_m": _d_or_m(model),
        "model_bytes": model_bytes(model),
    }
