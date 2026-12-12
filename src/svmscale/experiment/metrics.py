"""Quality metrics and fitted-model statistics.

- ``classification_metrics``: accuracy, macro-F1, balanced accuracy (Covertype is imbalanced,
  so accuracy alone is not enough).
- ``model_stats``: size and structure of the fitted model, used for figure F7 and to explain
  prediction cost (#SV of an SVC versus D of RFF).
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
    """Learned parameters of the final classifier. ``None`` when not applicable (kernel SVC)."""
    if hasattr(est, "coefs_"):  # MLP
        return int(sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_))
    if hasattr(est, "support_vectors_"):  # SVC: the model is its support vectors, see n_sv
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
    return int(np.max(n_iter))  # LogisticRegression returns an array; SVC one value per class pair


def _d_or_m(model: Any) -> int | None:
    """Approximate feature dimension: D for RFF, m for Nystroem (``n_components``)."""
    for step in _steps(model)[:-1]:
        n = getattr(step, "n_components", None)
        if isinstance(n, (int, np.integer)):
            return int(n)
    return None


def model_bytes(model: Any) -> int:
    """Pickled model size in bytes: roughly what it takes to store and deploy the model."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def model_stats(model: Any) -> dict[str, int | None]:
    """Statistics of a fitted model (an estimator or a ``Pipeline``)."""
    est = _final_estimator(model)
    n_support = getattr(est, "n_support_", None)
    return {
        "n_sv": None if n_support is None else int(np.sum(n_support)),
        "n_params": _n_learned_params(est),
        "n_iter": _n_iter(est),
        "D_or_m": _d_or_m(model),
        "model_bytes": model_bytes(model),
    }
