"""Mô hình giả cho test runner: chậm theo n, hoặc lỗi theo yêu cầu.

Tiến trình con (spawn) import module này theo ``_target_: helpers_models.<Class>``; được vì
pytest thêm thư mục ``tests/integration`` vào ``sys.path`` và tiến trình con kế thừa ``sys.path``.
"""

import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class SleepClassifier(BaseEstimator, ClassifierMixin):
    """Ngủ ``sleep_per_sample * n`` giây khi fit, ``predict_sleep`` giây khi predict."""

    def __init__(self, sleep_per_sample=0.0, predict_sleep=0.0, random_state=None):
        self.sleep_per_sample = sleep_per_sample
        self.predict_sleep = predict_sleep
        self.random_state = random_state

    def fit(self, X, y):
        time.sleep(self.sleep_per_sample * len(X))
        self.classes_, counts = np.unique(y, return_counts=True)
        self.majority_ = self.classes_[np.argmax(counts)]
        return self

    def predict(self, X):
        time.sleep(self.predict_sleep)
        return np.full(len(X), self.majority_)


class FailingClassifier(BaseEstimator, ClassifierMixin):
    """Ném lỗi khi fit với n >= ``fail_from_n``."""

    def __init__(self, fail_from_n=0):
        self.fail_from_n = fail_from_n

    def fit(self, X, y):
        if len(X) >= self.fail_from_n:
            raise ValueError(f"lỗi cố ý ở n={len(X)}")
        self.c_ = y[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)
