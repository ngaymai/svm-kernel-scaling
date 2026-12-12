"""Fake models for runner tests: slow in proportion to n, or failing on demand.

Child processes (spawn) import this module via ``_target_: helpers_models.<Class>``; this works
because pytest adds ``tests/integration`` to ``sys.path`` and children inherit ``sys.path``.
"""

import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class SleepClassifier(BaseEstimator, ClassifierMixin):
    """Sleep ``sleep_per_sample * n`` seconds in fit and ``predict_sleep`` seconds in predict."""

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
    """Raise in fit when n >= ``fail_from_n``."""

    def __init__(self, fail_from_n=0):
        self.fail_from_n = fail_from_n

    def fit(self, X, y):
        if len(X) >= self.fail_from_n:
            raise ValueError(f"deliberate failure at n={len(X)}")
        self.c_ = y[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)
