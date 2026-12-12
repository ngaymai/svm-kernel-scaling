"""Training subsets by (n, seed): stratified and nested.

Guarantees:
1. **Nested:** for the same ``seed``, if ``n1 < n2`` the subset of size ``n1`` is contained in
   the subset of size ``n2``. Differences between n values therefore come from more data, not
   from drawing a different random sample.
2. **Stratified:** class proportions in the subset match the pool (off by less than one sample
   per class due to rounding).
3. **Deterministic:** the same ``(y_pool, n, seed)`` gives the same result on every machine.

Method: shuffle each class separately; the sample at rank r in class c (which has m_c samples)
gets the relative position (r + u) / m_c with u ~ U(0, 1). Sort the whole pool by relative
position and take the first n. Every prefix of this order is close to stratified, and a shorter
prefix is always inside a longer one, so all three properties hold.
"""

from __future__ import annotations

import numpy as np


def stratified_order(y_pool: np.ndarray, seed: int) -> np.ndarray:
    """An ordering (permutation of pool indices) whose every prefix is nearly stratified."""
    y_pool = np.asarray(y_pool)
    rng = np.random.default_rng(seed)
    position = np.empty(len(y_pool), dtype=np.float64)
    for c in np.unique(y_pool):
        idx = np.flatnonzero(y_pool == c)
        perm = rng.permutation(idx)
        m = len(perm)
        position[perm] = (np.arange(m) + rng.random(m)) / m
    # stable sort: (very rare) ties are broken by index, still deterministic
    return np.argsort(position, kind="stable")


def nested_subsample(y_pool: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Sorted indices of the size-``n`` subset of the pool.

    ``n=None`` means the whole pool.
    """
    size = len(y_pool)
    if n is None:
        return np.arange(size)
    if not 1 <= n <= size:
        raise ValueError(f"n must be in [1, {size}] (pool size), got {n}")
    order = stratified_order(y_pool, seed)
    return np.sort(order[:n])
