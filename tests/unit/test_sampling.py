import numpy as np
import pytest

from svmscale.data.sampling import nested_subsample, stratified_order


@pytest.fixture
def y_pool():
    # 3 imbalanced classes: 60% / 30% / 10%
    rng = np.random.default_rng(123)
    return rng.permutation(np.repeat([0, 1, 2], [6000, 3000, 1000]))


def test_nested_for_same_seed(y_pool):
    sizes = [10, 100, 1000, 5000, len(y_pool)]
    subsets = [set(nested_subsample(y_pool, n, seed=7)) for n in sizes]
    for small, big in zip(subsets, subsets[1:], strict=False):
        assert small <= big


def test_exact_size_and_unique(y_pool):
    idx = nested_subsample(y_pool, 1234, seed=0)
    assert len(idx) == 1234
    assert len(np.unique(idx)) == 1234
    assert np.all(np.diff(idx) > 0)  # returned in increasing order


@pytest.mark.parametrize("n", [50, 333, 2000, 7777])
def test_stratified_within_rounding(y_pool, n):
    idx = nested_subsample(y_pool, n, seed=3)
    counts = np.bincount(y_pool[idx], minlength=3)
    expected = n * np.bincount(y_pool) / len(y_pool)
    assert np.all(np.abs(counts - expected) <= 2), (counts, expected)


def test_deterministic_and_seed_sensitive(y_pool):
    a = nested_subsample(y_pool, 500, seed=1)
    b = nested_subsample(y_pool, 500, seed=1)
    c = nested_subsample(y_pool, 500, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_order_is_permutation(y_pool):
    order = stratified_order(y_pool, seed=0)
    assert np.array_equal(np.sort(order), np.arange(len(y_pool)))


def test_none_and_full_size_return_all(y_pool):
    assert np.array_equal(nested_subsample(y_pool, None, seed=0), np.arange(len(y_pool)))
    assert np.array_equal(nested_subsample(y_pool, len(y_pool), seed=0), np.arange(len(y_pool)))


@pytest.mark.parametrize("n", [0, -1, 10_001])
def test_invalid_n_raises(y_pool, n):
    with pytest.raises(ValueError):
        nested_subsample(y_pool, n, seed=0)
