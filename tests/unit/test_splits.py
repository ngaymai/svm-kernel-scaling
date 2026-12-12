import json
from pathlib import Path

import numpy as np
import pytest

from svmscale.data import datasets, splits
from svmscale.data.datasets import RawData, encode_labels
from svmscale.data.prepare import load_dataset_config, main
from svmscale.data.splits import (
    SplitMismatchError,
    SplitSpec,
    load_meta,
    load_part,
    make_split,
    split_dir,
    verify_split,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs" / "dataset"


@pytest.fixture
def toy_spec():
    return SplitSpec.from_config(load_dataset_config("toy", CONFIG_DIR))


@pytest.fixture
def toy_root(tmp_path, toy_spec):
    make_split(toy_spec, tmp_path)
    return tmp_path


# ----------------------------------------------------------------- config -> spec


def test_spec_from_toy_config(toy_spec):
    assert toy_spec.split_type == "random"
    assert toy_spec.test_size == 500
    assert toy_spec.options == {"n_samples": 3000, "n_features": 20, "n_classes": 3}


@pytest.mark.parametrize("name", ["covtype", "fashion_mnist", "toy"])
def test_every_dataset_config_is_valid(name):
    spec = SplitSpec.from_config(load_dataset_config(name, CONFIG_DIR))
    assert spec.split_type == datasets.SPLIT_TYPE[name]


def test_random_split_requires_test_size():
    with pytest.raises(ValueError, match="test_size"):
        SplitSpec.from_config(
            {"name": "toy", "split_type": "random", "split_seed": 0, "val_size": 5}
        )


def test_known_split_rejects_test_size():
    with pytest.raises(ValueError, match="standard test set"):
        SplitSpec.from_config(
            {
                "name": "fashion_mnist",
                "split_type": "known",
                "split_seed": 0,
                "val_size": 5,
                "test_size": 5,
            }
        )


def test_split_type_must_match_loader():
    with pytest.raises(ValueError, match="split_type"):
        SplitSpec.from_config(
            {"name": "covtype", "split_type": "known", "split_seed": 0, "val_size": 5}
        )


# ----------------------------------------------------------------- random split


def test_random_split_sizes_and_disjoint(toy_root):
    d = split_dir("toy", toy_root)
    idx = {p: np.load(d / f"idx_{p}.npy") for p in splits.PARTS}
    assert len(idx["test"]) == 500
    assert len(idx["val"]) == 500
    assert len(idx["pool"]) == 2000
    allidx = np.concatenate(list(idx.values()))
    assert len(np.unique(allidx)) == 3000  # no duplicates, nothing missing


def test_parts_are_stratified(toy_root):
    meta = load_meta("toy", toy_root)
    ref = np.array(meta["class_counts"]["pool"]) / meta["sizes"]["pool"]
    for p in ("val", "test"):
        frac = np.array(meta["class_counts"][p]) / meta["sizes"][p]
        assert np.allclose(frac, ref, atol=0.01)


def test_load_part_dtypes_and_mmap(toy_root):
    X, y = load_part("toy", "pool", toy_root)
    assert X.dtype == np.float32 and y.dtype == np.int64
    assert isinstance(X, np.memmap)
    X2, _ = load_part("toy", "pool", toy_root, mmap=False)
    assert not isinstance(X2, np.memmap)
    assert np.array_equal(X, X2)


def test_split_is_reproducible(tmp_path, toy_spec, toy_root):
    other = tmp_path / "other"
    make_split(toy_spec, other)
    assert load_meta("toy", other)["split_sha256"] == load_meta("toy", toy_root)["split_sha256"]


def test_second_call_is_noop(toy_spec, toy_root):
    meta_path = split_dir("toy", toy_root) / "meta.json"
    before = meta_path.stat().st_mtime_ns
    make_split(toy_spec, toy_root)
    assert meta_path.stat().st_mtime_ns == before


def test_changed_spec_is_refused_then_forced(toy_spec, toy_root):
    changed = SplitSpec(**{**toy_spec.as_dict(), "split_seed": 1})
    with pytest.raises(SplitMismatchError):
        make_split(changed, toy_root)
    make_split(changed, toy_root, force=True)
    assert load_meta("toy", toy_root)["spec"]["split_seed"] == 1


def test_verify_detects_tampering(toy_root):
    assert verify_split("toy", toy_root)
    path = split_dir("toy", toy_root) / "y_test.npy"
    y = np.load(path)
    y[0] = (y[0] + 1) % 3
    np.save(path, y)
    assert not verify_split("toy", toy_root)


def test_missing_split_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="svmscale.data.prepare"):
        load_part("toy", "pool", tmp_path)


def test_bad_part_name(toy_root):
    with pytest.raises(ValueError):
        load_part("toy", "train", toy_root)


# ----------------------------------------------------------------- known split


@pytest.fixture
def fake_known(monkeypatch):
    """A fake dataset with a standard test set, standing in for Fashion-MNIST without a download."""
    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(1000, 4)).astype(np.float32)
    y_tr = rng.integers(0, 4, size=1000)
    X_te = rng.normal(size=(200, 4)).astype(np.float32)
    y_te = rng.integers(0, 4, size=200)

    def loader(data_home, **_):
        return RawData("fake_known", "known", X_tr, y_tr, X_te, y_te)

    monkeypatch.setitem(datasets._LOADERS, "fake_known", loader)
    monkeypatch.setitem(datasets.SPLIT_TYPE, "fake_known", "known")
    return X_te, y_te


def test_known_split_keeps_official_test(tmp_path, fake_known):
    X_te, y_te = fake_known
    spec = SplitSpec("fake_known", "known", split_seed=0, val_size=100)
    make_split(spec, tmp_path)
    X, y = load_part("fake_known", "test", tmp_path)
    assert np.array_equal(X, X_te) and np.array_equal(y, y_te)
    meta = load_meta("fake_known", tmp_path)
    assert meta["sizes"] == {"pool": 900, "val": 100, "test": 200}


# ----------------------------------------------------------------- misc


def test_encode_labels_shared_mapping():
    a, b = encode_labels(np.array([5, 7, 9]), np.array([9, 5]))
    assert a.tolist() == [0, 1, 2] and b.tolist() == [2, 0]
    assert a.dtype == np.int64


def test_unknown_dataset(tmp_path):
    with pytest.raises(KeyError, match="not registered"):
        datasets.load_raw("imagenet", tmp_path)


def test_prepare_cli(tmp_path, capsys):
    code = main(
        ["--dataset", "toy", "--root", str(tmp_path), "--config-dir", str(CONFIG_DIR), "--verify"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "== toy" in out and "verify: OK" in out
    meta = json.loads((split_dir("toy", tmp_path) / "meta.json").read_text())
    assert meta["sizes"]["pool"] == 2000
