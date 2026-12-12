import hashlib
from pathlib import Path

import numpy as np
import pytest

from svmscale.utils.hashing import canonical_json, file_sha256, paths_hash, stable_hash


def test_key_order_does_not_change_hash():
    a = {"model": {"C": 1.0, "gamma": 0.5}, "n": 1000}
    b = {"n": 1000, "model": {"gamma": 0.5, "C": 1.0}}
    assert stable_hash(a) == stable_hash(b)


def test_different_values_give_different_hash():
    assert stable_hash({"C": 1.0}) != stable_hash({"C": 2.0})


def test_numpy_and_python_scalars_hash_equal():
    assert stable_hash({"n": np.int64(5), "g": np.float32(0.5)}) == stable_hash({"n": 5, "g": 0.5})


def test_path_and_set_are_supported():
    s = canonical_json({"p": Path("a/b"), "s": {3, 1, 2}})
    assert s == '{"p":"a/b","s":[1,2,3]}'


def test_unsupported_type_raises():
    with pytest.raises(TypeError):
        stable_hash({"x": object()})


def test_length_bounds():
    assert len(stable_hash({"a": 1}, length=8)) == 8
    with pytest.raises(ValueError):
        stable_hash({"a": 1}, length=0)


def test_file_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    payload = b"abc" * 1_000_000
    f.write_bytes(payload)
    assert file_sha256(f) == hashlib.sha256(payload).hexdigest()


def test_paths_hash_is_order_independent_and_content_sensitive(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("1")
    b.write_text("2")
    h1 = paths_hash([a, b], root=tmp_path)
    assert h1 == paths_hash([b, a], root=tmp_path)

    b.write_text("3")
    assert paths_hash([a, b], root=tmp_path) != h1


def test_paths_hash_empty_is_stable():
    assert paths_hash([]) == paths_hash([])
