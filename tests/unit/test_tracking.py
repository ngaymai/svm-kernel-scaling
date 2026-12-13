import json

import numpy as np
import pytest

from svmscale.tracking.env import git_info, save_snapshot, snapshot
from svmscale.tracking.results import (
    SCHEMA,
    ResultStore,
    SchemaMismatchError,
    preds_path,
    result_path,
    save_predictions,
)


@pytest.fixture
def store(tmp_path):
    return ResultStore(result_path(tmp_path, "scaling", "toy", "logreg"))


def test_path_layout(tmp_path):
    p = result_path(tmp_path, "scaling", "covtype", "rbf_svm")
    assert p == tmp_path / "scaling" / "covtype" / "rbf_svm.csv"


def test_append_writes_header_once_and_formats(store):
    store.append({"key": "a", "status": "ok", "acc": np.float64(0.9), "converged": True})
    store.append({"key": "b", "status": "error", "acc": float("nan"), "n_train": np.int64(5)})
    lines = store.path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == SCHEMA
    assert len(lines) == 3
    rows = store.rows()
    assert rows[0]["acc"] == "0.9" and rows[0]["converged"] == "true"
    assert rows[1]["acc"] == "" and rows[1]["n_train"] == "5"


def test_done_keys_excludes_errors(store):
    for key, status in [("a", "ok"), ("b", "timeout"), ("c", "error"), ("d", "skipped")]:
        store.append({"key": key, "status": status})
    assert store.done_keys() == {"a", "b", "d"}


def test_retry_timeouts_reopens_timed_out_and_skipped_jobs(store):
    for key, status in [("a", "ok"), ("b", "timeout"), ("c", "skipped"), ("d", "error")]:
        store.append({"key": key, "status": status})
    store.append({"key": "e", "status": "timeout"})
    store.append({"key": "e", "status": "ok"})  # retried with a larger limit: now finished
    assert store.done_keys(retry_timeouts=True) == {"a", "e"}
    assert store.done_keys() == {"a", "b", "c", "e"}


def test_unknown_column_and_missing_required(store):
    with pytest.raises(KeyError, match="khong_co"):
        store.append({"key": "a", "status": "ok", "khong_co": 1})
    with pytest.raises(ValueError, match="status"):
        store.append({"key": "a"})


def test_reopen_reads_existing_rows(store):
    store.append({"key": "a", "status": "ok", "host": "may-a"})
    again = ResultStore(store.path)
    assert again.done_keys() == {"a"}
    assert again.hosts() == {"may-a"}


def test_old_file_missing_trailing_columns_is_upgraded(tmp_path):
    """A file written before a column was appended to SCHEMA keeps its rows and gains the column."""
    old = SCHEMA[:-1]
    row = ["a" if c == "key" else "ok" if c == "status" else "" for c in old]
    path = tmp_path / "old.csv"
    path.write_text(",".join(old) + "\n" + ",".join(row) + "\n", encoding="utf-8")

    store = ResultStore(path)
    assert store._read_header() == SCHEMA
    assert store.done_keys() == {"a"}
    assert store.rows()[0][SCHEMA[-1]] == ""
    store.append({"key": "b", "status": "ok", SCHEMA[-1]: 1.5})
    assert store.rows()[1][SCHEMA[-1]] == "1.5"


def test_schema_mismatch_is_refused(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("key,status,acc\na,ok,0.5\n", encoding="utf-8")
    with pytest.raises(SchemaMismatchError, match="missing"):
        ResultStore(path)


def test_values_with_commas_and_newlines_roundtrip(store):
    msg = "ValueError: a, b\nline 2"
    store.append({"key": "a", "status": "error", "error": msg})
    assert store.rows()[0]["error"] == msg


def test_save_predictions(tmp_path):
    p = preds_path(tmp_path, "scaling", "toy", "logreg", "abcdef0123456789", 1000, 2)
    save_predictions(p, np.array([0, 1, 2]))
    assert p.name == "logreg_abcdef0123_n1000_s2.npy"
    assert np.load(p).tolist() == [0, 1, 2]


def test_snapshot_contents():
    snap = snapshot(host_label="may-test")
    assert snap["host"] == "may-test"
    assert snap["ram_gb"] > 0
    assert snap["packages"]["scikit-learn"]
    assert isinstance(snap["blas"], list)
    json.dumps(snap)  # must be JSON-serialisable


def test_snapshot_file_is_reused(tmp_path):
    snap = snapshot(host_label="may-test")
    p1 = save_snapshot(snap, tmp_path)
    p2 = save_snapshot({**snap, "captured_utc": "khac"}, tmp_path)
    assert p1 == p2
    assert len(list(tmp_path.iterdir())) == 1


def test_git_info_outside_repo(tmp_path):
    assert git_info(tmp_path) == {"commit": None, "dirty": None}
