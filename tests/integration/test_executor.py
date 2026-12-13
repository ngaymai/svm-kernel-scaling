"""Real child processes on toy data: results, timeouts, errors, skipping larger n."""

from pathlib import Path

import numpy as np
import pytest

from svmscale.config import config_dir
from svmscale.data.prepare import load_dataset_config
from svmscale.data.splits import SplitSpec, make_split
from svmscale.experiment.executor import execute
from svmscale.experiment.jobs import Job, plan

pytestmark = pytest.mark.integration

SCALER = [{"_target_": "sklearn.preprocessing.StandardScaler"}]


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_split(SplitSpec.from_config(load_dataset_config("toy", config_dir() / "dataset")), root)
    return root


def _run(data_root, model_steps, n_values, seeds=(0,), timeout_s=60.0, n_workers=2, preds=None):
    todo, _ = plan(
        config_hash="h", src_hash="", split_part="test", n_values=n_values, seeds=seeds, done=set()
    )
    results: dict[tuple[int, int], dict] = {}

    def payload(job: Job) -> dict:
        return {
            "dataset": "toy",
            "data_root": str(data_root),
            "split_part": "test",
            "n_train": job.n_train,
            "seed": job.seed,
            "preprocess_steps": SCALER,
            "model_steps": model_steps,
            "preds_path": None if preds is None else str(preds / f"{job.n_train}_{job.seed}.npy"),
        }

    summary = execute(
        todo,
        payload,
        lambda job, r: results.__setitem__((job.n_train, job.seed), r),
        n_workers=n_workers,
        timeout_s=timeout_s,
        threads_per_job=1,
    )
    return results, summary


def test_ok_jobs_report_metrics_memory_and_predictions(data_root, tmp_path):
    steps = [{"_target_": "sklearn.svm.SVC", "gamma": 0.05}]
    results, summary = _run(data_root, steps, [200, 500], seeds=[0, 1], preds=tmp_path)
    assert summary.counts == {"ok": 4}
    r = results[(500, 1)]
    assert 0.5 < r["acc"] <= 1
    assert r["peak_mem_mb"] >= r["peak_fit_mem_mb"] >= r["baseline_mem_mb"] > 0
    assert r["n_sv"] > 0 and r["converged"] is True
    assert np.load(tmp_path / "500_1.npy").shape == (500,)  # the toy test set has 500 samples


def test_timeout_kills_job_and_skips_larger_n(data_root):
    steps = [{"_target_": "helpers_models.SleepClassifier", "sleep_per_sample": 0.005}]
    # n=100: 0.5 s (ok); n=1000: 5 s > 2 s timeout; n=2000: never runs
    results, summary = _run(data_root, steps, [100, 1000, 2000], timeout_s=2.0, n_workers=1)
    assert results[(100, 0)]["status"] == "ok"
    assert results[(1000, 0)]["status"] == "timeout"
    assert results[(2000, 0)]["status"] == "skipped"
    assert summary.wall_s < 30


def test_fit_timeout_stops_larger_n_already_running(data_root):
    steps = [{"_target_": "helpers_models.SleepClassifier", "sleep_per_sample": 0.02}]
    # two workers: n=50 (1 s, ok) and n=500 (10 s) start first; when n=50 ends, n=2000 (40 s)
    # starts. n=500 times out at 6 s while n=2000 is running, so n=2000 is stopped at once
    # instead of occupying its worker until its own timeout.
    results, summary = _run(data_root, steps, [50, 500, 2000], timeout_s=6.0, n_workers=2)
    assert results[(50, 0)]["status"] == "ok"
    assert results[(500, 0)]["status"] == "timeout"
    assert results[(2000, 0)]["status"] == "skipped"
    assert "stopped" in results[(2000, 0)]["error"]
    assert summary.wall_s < 20


def test_predict_timeout_keeps_fit_time_and_larger_n(data_root):
    steps = [{"_target_": "helpers_models.SleepClassifier", "predict_sleep": 5.0}]
    results, summary = _run(data_root, steps, [100, 200], timeout_s=1.5, n_workers=2)
    for n in (100, 200):  # a predict timeout does not skip larger n
        r = results[(n, 0)]
        assert r["status"] == "timeout"
        assert "predict" in r["error"]
        assert r["t_fit_s"] >= 0 and r["peak_fit_mem_mb"] > 0
        assert "peak_mem_mb" not in r  # the job was killed during predict: no whole-job peak
    assert summary.counts.get("skipped", 0) == 0


def test_errors_are_reported_not_raised(data_root):
    steps = [{"_target_": "helpers_models.FailingClassifier", "fail_from_n": 500}]
    results, summary = _run(data_root, steps, [200, 500])
    assert results[(200, 0)]["status"] == "ok"
    assert results[(500, 0)]["status"] == "error"
    assert "deliberate failure at n=500" in results[(500, 0)]["error"]
    assert summary.counts == {"ok": 1, "error": 1}


def test_missing_data_is_an_error(tmp_path):
    steps = [{"_target_": "sklearn.svm.SVC"}]
    results, _ = _run(Path(tmp_path), steps, [200])
    assert results[(200, 0)]["status"] == "error"
    assert "svmscale.data.prepare" in results[(200, 0)]["error"]


def test_custom_class_without_sklearn_constraints_validates():
    """A custom class (no _parameter_constraints) gets no false error (scenario C)."""
    from svmscale.models import builder

    cfg = {
        "preprocess": {"steps": []},
        "model": {
            "name": "custom",
            "hparams": {},
            "steps": [{"_target_": "helpers_models.SleepClassifier", "sleep_per_sample": 0.0}],
        },
        "dataset": {"gamma": 0.1},
    }
    issues = builder.validate(cfg)
    assert not [i for i in issues if i.level == "error"], issues
