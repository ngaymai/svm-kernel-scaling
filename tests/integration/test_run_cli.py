"""Run the exact command users type: python -m svmscale.run ... on toy data."""

import csv
import os
import subprocess
import sys

import pytest

from svmscale.config import config_dir
from svmscale.data.prepare import load_dataset_config
from svmscale.data.splits import SplitSpec, make_split

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    base = tmp_path_factory.mktemp("cli")
    data = base / "data"
    make_split(SplitSpec.from_config(load_dataset_config("toy", config_dir() / "dataset")), data)
    return data, base / "results"


def _cli(roots, *args):
    data, results = roots
    cmd = [
        sys.executable,
        "-m",
        "svmscale.run",
        *[a for a in args if a.startswith("-")],  # flags (e.g. -m) before the overrides
        "dataset=toy",
        "protocol=smoke",
        f"paths.data={data.as_posix()}",
        f"paths.results={results.as_posix()}",
        "host_label=ci",
        *[a for a in args if not a.startswith("-")],
    ]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "SVMSCALE_CONFIG_DIR": str(config_dir())}
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=300
    )


def test_run_writes_csv_then_skips_on_rerun(roots):
    _, results = roots
    first = _cli(roots, "model=logreg")
    assert first.returncode == 0, first.stderr
    path = results / "smoke" / "toy" / "logreg.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [(r["n_train"], r["status"]) for r in rows] == [("200", "ok"), ("500", "ok")]
    assert rows[0]["host"] == "ci" and rows[0]["params_status"] == "default"
    assert (results / "env" / rows[0]["env_file"]).exists()

    second = _cli(roots, "model=logreg")
    assert second.returncode == 0
    assert "Every job already has a result" in second.stderr
    assert len(list(csv.DictReader(path.open(encoding="utf-8")))) == 2


def test_dry_run_runs_nothing(roots):
    _, results = roots
    out = _cli(roots, "model=linear_svm", "dry_run=true")
    assert out.returncode == 0, out.stderr
    assert "Total: 2 jobs, 2 to run." in out.stdout
    assert not (results / "smoke" / "toy" / "linear_svm.csv").exists()


def test_config_error_exits_2_with_message(roots):
    out = _cli(roots, "model=rbf_svm", "+model.steps.0.cache_sise=5")
    assert out.returncode == 2
    assert "cache_size" in out.stderr


def test_sweep_continues_after_a_failed_run(roots):
    """A failing run in a -m sweep must not stop the runs after it."""
    _, results = roots
    out = _cli(
        roots,
        "-m",
        "model=linear_svm",
        "model.hparams.C=-1,1",
        "hydra.sweep.dir=" + (results / "sweep").as_posix(),
    )
    assert "Skipping this run of the sweep" in out.stderr
    rows = list(
        csv.DictReader((results / "smoke" / "toy" / "linear_svm.csv").open(encoding="utf-8"))
    )
    assert {r["status"] for r in rows} == {"ok"} and len(rows) == 2
