import sys
import textwrap

import pytest

from svmscale.models.builder import build_pipeline, locate, source_hash, validate
from svmscale.utils.issues import errors

RFF = {"_target_": "sklearn.kernel_approximation.RBFSampler", "gamma": 0.1, "n_components": 8}
LSVC = {"_target_": "sklearn.svm.LinearSVC", "C": 1.0}
SCALER = {"_target_": "sklearn.preprocessing.StandardScaler"}


def _cfg(model_steps, pre_steps=()):
    return {"preprocess": {"steps": list(pre_steps)}, "model": {"steps": list(model_steps)}}


def test_pipeline_order_and_names():
    pipe = build_pipeline([SCALER], [RFF, LSVC], seed=0)
    assert [n for n, _ in pipe.steps] == ["standardscaler", "rbfsampler", "linearsvc"]


def test_duplicate_step_names_are_made_unique():
    pipe = build_pipeline([SCALER, SCALER], [LSVC], seed=0)
    assert [n for n, _ in pipe.steps] == ["standardscaler", "standardscaler2", "linearsvc"]


def test_seed_is_injected_everywhere():
    pipe = build_pipeline([], [RFF, LSVC], seed=7)
    assert pipe.named_steps["rbfsampler"].random_state == 7
    assert pipe.named_steps["linearsvc"].random_state == 7


def test_seed_overrides_config_and_validate_warns():
    step = {**RFF, "random_state": 123}
    assert build_pipeline([], [step, LSVC], seed=1).steps[0][1].random_state == 1
    issues = validate(_cfg([step, LSVC]))
    assert any("random_state" in i.message for i in issues)
    assert not errors(issues)


def test_input_specs_are_not_mutated():
    steps = [dict(RFF), dict(LSVC)]
    build_pipeline([], steps, seed=0)
    assert steps == [RFF, LSVC]


def test_empty_model_steps():
    with pytest.raises(ValueError):
        build_pipeline([], [], seed=0)
    assert errors(validate(_cfg([])))


def test_last_step_must_predict_and_middle_must_transform():
    assert errors(validate(_cfg([RFF])))  # RBFSampler has no predict
    assert errors(validate(_cfg([LSVC, LSVC])))  # LinearSVC has no transform


def test_scaler_in_model_steps_warns():
    issues = validate(_cfg([SCALER, LSVC]))
    assert not errors(issues)
    assert any("preprocess" in i.hint for i in issues)


def test_locate_errors():
    with pytest.raises(ImportError):
        locate("NoDots")
    with pytest.raises(ImportError):
        locate("sklearn.svm.NoSuchClass")


@pytest.fixture
def custom_module(tmp_path, monkeypatch):
    """A module that mimics a custom class, outside the svmscale package."""
    pkg = tmp_path / "custom_models_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "seeded.py").write_text(
        textwrap.dedent(
            """
            from sklearn.base import BaseEstimator, TransformerMixin

            class SeedOnly(BaseEstimator, TransformerMixin):
                def __init__(self, seed=None):
                    self.seed = seed
                def fit(self, X, y=None):
                    return self
                def transform(self, X):
                    return X

            class NotEstimator:
                def fit(self, X, y=None):
                    return self
                def predict(self, X):
                    return X
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "custom_models_pkg.seeded"
    for name in [m for m in sys.modules if m.startswith("custom_models_pkg")]:
        del sys.modules[name]


def test_seed_without_random_state_warns(custom_module):
    issues = validate(_cfg([{"_target_": f"{custom_module}.SeedOnly"}, LSVC]))
    assert any("random_state" in i.hint for i in issues)


def test_class_must_be_estimator(custom_module):
    issues = validate(_cfg([{"_target_": f"{custom_module}.NotEstimator"}]))
    assert any("BaseEstimator" in i.message for i in errors(issues))


def test_source_hash_only_for_project_code():
    assert source_hash([RFF, LSVC]) == ""
    own = [{"_target_": "svmscale.experiment.measure.Timer"}]
    h = source_hash(own)
    assert h and h == source_hash(own)
    assert source_hash(own, [RFF]) == h
