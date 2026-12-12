"""Every config file in the repo must compose, validate and build a model.

Adding a file to configs/model/, configs/preprocess/ or configs/experiment/ makes this test check
it: CI fails on a wrong class path, an unknown parameter or a misspelt hparam.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification

from svmscale.config import compose, config_dir, config_hash, load, to_plain, validate
from svmscale.models.builder import build_pipeline
from svmscale.utils.issues import ConfigError, errors

CONFIGS = config_dir()
MODELS = sorted(p.stem for p in (CONFIGS / "model").glob("*.yaml"))
PREPROCESS = sorted(p.stem for p in (CONFIGS / "preprocess").glob("*.yaml"))
PROTOCOLS = sorted(p.stem for p in (CONFIGS / "protocol").glob("*.yaml"))
DATASETS = sorted(p.stem for p in (CONFIGS / "dataset").glob("*.yaml"))
EXPERIMENTS = sorted(p.stem for p in (CONFIGS / "experiment").glob("*.yaml"))


def test_expected_models_exist():
    assert {"logreg", "linear_svm", "rbf_svm", "rff_svm", "nystroem_svm", "mlp"} <= set(MODELS)


@pytest.mark.parametrize("model", MODELS)
def test_model_name_matches_file(model):
    assert to_plain(compose([f"model={model}"]))["model"]["name"] == model


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dataset", DATASETS)
def test_model_config_is_valid(model, dataset):
    issues = validate(compose([f"model={model}", f"dataset={dataset}"]))
    assert not errors(issues), "\n".join(map(str, issues))


@pytest.mark.parametrize("preprocess", PREPROCESS)
def test_preprocess_config_is_valid(preprocess):
    issues = validate(compose([f"preprocess={preprocess}", "model=logreg"]))
    assert not errors(issues), "\n".join(map(str, issues))


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_protocol_config_is_valid(protocol):
    issues = validate(compose([f"protocol={protocol}", "model=logreg"]))
    assert not errors(issues), "\n".join(map(str, issues))


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiment_config_is_valid(experiment):
    issues = validate(compose([f"experiment={experiment}"]))
    assert not errors(issues), "\n".join(map(str, issues))


@pytest.fixture(scope="module")
def toy_xy():
    X, y = make_classification(
        n_samples=300, n_features=12, n_informative=6, n_classes=3, random_state=0
    )
    return X.astype(np.float32), y


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.filterwarnings("ignore:n_components > n_samples:UserWarning")
@pytest.mark.parametrize("model", MODELS)
def test_every_model_fits_and_predicts(model, toy_xy):
    X, y = toy_xy
    plain = to_plain(compose([f"model={model}", "dataset=toy"]))
    pipe = build_pipeline(plain["preprocess"]["steps"], plain["model"]["steps"], seed=0)
    pipe.fit(X, y)
    assert pipe.predict(X).shape == y.shape


def test_standard_continuous_only_scales_first_columns():
    plain = to_plain(compose(["preprocess=standard_continuous", "model=logreg"]))
    pipe = build_pipeline(plain["preprocess"]["steps"], plain["model"]["steps"], seed=0)
    X = np.random.default_rng(0).normal(5, 3, size=(200, 54))
    Xt = pipe[:-1].fit_transform(X)
    assert np.allclose(Xt[:, :10].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(Xt[:, 10:], X[:, 10:])


# --------------------------------------------------------------------------- behaviour


def test_defaults_and_paths_are_absolute():
    plain = to_plain(compose())
    assert plain["model"]["name"] == "rbf_svm"
    assert plain["dataset"]["name"] == "covtype"
    for v in plain["paths"].values():
        assert Path(v).is_absolute()
    assert "hydra" not in plain


def test_gamma_is_shared_by_all_kernel_models():
    for model in ("rbf_svm", "rff_svm", "nystroem_svm"):
        plain = to_plain(compose([f"model={model}", "dataset.gamma=0.123"]))
        assert plain["model"]["steps"][0]["gamma"] == 0.123


def test_config_hash_tracks_results_not_protocol():
    base = to_plain(compose(["model=rbf_svm"]))
    other_protocol = to_plain(compose(["model=rbf_svm", "protocol=quick", "n_workers=3"]))
    other_c = to_plain(compose(["model=rbf_svm", "model.hparams.C=8"]))
    assert config_hash(base) == config_hash(other_protocol)
    assert config_hash(base) != config_hash(other_c)


def test_config_hash_ignores_descriptive_keys():
    """Editing labels or documentation must not invalidate finished results."""
    base = config_hash(to_plain(compose(["model=rbf_svm"])))
    for ov in (
        "model.params_status=tuned",
        "model.search_space.C=anything",
        "dataset.gamma_status=default",
        "dataset.n_classes=99",
    ):
        assert config_hash(to_plain(compose(["model=rbf_svm", ov]))) == base, ov


def test_gamma_changes_kernel_models_only():
    for model, changes in (("rbf_svm", True), ("rff_svm", True), ("logreg", False)):
        a = config_hash(to_plain(compose([f"model={model}"])))
        b = config_hash(to_plain(compose([f"model={model}", "dataset.gamma=0.5"])))
        assert (a != b) is changes, model


def test_split_and_preprocess_change_the_hash():
    base = config_hash(to_plain(compose(["model=logreg"])))
    for ov in ("dataset.split_seed=1", "preprocess=none"):
        assert config_hash(to_plain(compose(["model=logreg", ov]))) != base, ov


def test_misspelled_hparam_is_an_error():
    cfg = compose(["model=rff_svm", "+model.hparams.n_component=2000"])
    issues = validate(cfg)
    assert any("n_component" in i.where for i in errors(issues))


def test_unknown_step_param_gets_suggestion():
    cfg = compose(["model=rbf_svm", "+model.steps.0.cache_sise=10"])
    msgs = [str(i) for i in errors(validate(cfg))]
    assert any("cache_sise" in m and "cache_size" in m for m in msgs), msgs


def test_bad_class_path_is_an_error():
    cfg = compose(["model=logreg", "model.steps.0._target_=sklearn.linear_model.LogisticRegresion"])
    assert any("import" in i.message for i in errors(validate(cfg)))


def test_invalid_param_value_is_caught_before_fit():
    cfg = compose(["model=linear_svm", "model.hparams.C=-1"])
    assert errors(validate(cfg))


def test_null_gamma_is_an_error():
    cfg = compose(["model=rbf_svm", "dataset.gamma=null"])
    assert any("gamma" in i.message for i in errors(validate(cfg)))


def test_tuned_model_with_default_gamma_warns():
    cfg = compose(["model=rbf_svm", "model.params_status=tuned", "dataset.gamma_status=default"])
    issues = validate(cfg)
    assert not errors(issues)
    assert any(i.where == "dataset.gamma" for i in issues)


def test_bad_protocol_values():
    cfg = compose(["model=logreg", "protocol.split_part=train", "protocol.n_grid=[0]"])
    wheres = {i.where for i in errors(validate(cfg))}
    assert {"protocol.split_part", "protocol.n_grid"} <= wheres


def test_load_raises_with_all_issues():
    cfg = compose(["model=rbf_svm", "dataset.gamma=null", "+model.steps.0.cache_sise=1"])
    with pytest.raises(ConfigError) as e:
        load(cfg)
    assert len(e.value.issues) >= 2
    assert "cache_sise" in str(e.value)
