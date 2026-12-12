import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from svmscale.experiment.metrics import classification_metrics, model_stats


@pytest.fixture(scope="module")
def data():
    return make_classification(
        n_samples=300, n_features=8, n_informative=5, n_classes=3, random_state=0
    )


def test_classification_metrics_known_values():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 0, 1])
    m = classification_metrics(y_true, y_pred)
    assert m["acc"] == pytest.approx(5 / 6)
    assert m["balanced_acc"] == pytest.approx((1 + 0.5) / 2)
    assert 0 < m["macro_f1"] < m["acc"]


def test_svc_stats(data):
    X, y = data
    svc = SVC(kernel="rbf").fit(X, y)
    s = model_stats(svc)
    assert s["n_sv"] == len(svc.support_)
    assert s["n_params"] is None
    assert s["D_or_m"] is None
    assert s["model_bytes"] > 0


def test_rff_pipeline_stats(data):
    X, y = data
    pipe = make_pipeline(
        StandardScaler(), RBFSampler(n_components=64, random_state=0), LinearSVC(dual="auto")
    ).fit(X, y)
    s = model_stats(pipe)
    assert s["D_or_m"] == 64
    assert s["n_sv"] is None
    assert s["n_params"] == 3 * 64 + 3  # one-vs-rest: 3 classes x 64 features + 3 intercepts


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_logreg_and_mlp_stats(data):
    X, y = data
    lr = LogisticRegression(max_iter=500).fit(X, y)
    assert model_stats(lr)["n_params"] == 3 * 8 + 3
    assert model_stats(lr)["n_iter"] >= 1

    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=50, random_state=0).fit(X, y)
    assert model_stats(mlp)["n_params"] == 8 * 16 + 16 + 16 * 3 + 3
