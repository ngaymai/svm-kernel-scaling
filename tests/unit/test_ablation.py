import numpy as np
import pytest

from svmscale.analysis import ablation
from svmscale.analysis.load import MixedHostsError
from svmscale.tracking.results import ResultStore, result_path

DS = "toy"
G = 0.25  # reference gamma used in these tests


def _row(model, prep, gamma, seed, acc, **kw):
    cfg = f"{prep}-{gamma}"
    return {
        "key": f"{model}-{cfg}-{seed}",
        "protocol": "ablation",
        "dataset": DS,
        "model": model,
        "params_status": "tuned",
        "config_hash": cfg,
        "preprocess": prep,
        "n_train": 1000,
        "seed": seed,
        "gamma": gamma,
        "status": "ok",
        "acc": acc,
        "t_fit_s": 1.0,
        "n_sv": 100,
        "host": "may-a",
        "timestamp": f"2026-12-13T00:00:{seed:02d}+00:00",
        **kw,
    }


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(5):
        # preprocessing ablation: SVC (has gamma) and logreg (no gamma)
        for prep, base in (("standard", 0.80), ("none", 0.60), ("minmax", 0.79)):
            rows.append(_row("rbf_svm", prep, G, s, base + rng.normal(0, 0.001)))
            rows.append(_row("logreg", prep, "", s, base - 0.1 + rng.normal(0, 0.001)))
        # gamma sensitivity: standard scaling only
        for ratio, base in ((0.25, 0.75), (4.0, 0.70)):
            rows.append(_row("rbf_svm", "standard", G * ratio, s, base + rng.normal(0, 0.001)))
    for model in ("rbf_svm", "logreg"):
        store = ResultStore(result_path(tmp_path, "ablation", DS, model))
        for r in rows:
            if r["model"] == model:
                store.append(r)
    return tmp_path


def test_rerun_with_another_config_replaces_the_variant_instead_of_averaging(root):
    store = ResultStore(result_path(root, "ablation", DS, "rbf_svm"))
    for s in range(5):  # same variant (rbf_svm, none, G), new C -> new config_hash
        store.append(
            _row(
                "rbf_svm",
                "none",
                G,
                s,
                0.70,
                key=f"new-{s}",
                config_hash="none-new",
                timestamp=f"2026-12-14T00:00:{s:02d}+00:00",
            )
        )
    df = ablation.load_ablation(root, DS)
    none = df[(df["model"] == "rbf_svm") & (df["preprocess"] == "none")]
    assert set(none["config_hash"]) == {"none-new"} and len(none) == 5
    t = ablation.preprocessing_table(df, G).set_index(["model", "preprocess"])
    assert t.loc[("rbf_svm", "none"), "acc_mean"] == pytest.approx(0.70)


def test_preprocessing_table_keeps_every_preprocessing_at_the_reference_gamma(root):
    df = ablation.load_ablation(root, DS)
    t = ablation.preprocessing_table(df, G)
    svc = t[t["model"] == "rbf_svm"].set_index("preprocess")
    assert list(svc.index) == ["none", "standard", "minmax"]  # playbook order, no gamma rows
    assert (svc["n_seeds"] == 5).all()
    assert svc.loc["none", "acc_mean"] == pytest.approx(0.60, abs=0.01)
    # paired against standard; standard itself has no test
    assert np.isnan(svc.loc["standard", "vs_standard_diff"])
    assert svc.loc["none", "vs_standard_diff"] == pytest.approx(-0.20, abs=0.005)
    assert svc.loc["none", "vs_standard_pvalue_holm"] < 0.01
    lr = t[t["model"] == "logreg"]
    assert len(lr) == 3  # a model without gamma counts as reference gamma


def test_gamma_table_uses_standard_scaling_and_ratios(root):
    df = ablation.load_ablation(root, DS)
    t = ablation.gamma_table(df, G)
    assert set(t["model"]) == {"rbf_svm"}  # logreg has no gamma
    assert list(t["gamma_ratio"]) == [0.25, 1.0, 4.0]
    assert t.set_index("gamma_ratio").loc[1.0, "acc_mean"] == pytest.approx(0.80, abs=0.01)


def test_gamma_sweep_alone_has_no_preprocessing_table(tmp_path):
    store = ResultStore(result_path(tmp_path, "ablation", DS, "rbf_svm"))
    for ratio in (0.25, 1.0, 4.0):
        for seed in range(5):
            store.append(_row("rbf_svm", "standard", G * ratio, seed, 0.8, config_hash=str(ratio),
                              key=f"{ratio}-{seed}"))  # fmt: skip
    df = ablation.load_ablation(tmp_path, DS)
    assert ablation.preprocessing_table(df, G).empty
    assert list(ablation.gamma_table(df, G)["gamma_ratio"]) == [0.25, 1.0, 4.0]


def test_mixed_hosts_are_refused(root):
    store = ResultStore(result_path(root, "ablation", DS, "rbf_svm"))
    store.append(_row("rbf_svm", "standard", G, 9, 0.8, host="may-b"))
    with pytest.raises(MixedHostsError):
        ablation.load_ablation(root, DS)


def test_figures_build(root):
    df = ablation.load_ablation(root, DS)
    prep = ablation.preprocessing_table(df, G)
    gam = ablation.gamma_table(df, G)
    for fig in (
        ablation.plot_preprocessing(prep, df),
        ablation.plot_gamma(gam, df, "acc_mean"),
        ablation.plot_gamma(gam, df, "t_fit_mean_s"),
    ):
        assert fig.axes
        ablation.plt.close(fig)


def test_fmt_ratio():
    assert ablation._fmt_ratio(0.0625) == "1/16"
    assert ablation._fmt_ratio(4.0) == "4"
