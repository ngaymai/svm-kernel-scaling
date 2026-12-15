import numpy as np
import pandas as pd
import pytest

from svmscale.analysis import tuning
from svmscale.analysis.load import MixedHostsError
from svmscale.tracking.results import ResultStore, result_path

DS = "toy"


def _row(model, C, gamma=None, acc=0.5, status="ok", host="may-a", t=1.0):
    return {
        "key": f"{model}-{C}-{gamma}",
        "protocol": "tuning",
        "dataset": DS,
        "model": model,
        "params_status": "default",
        "config_hash": f"{model}-{C}-{gamma}",
        "n_train": 1000,
        "seed": 0,
        "C": C,
        "gamma": gamma,
        "status": status,
        "acc": acc if status == "ok" else None,
        "t_fit_s": t,
        "host": host,
        "timestamp": "2026-12-12T00:00:00Z",
    }


@pytest.fixture
def root(tmp_path):
    rows = []
    for C in (0.5, 2.0, 8.0):
        for g in (0.01, 0.1, 1.0):
            acc = 0.9 - abs(np.log2(C) - 1) * 0.05 - abs(np.log10(g) + 1) * 0.05
            status = "timeout" if (C == 8.0 and g == 1.0) else "ok"
            rows.append(_row("rbf_svm", C, g, acc, status))
    for C in (0.01, 0.1, 1.0):
        rows.append(_row("logreg", C, acc=0.7 + 0.1 * np.log10(C)))  # best at the upper edge
    for r in rows:
        ResultStore(result_path(tmp_path, "tuning", DS, r["model"])).append(r)
    return tmp_path


def test_best_config_and_edge_flag(root):
    best = tuning.best_configs(tuning.load_tuning(root, DS)).set_index("model")
    assert best.loc["rbf_svm", "C"] == 2.0 and best.loc["rbf_svm", "gamma"] == 0.1
    assert best.loc["rbf_svm", "at_edge"] == ""
    assert best.loc["rbf_svm", "n_timeout"] == 1
    assert best.loc["logreg", "C"] == 1.0 and best.loc["logreg", "at_edge"] == "C"


def test_ties_prefer_faster_fit(tmp_path):
    for r in (_row("logreg", 1.0, acc=0.8, t=5.0), _row("logreg", 2.0, acc=0.8, t=1.0),
              _row("logreg", 4.0, acc=0.7)):  # fmt: skip
        ResultStore(result_path(tmp_path, "tuning", DS, "logreg")).append(r)
    best = tuning.best_configs(tuning.load_tuning(tmp_path, DS))
    assert best.iloc[0]["C"] == 2.0


def test_not_converged_configs_are_excluded(tmp_path):
    rows = [_row("linear_svm", 0.01, acc=0.80), _row("linear_svm", 1.0, acc=0.85)]
    rows[0]["converged"], rows[1]["converged"] = True, False  # C=1 is higher but not converged
    for r in rows:
        ResultStore(result_path(tmp_path, "tuning", DS, "linear_svm")).append(r)
    best = tuning.best_configs(tuning.load_tuning(tmp_path, DS)).iloc[0]
    assert best["C"] == 0.01 and best["n_not_converged"] == 1


def test_mixed_hosts_refused(root):
    ResultStore(result_path(root, "tuning", DS, "mlp")).append(_row("mlp", 1.0, host="may-b"))
    with pytest.raises(MixedHostsError):
        tuning.load_tuning(root, DS)


def test_cli_writes_tables_and_figures(root):
    assert tuning.main(["--root", str(root), "--dataset", DS, "--formats", "png"]) == 0
    assert (root / "tables/tuning/toy/best.csv").exists()
    grid = pd.read_csv(root / "tables/tuning/toy/grid_rbf_svm.csv")
    assert len(grid) == 9 and "timeout" in set(grid["status"])
    assert (root / "figures/tuning/toy/tune_rbf_svm.png").exists()
    assert (root / "figures/tuning/toy/tune_logreg.png").exists()


def test_param_format():
    assert tuning._fmt_param(8.0) == "2^3"
    assert tuning._fmt_param(0.25) == "2^-2"
    assert tuning._fmt_param(0.0185) == "0.0185"


def _mlp_row(hidden, alpha, acc, t=1.0):
    import json

    hp = {"hidden_layer_sizes": hidden, "alpha": alpha, "learning_rate_init": 0.001}
    r = _row("mlp", None, acc=acc, t=t)
    r["key"] = r["config_hash"] = f"mlp-{hidden}-{alpha}"
    r["hparams"] = json.dumps(hp, sort_keys=True)
    return r


def test_mlp_hparams_are_unpacked_and_selected(tmp_path):
    rows = [
        _mlp_row([128], 1e-4, 0.80),
        _mlp_row([256, 128], 1e-4, 0.85),
        _mlp_row([256, 128], 1e-3, 0.84),
        _mlp_row([512, 256], 1e-3, 0.83),
    ]
    for r in rows:
        ResultStore(result_path(tmp_path, "tuning", DS, "mlp")).append(r)
    df = tuning.load_tuning(tmp_path, DS)
    assert set(tuning.varying_params(df)) == {"hp_alpha", "hp_hidden_layer_sizes"}
    best = tuning.best_configs(df).iloc[0]
    assert best["hp_hidden_layer_sizes"] == "256-128" and best["hp_alpha"] == 1e-4
    assert best["n_configs"] == 4


def test_top_table_one_standard_error(tmp_path):
    for r in (_mlp_row([128], 1e-4, 0.800), _mlp_row([128], 1e-3, 0.797),
              _mlp_row([256, 128], 1e-4, 0.780)):  # fmt: skip
        ResultStore(result_path(tmp_path, "tuning", DS, "mlp")).append(r)
    top = tuning.top_table(tuning.load_tuning(tmp_path, DS), "mlp", n_val=10000)
    # se = sqrt(0.8 * 0.2 / 10000) = 0.004: 0.797 is within, 0.780 is not
    assert top["within_1se"].tolist() == [True, True, False]
    assert abs(top.attrs["se"] - 0.004) < 1e-9


def test_rows_without_hparams_still_work(root):
    df = tuning.load_tuning(root, DS)
    assert not any(c.startswith("hp_") for c in df.columns)


def test_budget_parameter_not_flagged_and_best_per_d(tmp_path):
    rows = []
    for D in (500, 1000, 2000):
        for C in (0.5, 2.0, 8.0):
            r = _row("rff_svm", C, 0.1, acc=0.7 + D / 1e5 - abs(C - 2.0) / 100)
            r["key"] = r["config_hash"] = f"rff-{D}-{C}"
            r["D_or_m"] = D
            rows.append(r)
    for r in rows:
        ResultStore(result_path(tmp_path, "tuning", DS, "rff_svm")).append(r)
    df = tuning.load_tuning(tmp_path, DS)
    best = tuning.best_configs(df).iloc[0]
    assert best["D_or_m"] == 2000 and best["at_edge"] == ""
    per_d = tuning.best_per_budget(df, "rff_svm")
    assert per_d["D_or_m"].tolist() == [500, 1000, 2000]
    assert per_d["C"].tolist() == [2.0, 2.0, 2.0]
