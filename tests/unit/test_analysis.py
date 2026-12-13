import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from svmscale.analysis import plots
from svmscale.analysis.load import (
    MixedHostsError,
    MixedThreadsError,
    load_results,
    summarize,
    timeouts,
)
from svmscale.analysis.stats import compare_to_reference, holm, mcnemar_test, paired_ttest
from svmscale.config import config_dir
from svmscale.data.prepare import load_dataset_config
from svmscale.data.splits import SplitSpec, load_part, make_split
from svmscale.tracking.results import ResultStore, preds_path, result_path, save_predictions

PROTO, DS = "scaling", "toy"


def _row(model, n, seed, **kw):
    base = {
        "key": f"{model}-{n}-{seed}-{kw.get('config_hash', 'c1')}",
        "protocol": PROTO,
        "dataset": DS,
        "model": model,
        "params_status": "tuned",
        "config_hash": "c1",
        "n_train": n,
        "seed": seed,
        "status": "ok",
        "acc": 0.5 + 0.01 * np.log10(n) + 0.001 * seed,
        "macro_f1": 0.4,
        "balanced_acc": 0.45,
        "t_fit_s": 1e-4 * n,
        "t_pred_s": 0.01,
        "peak_mem_mb": 300 + n / 100,
        "peak_fit_mem_mb": 100 + n / 100,
        "host": "may-a",
        "timestamp": f"2026-12-12T00:00:{seed:02d}+00:00",
    }
    return {**base, **kw}


def _write(root, rows):
    for r in rows:
        ResultStore(result_path(root, PROTO, DS, r["model"])).append(r)


@pytest.fixture
def root(tmp_path):
    rows = [_row(m, n, s) for m in ("rbf_svm", "logreg") for n in (100, 1000) for s in range(3)]
    rows += [
        _row(
            "rbf_svm", 10000, 0, status="timeout", error="fit exceeded 60 s", t_fit_s=None, acc=None
        ),
        _row("rbf_svm", 20000, 0, status="skipped", error="skipped", t_fit_s=None, acc=None),
        _row(
            "logreg",
            10000,
            0,
            status="timeout",
            error="predict exceeded 60 s",
            acc=None,
            t_pred_s=None,
        ),
        _row("new_model", 100, 0, params_status="default"),
    ]
    _write(tmp_path, rows)
    return tmp_path


# --------------------------------------------------------------------------- load


def test_default_results_hidden_unless_requested(root):
    assert "new_model" not in set(load_results(root, PROTO, DS)["model"])
    assert "new_model" in set(load_results(root, PROTO, DS, include_default=True)["model"])


def test_mixed_hosts_refused(root):
    _write(root, [_row("mlp", 100, 0, host="may-b")])
    with pytest.raises(MixedHostsError):
        load_results(root, PROTO, DS)
    assert len(load_results(root, PROTO, DS, allow_mixed_hosts=True))


def test_mixed_blas_threads_refused(root):
    _write(root, [_row("mlp", 100, 0, threads_per_job=3)])
    _write(root, [_row("logreg", 100, 9, threads_per_job=1)])
    with pytest.raises(MixedThreadsError, match="mlp"):
        load_results(root, PROTO, DS)
    assert len(load_results(root, PROTO, DS, allow_mixed_threads=True))


def test_only_latest_config_and_latest_row_per_key(root):
    _write(
        root,
        [
            _row(
                "logreg", 100, 0, config_hash="c2", acc=0.99, timestamp="2026-12-13T00:00:00+00:00"
            ),
            _row(
                "logreg", 100, 0, config_hash="c2", acc=0.98, timestamp="2026-12-13T00:00:01+00:00"
            ),
        ],
    )
    lr = load_results(root, PROTO, DS).query("model == 'logreg'")
    assert set(lr["config_hash"]) == {"c2"}
    assert lr["acc"].tolist() == [0.98]


def test_summarize_and_timeouts(root):
    df = load_results(root, PROTO, DS)
    s = summarize(df, "acc").query("model == 'rbf_svm'")
    assert s["n_train"].tolist() == [100, 1000] and (s["count"] == 3).all()
    fit = summarize(df, "t_fit_s", ("ok", "timeout")).query("model == 'logreg'")
    assert 10000 in fit["n_train"].tolist()  # a predict timeout still has t_fit
    assert set(timeouts(df)["model"]) == {"rbf_svm", "logreg"}


def test_partial_points_flag_means_over_surviving_seeds(root):
    df = load_results(root, PROTO, DS)
    s = summarize(df, "acc")
    assert plots.partial_points(df, s).empty  # every finished (model, n) has all its seeds
    _write(root, [_row("logreg", 1000, 3, status="error", error="boom", acc=None)])
    df = load_results(root, PROTO, DS)
    p = plots.partial_points(df, summarize(df, "acc"))
    assert p[["model", "n_train"]].values.tolist() == [["logreg", 1000]]
    plots.plot_metric_vs_n(df)  # renders with the hollow marker


def test_empty_folder(tmp_path):
    assert load_results(tmp_path, PROTO, DS).empty


# --------------------------------------------------------------------------- plots


def test_all_figures_render(root, tmp_path):
    df = load_results(root, PROTO, DS, include_default=True)
    for name, make in plots.FIGURES.items():
        fig = make(df, 16.0)
        assert fig.axes, name
        plots.save_figure(fig, tmp_path / "fig", name, ["png"])
    assert len(list((tmp_path / "fig").glob("*.png"))) == len(plots.FIGURES)


def test_plots_cli_writes_figures_and_table(root):
    assert (
        plots.main(["--root", str(root), "--protocol", PROTO, "--dataset", DS, "--formats", "png"])
        == 0
    )
    out = root / "figures" / PROTO / DS
    assert (out / "F2_t_fit_vs_n.png").exists()
    table = pd.read_csv(out / "summary.csv")
    assert {"acc_mean", "t_fit_s_std", "n_ok"} <= set(table.columns)


def test_pareto_front():
    pts = pd.DataFrame({"t_fit_s": [1, 2, 3, 4], "acc": [0.5, 0.4, 0.7, 0.6]})
    assert plots.pareto_front(pts)["acc"].tolist() == [0.5, 0.7]


def test_style_is_fixed_per_model():
    assert plots.style_for("rbf_svm")["color"] == plots.MODEL_STYLE["rbf_svm"]["color"]
    assert plots.style_for("unknown_model")["marker"] == "X"


# --------------------------------------------------------------------------- stats


def test_mcnemar_counts_and_effect_size():
    y = np.zeros(100, dtype=int)
    a = y.copy()
    b = y.copy()
    a[:10] = 1  # A wrong on 10 samples
    b[90:] = 1  # B wrong on 10 other samples
    b[:5] = 1  # B also wrong on 5 samples A gets wrong
    r = mcnemar_test(y, a, b)
    assert (r["b"], r["c"]) == (10, 5)
    assert r["diff"] == pytest.approx(r["acc_a"] - r["acc_b"])
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["exact"] is True


def test_paired_ttest_matches_scipy():
    a = np.array([0.80, 0.82, 0.81, 0.83, 0.84])
    b = np.array([0.78, 0.80, 0.80, 0.80, 0.81])
    r = paired_ttest(a, b)
    assert r["pvalue"] == pytest.approx(sps.ttest_rel(a, b).pvalue)
    assert r["ci_low"] < r["diff"] < r["ci_high"]


def test_holm_keeps_missing():
    out = holm(pd.Series([0.01, np.nan, 0.04]))
    assert np.isnan(out[1])
    assert out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.04)


def test_compare_to_reference_uses_predictions(tmp_path):
    data = tmp_path / "data"
    make_split(SplitSpec.from_config(load_dataset_config("toy", config_dir() / "dataset")), data)
    y = np.asarray(load_part("toy", "test", data)[1])
    rng = np.random.default_rng(0)
    results = tmp_path / "results"
    rows = []
    for model, err in (("rbf_svm", 0.1), ("logreg", 0.3)):
        for seed in range(5):
            pred = np.where(rng.random(len(y)) < err, (y + 1) % 3, y)
            if seed == 0:
                save_predictions(preds_path(results, PROTO, DS, model, "c1", 100, 0), pred)
                # a stale file from another configuration must not be picked up
                save_predictions(preds_path(results, PROTO, DS, model, "old", 100, 0), y)
            rows.append(_row(model, 100, seed, acc=float((pred == y).mean())))
    _write(results, rows)
    df = load_results(results, PROTO, DS)
    table = compare_to_reference(
        df, "rbf_svm", results_root=results, data_root=data, protocol=PROTO, dataset=DS
    )
    row = table.iloc[0]
    assert row["model"] == "logreg" and row["seeds_common"] == 5
    assert row["mcnemar_diff"] < 0 and row["mcnemar_pvalue"] < 0.05
    assert row["ttest_diff"] < 0 and "ttest_pvalue_holm" in table


def test_compare_requires_reference(root):
    with pytest.raises(ValueError, match="Reference model"):
        compare_to_reference(
            load_results(root, PROTO, DS),
            "mlp",
            results_root=root,
            data_root=root,
            protocol=PROTO,
            dataset=DS,
        )
