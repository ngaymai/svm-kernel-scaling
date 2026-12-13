"""Experiment E5: preprocessing ablation and gamma sensitivity at a fixed n.

Both ablations write to ``results/ablation/<dataset>/``, one CSV per model. Unlike the scaling
analysis, several configurations per model are kept: a row belongs to

- the **preprocessing ablation** when it uses the dataset's reference gamma (or the model has
  no gamma), whatever its ``preprocess``;
- the **gamma sensitivity** when it uses ``preprocess=standard`` and has a gamma.

The reference row (standard scaling, reference gamma) belongs to both. The reference gamma is
read from ``configs/dataset/<dataset>.yaml``.

    python -m svmscale.analysis.ablation --dataset covtype

writes tables to ``results/tables/ablation/<dataset>/`` and figures to
``results/figures/ablation/<dataset>/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from svmscale.analysis.load import MixedHostsError, check_execution, read_raw, results_dir
from svmscale.analysis.plots import (
    AXIS,
    INK_2,
    _label,
    _legend,
    _new_fig,
    _ordered,
    plt,
    save_figure,
    style_for,
)
from svmscale.analysis.stats import MIN_SEEDS_TTEST, holm, paired_ttest
from svmscale.config import config_dir
from svmscale.data.prepare import load_dataset_config
from svmscale.utils.logging import get_logger, setup_logging

log = get_logger("svmscale.analysis.ablation")

PROTOCOL = "ablation"
REFERENCE_PREPROCESS = "standard"
PREPROCESS_ORDER = ["none", "standard", "standard_continuous", "minmax"]
PREPROCESS_LABEL = {
    "none": "none",
    "standard": "standardise\nall columns",
    "standard_continuous": "standardise\ncontinuous only",
    "minmax": "min-max\nto [0, 1]",
}


def load_ablation(root: str | Path, dataset: str, allow_mixed_hosts: bool = False) -> pd.DataFrame:
    """Ablation rows of one dataset: one machine, the latest configuration per variant.

    A variant is (model, preprocess, gamma). If it was run with several configurations (e.g. the
    ablation was repeated after C was re-tuned), only the newest ``config_hash`` is kept, so the
    tables never average two configurations; then the latest row per job.
    """
    df = read_raw(root, PROTOCOL, dataset)
    if df.empty:
        log.warning("No results in %s", results_dir(root, PROTOCOL, dataset))
        return df
    hosts = sorted(df["host"].dropna().unique())
    if len(hosts) > 1 and not allow_mixed_hosts:
        raise MixedHostsError(f"{results_dir(root, PROTOCOL, dataset)} mixes machines {hosts}")
    df = df.sort_values("timestamp")
    variant = ["model", "preprocess", "gamma"]
    latest = df.groupby(variant, dropna=False)["config_hash"].transform("last")
    old = df["config_hash"] != latest
    if old.any():
        log.info("Dropping %d rows of older configurations of the same variant", int(old.sum()))
    df = df[~old].drop_duplicates("key", keep="last")
    dup = df.duplicated([*variant, "n_train", "seed"], keep=False)
    if dup.any():
        raise ValueError(
            f"{results_dir(root, PROTOCOL, dataset)}: several rows for the same variant, n and seed"
        )
    df = df.reset_index(drop=True)
    check_execution(df, results_dir(root, PROTOCOL, dataset))
    return df


def _is_ref_gamma(gamma: pd.Series, gamma_ref: float) -> pd.Series:
    return gamma.isna() | np.isclose(gamma.astype(float), gamma_ref, rtol=1e-6)


def _summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    out = ok.groupby(by).agg(
        acc_mean=("acc", "mean"),
        acc_std=("acc", "std"),
        n_seeds=("seed", "nunique"),
        t_fit_mean_s=("t_fit_s", "mean"),
        n_sv_mean=("n_sv", "mean"),
    )
    if "converged" in ok:
        conv = ok.assign(not_conv=ok["converged"].eq(False)).groupby(by)["not_conv"].sum()
        out["n_not_converged"] = conv.astype(int)
    failed = df[df["status"] != "ok"].groupby(by).size()
    out["n_failed"] = failed.reindex(out.index).fillna(0).astype(int)
    return out.reset_index()


def preprocessing_table(df: pd.DataFrame, gamma_ref: float) -> pd.DataFrame:
    """Accuracy per (model, preprocess) at the reference gamma, with a seed-paired t-test of each
    preprocessing against standard scaling (Holm-corrected over the whole table)."""
    sub = df[_is_ref_gamma(df["gamma"], gamma_ref)]
    # models run with one preprocessing only (e.g. the gamma sweep's reference point) are not
    # part of this ablation
    n_preps = sub.groupby("model")["preprocess"].nunique()
    sub = sub[sub["model"].map(n_preps) > 1]
    if sub.empty:  # only the gamma sweep was run on this dataset
        return pd.DataFrame(columns=["model", "preprocess"])
    table = _summary(sub, ["model", "preprocess"])
    ok = sub[sub["status"] == "ok"]
    rows = []
    for (model, prep), _ in table.groupby(["model", "preprocess"]):
        res = {"model": model, "preprocess": prep}
        if prep != REFERENCE_PREPROCESS:
            a = ok[(ok["model"] == model) & (ok["preprocess"] == prep)].set_index("seed")["acc"]
            b = ok[(ok["model"] == model) & (ok["preprocess"] == REFERENCE_PREPROCESS)]
            b = b.set_index("seed")["acc"]
            seeds = sorted(set(a.index) & set(b.index))
            if len(seeds) >= MIN_SEEDS_TTEST:
                t = paired_ttest(a[seeds].to_numpy(), b[seeds].to_numpy())
                res.update({f"vs_standard_{k}": v for k, v in t.items() if k != "n_seeds"})
        rows.append(res)
    tests = pd.DataFrame(rows)
    table = table.merge(tests, on=["model", "preprocess"], how="left")
    if "vs_standard_pvalue" in table:
        table["vs_standard_pvalue_holm"] = holm(table["vs_standard_pvalue"])
    order = {p: i for i, p in enumerate(PREPROCESS_ORDER)}
    table["_o"] = table["preprocess"].map(order).fillna(len(order))
    return table.sort_values(["model", "_o"]).drop(columns="_o").reset_index(drop=True)


def gamma_table(df: pd.DataFrame, gamma_ref: float) -> pd.DataFrame:
    """Accuracy and cost per (model, gamma / gamma_ref) with standard scaling."""
    sub = df[(df["preprocess"] == REFERENCE_PREPROCESS) & df["gamma"].notna()].copy()
    sub["gamma_ratio"] = (sub["gamma"] / gamma_ref).round(6)
    table = _summary(sub, ["model", "gamma_ratio"])
    return table.sort_values(["model", "gamma_ratio"]).reset_index(drop=True)


# --------------------------------------------------------------------------- figures


def plot_preprocessing(table: pd.DataFrame, df: pd.DataFrame) -> plt.Figure:
    """Accuracy per preprocessing (x) for each model; error bars are the std over seeds."""
    fig, ax = _new_fig("Accuracy by preprocessing (n fixed, reference gamma)")
    preps = [p for p in PREPROCESS_ORDER if p in set(table["preprocess"])]
    models = _ordered(table["model"].unique())
    width = 0.6 / max(len(models), 1)
    for i, model in enumerate(models):
        d = table[table["model"] == model].set_index("preprocess").reindex(preps)
        x = np.arange(len(preps)) + (i - (len(models) - 1) / 2) * width
        st = style_for(model)
        ax.errorbar(x, d["acc_mean"], yerr=d["acc_std"].fillna(0), color=st["color"],
                    marker=st["marker"], markersize=6, linestyle="none", elinewidth=1,
                    capsize=0, label=_label(df, model))  # fmt: skip
    ax.set_xticks(np.arange(len(preps)))
    ax.set_xticklabels([PREPROCESS_LABEL.get(p, p) for p in preps])
    ax.set_xlabel("Preprocessing")
    ax.set_ylabel("Accuracy")
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_gamma(table: pd.DataFrame, df: pd.DataFrame, metric: str = "acc_mean") -> plt.Figure:
    """A metric against gamma / gamma_ref (log2 axis), with the reference gamma marked."""
    label = {"acc_mean": "Accuracy", "t_fit_mean_s": "Training time (s)"}[metric]
    fig, ax = _new_fig(f"{label} vs gamma (standard scaling, n fixed)")
    for model in _ordered(table["model"].unique()):
        d = table[table["model"] == model]
        st = style_for(model)
        yerr = d["acc_std"].fillna(0) if metric == "acc_mean" else None
        ax.errorbar(d["gamma_ratio"], d[metric], yerr=yerr, color=st["color"],
                    marker=st["marker"], markersize=5, linewidth=2, elinewidth=1, capsize=0,
                    linestyle="--" if (df.loc[df["model"] == model, "params_status"]
                                       == "default").all() else "-",
                    label=_label(df, model))  # fmt: skip
    ax.set_xscale("log", base=2)
    ratios = sorted(table["gamma_ratio"].unique())
    ax.set_xticks(ratios)
    ax.set_xticklabels([_fmt_ratio(r) for r in ratios])
    ax.minorticks_off()
    ax.axvline(1.0, color=AXIS, linewidth=1, linestyle=":")
    ax.annotate("tuned γ*", (1.0, 1.0), xycoords=("data", "axes fraction"), color=INK_2,
                fontsize=8, xytext=(3, -10), textcoords="offset points")  # fmt: skip
    ax.set_xlabel("γ / γ*")
    if metric == "t_fit_mean_s":
        from matplotlib.ticker import FuncFormatter

        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_ylabel(label)
    _legend(ax)
    fig.tight_layout()
    return fig


def _fmt_ratio(r: float) -> str:
    return f"{r:g}" if r >= 1 else f"1/{1 / r:g}"


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tables and figures for the E5 ablations.")
    ap.add_argument("--root", default="results", help="results directory (default: results)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--allow-mixed-hosts", action="store_true")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    df = load_ablation(args.root, args.dataset, args.allow_mixed_hosts)
    if df.empty or not (df["status"] == "ok").any():
        log.error("No ok ablation results for %s", args.dataset)
        return 1
    gamma_ref = float(load_dataset_config(args.dataset, config_dir() / "dataset")["gamma"])
    tables = Path(args.root) / "tables" / PROTOCOL / args.dataset
    figures = Path(args.root) / "figures" / PROTOCOL / args.dataset
    tables.mkdir(parents=True, exist_ok=True)

    prep = preprocessing_table(df, gamma_ref)
    if prep.empty:
        log.info("No preprocessing ablation on %s (one preprocessing per model)", args.dataset)
    else:
        prep.to_csv(tables / "preprocessing.csv", index=False)
        log.info("Wrote %s", tables / "preprocessing.csv")
    if prep["preprocess"].nunique() > 1:
        for p in save_figure(
            plot_preprocessing(prep, df), figures, "F8_preprocessing", args.formats
        ):
            log.info("Wrote %s", p)

    gam = gamma_table(df, gamma_ref)
    gam.to_csv(tables / "gamma.csv", index=False)
    log.info("Wrote %s", tables / "gamma.csv")
    if gam["gamma_ratio"].nunique() > 1:
        for metric, name in (("acc_mean", "F9_gamma_acc"), ("t_fit_mean_s", "F9_gamma_t_fit")):
            for p in save_figure(plot_gamma(gam, df, metric), figures, name, args.formats):
                log.info("Wrote %s", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
