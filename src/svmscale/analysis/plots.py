"""Report figures. Reads results only; never trains.

    python -m svmscale.analysis.plots --protocol scaling --dataset covtype
    python -m svmscale.analysis.plots --root results_local --protocol quick --dataset covtype \
        --include-default

Each ``plot_*`` function takes a DataFrame (from ``load.load_results``) and returns a
``Figure``; the CLI calls them and saves files to ``<root>/figures/<protocol>/<dataset>/``, plus
``summary.csv`` with the numbers behind every figure.

Figure conventions (consistent across the report):
- Each model has a **fixed** colour and marker (``MODEL_STYLE``) that does not change between
  figures or with the number of models shown. The marker is a second encoding, so models are
  never told apart by colour alone.
- No dual y-axes; quantities on different scales get separate figures.
- Untuned results (with ``--include-default``) are dashed and labelled "(untuned)".
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from svmscale.analysis.load import (  # noqa: E402
    load_results,
    machine_ram_gb,
    summarize,
)
from svmscale.utils.logging import get_logger, setup_logging  # noqa: E402

log = get_logger("svmscale.analysis.plots")

# Validated categorical palette (lightness, chroma, colour-blind separation); fixed order.
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
EXTRA_COLORS = ["#6a4ce2", "#ec4647"]  # slots 7 and 8 for new models
FALLBACK = "#8a8a8a"

MODEL_STYLE: dict[str, dict[str, str]] = {
    "rbf_svm": {"color": "#257de0", "marker": "o", "label": "SVC (RBF)"},
    "rff_svm": {"color": "#f47230", "marker": "s", "label": "RFF + LinearSVC"},
    "nystroem_svm": {"color": "#00b894", "marker": "D", "label": "Nyström + LinearSVC"},
    "linear_svm": {"color": "#f2a600", "marker": "^", "label": "LinearSVC"},
    "logreg": {"color": "#ee7fac", "marker": "v", "label": "Logistic Regression"},
    "mlp": {"color": "#008a17", "marker": "P", "label": "MLP"},
}
MODEL_ORDER = list(MODEL_STYLE)

METRIC_LABEL = {
    "acc": "Accuracy",
    "macro_f1": "Macro-F1",
    "balanced_acc": "Balanced accuracy",
    "t_fit_s": "Training time (s)",
    "t_pred_s": "Prediction time on the test set (s)",
    "peak_mem_mb": "Peak memory, fit + predict (MB)",
    "peak_fit_mem_mb": "Peak memory during training (MB)",
    "n_sv": "Number of support vectors",
}

_TIMEOUT_RE = re.compile(r"fit exceeded (\d+(?:\.\d+)?) s")


def style_for(model: str) -> dict[str, str]:
    if model in MODEL_STYLE:
        return MODEL_STYLE[model]
    extra = sorted(m for m in _seen_models if m not in MODEL_STYLE)
    i = extra.index(model) if model in extra else len(extra)
    color = EXTRA_COLORS[i] if i < len(EXTRA_COLORS) else FALLBACK
    if color == FALLBACK:
        log.warning("No fixed colour left for '%s'; add it to MODEL_STYLE in plots.py", model)
    return {"color": color, "marker": "X", "label": model}


_seen_models: set[str] = set()


def _ordered(models: Sequence[str]) -> list[str]:
    _seen_models.update(models)
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in MODEL_STYLE)


def _apply_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _new_fig(title: str) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    fig.patch.set_facecolor("white")
    _apply_style(ax)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    return fig, ax


def _is_default(df: pd.DataFrame, model: str) -> bool:
    status = df.loc[df["model"] == model, "params_status"]
    return bool(len(status)) and (status == "default").all()


def _label(df: pd.DataFrame, model: str) -> str:
    base = style_for(model)["label"]
    return f"{base} (untuned)" if _is_default(df, model) else base


def _legend(ax: plt.Axes) -> None:
    """Legend outside the plot area, on the right, so it never covers data."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left",
                  bbox_to_anchor=(1.01, 1.0), borderaxespad=0)  # fmt: skip


def _fmt_n(x: float, _pos: int | None = None) -> str:
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}k"  # 511012 -> "511k", not "511.012k"
    return f"{x:g}"


def _n_axis(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Log n axis with ticks at the n values that were run, labelled 1k / 50k / 511k."""
    from matplotlib.ticker import FuncFormatter, NullLocator

    ax.set_xscale("log")
    ns = sorted(df["n_train"].dropna().unique())
    if ns:
        ax.set_xticks(ns)
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_n))
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training samples n")


def _timeout_s(df: pd.DataFrame) -> float | None:
    for msg in df.loc[df["status"] == "timeout", "error"].dropna():
        m = _TIMEOUT_RE.search(str(msg))
        if m:
            return float(m.group(1))
    return None


def partial_points(df: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``s`` whose mean covers only some of the jobs run at that (model, n).

    When some seeds time out or fail, the mean is taken over the survivors only, which can
    flatter a model; such points are drawn hollow so the reader sees it.
    """
    jobs = df.groupby(["model", "n_train"]).size().rename("jobs").reset_index()
    m = s.merge(jobs, on=["model", "n_train"], how="left")
    return m[m["count"] < m["jobs"]]


def _lines(
    ax: plt.Axes, df: pd.DataFrame, metric: str, statuses: tuple[str, ...] = ("ok",)
) -> pd.DataFrame:
    s = summarize(df, metric, statuses)
    partial = partial_points(df, s)
    for model in _ordered(s["model"].unique()):
        d = s[s["model"] == model]
        st = style_for(model)
        ax.errorbar(
            d["n_train"],
            d["mean"],
            yerr=d["std"].fillna(0),
            color=st["color"],
            marker=st["marker"],
            markersize=5,
            linewidth=2,
            linestyle="--" if _is_default(df, model) else "-",
            elinewidth=1,
            capsize=0,
            label=_label(df, model),
        )
        p = partial[partial["model"] == model]
        if len(p):
            ax.scatter(p["n_train"], p["mean"], marker=st["marker"], s=60, facecolors="white",
                       edgecolors=st["color"], linewidths=2, zorder=5)  # fmt: skip
    if len(partial):
        ax.annotate("hollow: mean over the seeds that finished", (0, 0),
                    xycoords="axes fraction", xytext=(4, 4), textcoords="offset points",
                    color=INK_2, fontsize=8)  # fmt: skip
    return s


# --------------------------------------------------------------------------- figures


def plot_metric_vs_n(df: pd.DataFrame, metric: str = "acc") -> Figure:
    """F1: quality versus n (log x axis); error bars are the standard deviation over seeds."""
    fig, ax = _new_fig(f"{METRIC_LABEL.get(metric, metric)} vs training samples")
    _lines(ax, df, metric)
    _n_axis(ax, df)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _legend(ax)
    fig.tight_layout()
    return fig


def _reference_slopes(ax: plt.Axes, s: pd.DataFrame, powers: tuple[int, ...] = (1, 2)) -> None:
    """Reference lines proportional to n^p for reading growth rates on log-log axes."""
    if s.empty:
        return
    n0, n1 = s["n_train"].min(), s["n_train"].max()
    if n1 <= n0:
        return
    # placed below all data so they serve as slope guides without crossing the data
    y0 = s.loc[s["n_train"] == n0, "mean"].min() / 4
    xs = np.array([n0, n1], dtype=float)
    for power in powers:
        text = "∝ n" if power == 1 else f"∝ n{chr(0x00B2) if power == 2 else '^' + str(power)}"
        ys = y0 * (xs / n0) ** power
        ax.plot(xs, ys, color=AXIS, linewidth=1, linestyle=":", zorder=1)
        ax.annotate(text, (xs[-1], ys[-1]), color=INK_2, fontsize=8, xytext=(3, 0),
                    textcoords="offset points", va="center")  # fmt: skip


def plot_time_vs_n(df: pd.DataFrame, metric: str = "t_fit_s") -> Figure:
    """F2: time versus n (log-log), with n and n^2 guides; fit timeouts marked with an x."""
    fig, ax = _new_fig(f"{METRIC_LABEL.get(metric, metric)} vs n")
    # t_fit is still measured when only predict timed out
    s = _lines(ax, df, metric, ("ok", "timeout") if metric == "t_fit_s" else ("ok",))
    _reference_slopes(ax, s)
    t_out = _timeout_s(df)
    if t_out is not None and metric == "t_fit_s":
        to = df[(df["status"] == "timeout") & df["t_fit_s"].isna()]  # fit timeouts only
        for model in _ordered(to["model"].unique()):
            ns = to.loc[to["model"] == model, "n_train"].unique()
            ax.scatter(ns, np.full(len(ns), t_out), marker="x", s=60, linewidths=2,
                       color=style_for(model)["color"], zorder=4)  # fmt: skip
        ax.axhline(t_out, color=INK_2, linewidth=1, linestyle="--")
        ax.annotate(f"timeout {t_out:.0f} s (✕)", (0, t_out), xycoords=("axes fraction", "data"),
                    color=INK_2, fontsize=8, xytext=(4, 4), textcoords="offset points")  # fmt: skip
    _n_axis(ax, df)
    ax.set_yscale("log")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_memory_vs_n(df: pd.DataFrame, ram_gb: float | None = None) -> Figure:
    """F3: peak memory during training versus n (log-log), with a line at the machine's RAM.

    Uses ``peak_fit_mem_mb`` (peak at the end of fit), not ``peak_mem_mb``: the latter includes
    predicting the whole test set, which for RFF/Nystroem allocates n_test x D and would hide the
    training cost. A predict timeout still has a valid training peak, so those rows count too.
    """
    fig, ax = _new_fig("Peak training memory vs n")
    s = _lines(ax, df, "peak_fit_mem_mb", ("ok", "timeout"))
    _reference_slopes(ax, s, powers=(1,))  # an n^2 guide would dwarf every measured value
    if ram_gb:
        ax.axhline(ram_gb * 1024, color=INK_2, linewidth=1, linestyle="--")
        ax.annotate(f"machine RAM {ram_gb:.0f} GB", (0, ram_gb * 1024),
                    xycoords=("axes fraction", "data"), color=INK_2, fontsize=8,
                    xytext=(4, -10), textcoords="offset points")  # fmt: skip
    _n_axis(ax, df)
    ax.set_yscale("log")
    ax.set_ylabel(METRIC_LABEL["peak_fit_mem_mb"])
    _legend(ax)
    fig.tight_layout()
    return fig


def pareto_front(points: pd.DataFrame, x: str = "t_fit_s", y: str = "acc") -> pd.DataFrame:
    """Points not dominated by any other point that is both at least as fast and more accurate."""
    p = points.sort_values([x, y], ascending=[True, False])
    best = -np.inf
    keep = []
    for idx, row in p.iterrows():
        if row[y] > best:
            keep.append(idx)
            best = row[y]
    return p.loc[keep]


def plot_pareto(df: pd.DataFrame, metric: str = "acc") -> Figure:
    """F4: quality versus training time for every (model, n), with the Pareto front."""
    ok = df[df["status"] == "ok"]
    pts = ok.groupby(["model", "n_train"])[[metric, "t_fit_s"]].mean().reset_index()
    fig, ax = _new_fig(f"{METRIC_LABEL.get(metric, metric)} vs training time")
    for model in _ordered(pts["model"].unique()):
        d = pts[pts["model"] == model]
        st = style_for(model)
        ax.scatter(d["t_fit_s"], d[metric], color=st["color"], marker=st["marker"], s=36,
                   edgecolors="white", linewidths=1, label=_label(df, model), zorder=3)  # fmt: skip
    if not pts.empty:
        front = pareto_front(pts, "t_fit_s", metric)
        ax.step(front["t_fit_s"], front[metric], where="post", color=INK, linewidth=1,
                zorder=2, label="Pareto front")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel(METRIC_LABEL["t_fit_s"])
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_n_sv_vs_n(df: pd.DataFrame) -> Figure:
    """F7 (part 2): SVC support vectors versus n; explains the O(#SV * d) prediction cost."""
    fig, ax = _new_fig("Support vectors vs n")
    has = df[df["n_sv"].notna()]
    _lines(ax, has, "n_sv")
    if not has.empty:
        xs = np.array([has["n_train"].min(), has["n_train"].max()], dtype=float)
        ax.plot(xs, xs, color=AXIS, linewidth=1, linestyle=":")
        ax.annotate("#SV = n", (xs[-1], xs[-1]), color=INK_2, fontsize=8, xytext=(3, 0),
                    textcoords="offset points", va="center")  # fmt: skip
    _n_axis(ax, df)
    ax.set_yscale("log")
    ax.set_ylabel(METRIC_LABEL["n_sv"])
    _legend(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- CLI

FIGURES = {
    "F1_acc_vs_n": lambda df, ram: plot_metric_vs_n(df, "acc"),
    "F1_macro_f1_vs_n": lambda df, ram: plot_metric_vs_n(df, "macro_f1"),
    "F2_t_fit_vs_n": lambda df, ram: plot_time_vs_n(df, "t_fit_s"),
    "F3_peak_mem_vs_n": lambda df, ram: plot_memory_vs_n(df, ram),
    "F4_acc_vs_t_fit": lambda df, ram: plot_pareto(df, "acc"),
    "F7_t_pred_vs_n": lambda df, ram: plot_time_vs_n(df, "t_pred_s"),
    "F7_n_sv_vs_n": lambda df, ram: plot_n_sv_vs_n(df),
}
SUMMARY_METRICS = [
    "acc",
    "macro_f1",
    "balanced_acc",
    "t_fit_s",
    "t_pred_s",
    "peak_fit_mem_mb",
    "peak_mem_mb",
    "n_sv",
]


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers behind every figure: mean and std per (model, n), plus job counts by status."""
    parts = []
    for m in (m for m in SUMMARY_METRICS if m in df):
        s = summarize(df, m).rename(columns={"mean": f"{m}_mean", "std": f"{m}_std"})
        parts.append(s.drop(columns="count").set_index(["model", "n_train"]))
    table = pd.concat(parts, axis=1)
    status = df.pivot_table(index=["model", "n_train"], columns="status", values="key",
                            aggfunc="count", fill_value=0)  # fmt: skip
    status.columns = [f"n_{c}" for c in status.columns]
    return table.join(status, how="outer").reset_index()


def save_figure(fig: Figure, out_dir: Path, name: str, formats: Sequence[str]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plot figures from finished results.")
    ap.add_argument("--root", default="results", help="results directory (default: results)")
    ap.add_argument("--protocol", default="scaling")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", help="output directory (default: <root>/figures/<protocol>/<dataset>)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--include-default", action="store_true", help="also plot untuned results")
    ap.add_argument("--allow-mixed-hosts", action="store_true")
    ap.add_argument("--allow-mixed-threads", action="store_true")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    df = load_results(
        args.root,
        args.protocol,
        args.dataset,
        include_default=args.include_default,
        allow_mixed_hosts=args.allow_mixed_hosts,
        allow_mixed_threads=args.allow_mixed_threads,
    )
    if df.empty or not (df["status"] == "ok").any():
        log.error("No ok results to plot (try --include-default if nothing is tuned yet).")
        return 1
    out = Path(args.out) if args.out else Path(args.root) / "figures" / args.protocol / args.dataset
    ram = machine_ram_gb(df, args.root)
    for name, make in FIGURES.items():
        for p in save_figure(make(df, ram), out, name, args.formats):
            log.info("Wrote %s", p)
    table = summary_table(df)
    table.to_csv(out / "summary.csv", index=False)
    log.info("Wrote %s", out / "summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
