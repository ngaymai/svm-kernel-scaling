"""Read validation tuning results and select hyperparameters. Reads CSVs only; never trains.

    python -m svmscale.analysis.tuning --dataset covtype

Unlike ``load_results``, keeps **every** configuration (each grid point has its own
``config_hash``) so they can be compared. Selection rules:
- Criterion: validation ``acc`` (change with ``--metric``); ties go to the faster fit.
- ``timeout`` jobs cannot be selected (over the time budget) but still appear in the table.
- **Non-converged** configurations (``converged=false``: the solver hit ``max_iter``) are also
  excluded, since an unfinished solution's accuracy and time are unreliable. Their count is in
  the ``n_not_converged`` column.
- **Best point on the edge of the grid** for some parameter -> warning: the optimum may lie
  outside the grid, so widen it and tune again (following the LIBSVM practical guide).

Writes ``<root>/tables/tuning/<dataset>/`` (``best.csv``, ``grid_<model>.csv``) and
``<root>/figures/tuning/<dataset>/`` (C x gamma heatmap, or a curve over C).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from svmscale.analysis.load import MixedHostsError, read_raw  # noqa: E402
from svmscale.analysis.plots import (  # noqa: E402
    INK,
    INK_2,
    METRIC_LABEL,
    _apply_style,
    _new_fig,
    save_figure,
    style_for,
)
from svmscale.utils.logging import get_logger, setup_logging  # noqa: E402

log = get_logger("svmscale.analysis.tuning")

PARAM_COLS = ["C", "gamma", "D_or_m"]
HP_PREFIX = "hp_"  # columns unpacked from the ``hparams`` JSON (e.g. the MLP's parameters)
_HP_SKIP = {"C", "n_components"}  # already have their own columns (C, D_or_m)
# Budget parameters: a larger value is (almost) always better and costs more, so the best point
# sitting at the largest value is expected, not a sign the grid is too narrow. D (RFF features) and
# m (Nystroem landmarks) are chosen by memory/time budget from best_per_budget(), not by edge.
_NO_EDGE_CHECK = {"D_or_m"}


def _hp_value(v):
    """List-valued parameters (hidden_layer_sizes) become a string such as '256-128'."""
    if isinstance(v, (list, tuple)):
        return "-".join(str(x) for x in v)
    return v


def expand_hparams(df: pd.DataFrame) -> pd.DataFrame:
    """Add one ``hp_<name>`` column per entry of the ``hparams`` JSON (rows without it: NaN)."""
    if "hparams" not in df or df["hparams"].isna().all():
        return df
    parsed = df["hparams"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    keys = sorted({k for d in parsed for k in d} - _HP_SKIP)
    for k in keys:
        col = parsed.map(lambda d, k=k: _hp_value(d.get(k)))
        num = pd.to_numeric(col, errors="coerce")
        df[HP_PREFIX + k] = num if num.notna().sum() == col.notna().sum() else col
    return df


def param_cols(df: pd.DataFrame) -> list[str]:
    return PARAM_COLS + sorted(c for c in df.columns if c.startswith(HP_PREFIX))


def load_tuning(
    root: str | Path, dataset: str, protocol: str = "tuning", *, allow_mixed_hosts: bool = False
) -> pd.DataFrame:
    """Every tuning row, latest row per job; raises if several machines are mixed."""
    df = read_raw(root, protocol, dataset)
    if df.empty:
        return df
    hosts = sorted(df["host"].dropna().unique())
    if len(hosts) > 1 and not allow_mixed_hosts:
        raise MixedHostsError(f"Tuning results mix several machines: {hosts}")
    df = df.sort_values("timestamp").drop_duplicates("key", keep="last")
    return expand_hparams(df.reset_index(drop=True))


def varying_params(df: pd.DataFrame) -> list[str]:
    """Parameters that actually vary in a model's grid."""
    return [c for c in param_cols(df) if c in df and df[c].nunique(dropna=True) > 1]


def best_configs(df: pd.DataFrame, metric: str = "acc") -> pd.DataFrame:
    """One row per model: the best configuration and the parameters where it is ``at_edge``."""
    rows = []
    for model, d in df.groupby("model"):
        not_conv = d["converged"].eq(False) if "converged" in d else pd.Series(False, d.index)
        ok = d[(d["status"] == "ok") & d[metric].notna() & ~not_conv]
        if ok.empty:
            log.warning("%s: no configuration is both ok and converged", model)
            continue
        best = ok.sort_values([metric, "t_fit_s"], ascending=[False, True]).iloc[0]
        row = {
            "model": model,
            metric: best[metric],
            "t_fit_s": best["t_fit_s"],
            "n_configs": d["config_hash"].nunique(),
            "n_timeout": int((d["status"] == "timeout").sum()),
            "n_not_converged": int(not_conv.sum()),
        }
        edges = []
        for p in varying_params(d):
            values = sorted(d[p].dropna().unique())
            row[p] = best[p]
            if p not in _NO_EDGE_CHECK and best[p] in (values[0], values[-1]):
                edges.append(p)
        for p in param_cols(d):
            if p in PARAM_COLS or pd.notna(best.get(p)):
                row.setdefault(p, best.get(p))
        row["at_edge"] = ",".join(edges)
        rows.append(row)
    return pd.DataFrame(rows)


def top_table(
    df: pd.DataFrame, model: str, metric: str = "acc", n_val: int | None = None, k: int = 10
) -> pd.DataFrame:
    """The k best usable configurations of a model, with how far each is from the best.

    With ``n_val`` (validation size) a standard error of the best score is computed,
    ``se = sqrt(p (1 - p) / n_val)``; ``within_1se`` marks configurations whose score is
    statistically indistinguishable from the best one (the "one standard error" rule:
    among those, a cheaper or more regularised configuration is a defensible choice).
    """
    d = df[df["model"] == model]
    not_conv = d["converged"].eq(False) if "converged" in d else pd.Series(False, d.index)
    ok = d[(d["status"] == "ok") & d[metric].notna() & ~not_conv]
    ok = ok.sort_values([metric, "t_fit_s"], ascending=[False, True])
    cols = [*varying_params(d), metric, "t_fit_s", "peak_fit_mem_mb", "n_sv"]
    out = ok[[c for c in cols if c in ok]].head(k).reset_index(drop=True)
    if len(out):
        best = out[metric].iloc[0]
        out["gap_to_best"] = best - out[metric]
        if n_val:
            se = float(np.sqrt(best * (1 - best) / n_val))
            out["within_1se"] = out["gap_to_best"] <= se
            out.attrs["se"] = se
    return out


def best_per_budget(df: pd.DataFrame, model: str, metric: str = "acc") -> pd.DataFrame:
    """For RFF/Nystroem: the best C at each D (or m), with its fit time and memory.

    Choose D from this table by the memory/time budget of the largest n to be run, then take the
    C of that row. Empty when the model has no varying ``D_or_m``.
    """
    d = df[df["model"] == model]
    if "D_or_m" not in varying_params(d):
        return pd.DataFrame()
    not_conv = d["converged"].eq(False) if "converged" in d else pd.Series(False, d.index)
    ok = d[(d["status"] == "ok") & d[metric].notna() & ~not_conv]
    ok = ok.sort_values([metric, "t_fit_s"], ascending=[False, True])
    cols = ["D_or_m", "C", metric, "t_fit_s", "peak_fit_mem_mb"]
    out = ok.groupby("D_or_m", as_index=False).head(1)[[c for c in cols if c in ok]]
    return out.sort_values("D_or_m").reset_index(drop=True)


def grid_table(df: pd.DataFrame, model: str, metric: str = "acc") -> pd.DataFrame:
    """Every grid point of a model: parameters, status, metric, time."""
    d = df[df["model"] == model]
    cols = [*varying_params(d), "status", metric, "t_fit_s", "t_pred_s", "n_sv"]
    cols = [c for c in cols if c in d]
    return d[cols].sort_values(varying_params(d) or cols[:1]).reset_index(drop=True)


def _fmt_param(x: float) -> str:
    log2 = np.log2(x) if x > 0 else np.nan
    if np.isfinite(log2) and abs(log2 - round(log2)) < 1e-9:
        return f"2^{int(round(log2))}"
    return f"{x:.3g}"


def plot_heatmap(df: pd.DataFrame, model: str, metric: str = "acc") -> Figure:
    """Two-parameter grid (usually C x gamma): cells coloured by metric, 'TO' = timeout."""
    d = df[df["model"] == model]
    p_row, p_col = varying_params(d)[:2]
    vals = d.pivot_table(index=p_row, columns=p_col, values=metric, aggfunc="mean")
    status = d.pivot_table(index=p_row, columns=p_col, values="status", aggfunc="first")
    rows, cols = sorted(d[p_row].dropna().unique()), sorted(d[p_col].dropna().unique())
    vals = vals.reindex(index=rows, columns=cols)
    status = status.reindex(index=rows, columns=cols)

    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.4, 0.55 * len(rows) + 1.6), dpi=150)
    fig.patch.set_facecolor("white")
    arr = vals.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    vmin = finite.min() if finite.size else 0
    vmax = finite.max() if finite.size else 1
    im = ax.imshow(arr, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    best = np.unravel_index(np.nanargmax(arr), arr.shape) if finite.size else None
    for i in range(len(rows)):
        for j in range(len(cols)):
            v, st = arr[i, j], status.iat[i, j]
            if np.isfinite(v):
                dark = (v - vmin) / ((vmax - vmin) or 1) > 0.6
                text = f"{v:.3f}"
                color = "white" if dark else INK
            else:
                text = "TO" if st == "timeout" else "-"
                color = INK_2
            weight = "bold" if best == (i, j) else "normal"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color, weight=weight)
    ax.set_xticks(range(len(cols)), [_fmt_param(c) for c in cols])
    ax.set_yticks(range(len(rows)), [_fmt_param(r) for r in rows])
    ax.set_xlabel(p_col, color=INK_2)
    ax.set_ylabel(p_row, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{style_for(model)['label']}: validation {METRIC_LABEL.get(metric, metric)}",
                 color=INK, fontsize=11, loc="left")  # fmt: skip
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    fig.tight_layout()
    return fig


def plot_curve(df: pd.DataFrame, model: str, metric: str = "acc") -> Figure:
    """One-parameter grid: metric versus the parameter (log axis), best point circled."""
    d = df[(df["model"] == model) & (df["status"] == "ok")]
    p = varying_params(df[df["model"] == model])[0]
    g = d.groupby(p)[metric].mean().sort_index()
    st = style_for(model)
    fig, ax = _new_fig(f"{st['label']}: validation {METRIC_LABEL.get(metric, metric)} vs {p}")
    ax.plot(g.index, g.values, color=st["color"], marker=st["marker"], linewidth=2, markersize=6)
    if len(g):
        ax.scatter([g.idxmax()], [g.max()], s=120, facecolors="none", edgecolors=INK, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(p)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _apply_style(ax)
    fig.tight_layout()
    return fig


def _val_size(dataset: str) -> int | None:
    """``val_size`` from ``configs/dataset/<dataset>.yaml``, or None."""
    try:
        from omegaconf import OmegaConf

        from svmscale.config import config_dir

        path = config_dir() / "dataset" / f"{dataset}.yaml"
        return int(OmegaConf.load(path).get("val_size")) if path.exists() else None
    except Exception:  # noqa: BLE001 - only used for an informative column
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarise tuning results and select hyperparameters.")
    ap.add_argument("--root", default="results")
    ap.add_argument("--protocol", default="tuning")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--allow-mixed-hosts", action="store_true")
    ap.add_argument(
        "--n-val",
        type=int,
        default=None,
        help="validation size, for the standard error in top_<model>.csv (default: from the "
        "dataset config)",
    )
    args = ap.parse_args(argv)
    setup_logging("INFO")
    if args.n_val is None:
        args.n_val = _val_size(args.dataset)

    df = load_tuning(
        args.root, args.dataset, args.protocol, allow_mixed_hosts=args.allow_mixed_hosts
    )
    if df.empty:
        log.error("No tuning results in %s/%s/%s", args.root, args.protocol, args.dataset)
        return 1
    tables = Path(args.root) / "tables" / args.protocol / args.dataset
    figs = Path(args.root) / "figures" / args.protocol / args.dataset
    tables.mkdir(parents=True, exist_ok=True)

    best = best_configs(df, args.metric)
    best.to_csv(tables / "best.csv", index=False)
    for model in sorted(df["model"].unique()):
        grid_table(df, model, args.metric).to_csv(tables / f"grid_{model}.csv", index=False)
        n_params = len(varying_params(df[df["model"] == model]))
        top = top_table(df, model, args.metric, args.n_val)
        top.to_csv(tables / f"top_{model}.csv", index=False)
        se = top.attrs.get("se")
        log.info(
            "%s: top %d configurations%s\n%s",
            model,
            len(top),
            f" (best score's standard error = {se:.4f})" if se else "",
            top.to_string(index=False),
        )
        per_d = best_per_budget(df, model, args.metric)
        if not per_d.empty:
            per_d.to_csv(tables / f"best_per_D_{model}.csv", index=False)
            log.info(
                "%s: best C at each D/m (choose D by budget)\n%s",
                model,
                per_d.to_string(index=False),
            )
        if n_params >= 3:
            log.info("%s: %d varying parameters, no heatmap; see grid/top tables", model, n_params)
            continue
        if n_params >= 2:
            fig = plot_heatmap(df, model, args.metric)
        elif n_params == 1:
            fig = plot_curve(df, model, args.metric)
        else:
            continue
        save_figure(fig, figs, f"tune_{model}", args.formats)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(best.to_string(index=False))
    for _, r in best[best["at_edge"] != ""].iterrows():
        log.warning(
            "%s: best point is on the grid edge for %s; widen the grid that way and tune again",
            r["model"],
            r["at_edge"],
        )
    log.info("Wrote %s and %s", tables, figs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
