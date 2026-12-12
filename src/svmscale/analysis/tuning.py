"""Đọc kết quả tune trên tập val và chọn siêu tham số (playbook §4). Chỉ đọc CSV, không train.

    python -m svmscale.analysis.tuning --dataset covtype

Khác ``load_results``: giữ **mọi** cấu hình (mỗi điểm lưới là một ``config_hash``), vì cần so
chúng với nhau. Quy tắc chọn:
- Tiêu chí: ``acc`` trên val (``--metric`` để đổi). Bằng nhau thì lấy cấu hình fit nhanh hơn.
- Job ``timeout`` coi như không chọn được (quá ngân sách thời gian), vẫn hiện trên bảng.
- Cấu hình **không hội tụ** (``converged=false``: bộ giải chạm ``max_iter``) cũng bị loại: accuracy
  và thời gian của nghiệm dở dang không đáng tin. Số cấu hình bị loại ghi ở cột ``n_not_converged``.
- **Điểm tốt nhất nằm ở mép lưới** của một tham số → cảnh báo: tối ưu có thể nằm ngoài lưới,
  cần mở rộng lưới rồi tune lại (theo hướng dẫn thực hành của LIBSVM).

Ghi vào ``<root>/tables/tuning/<dataset>/`` (``best.csv``, ``grid_<model>.csv``) và
``<root>/figures/tuning/<dataset>/`` (heatmap C×γ hoặc đường theo C).
"""

from __future__ import annotations

import argparse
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


def load_tuning(
    root: str | Path, dataset: str, protocol: str = "tuning", *, allow_mixed_hosts: bool = False
) -> pd.DataFrame:
    """Mọi dòng tune, mỗi job chỉ giữ dòng mới nhất; báo lỗi nếu lẫn nhiều máy."""
    df = read_raw(root, protocol, dataset)
    if df.empty:
        return df
    hosts = sorted(df["host"].dropna().unique())
    if len(hosts) > 1 and not allow_mixed_hosts:
        raise MixedHostsError(f"Kết quả tune lẫn nhiều máy: {hosts}")
    df = df.sort_values("timestamp").drop_duplicates("key", keep="last")
    return df.reset_index(drop=True)


def varying_params(df: pd.DataFrame) -> list[str]:
    """Các tham số thực sự thay đổi trong lưới của một mô hình."""
    return [c for c in PARAM_COLS if c in df and df[c].nunique(dropna=True) > 1]


def best_configs(df: pd.DataFrame, metric: str = "acc") -> pd.DataFrame:
    """Một dòng cho mỗi mô hình: cấu hình tốt nhất và cờ ``at_edge`` cho từng tham số."""
    rows = []
    for model, d in df.groupby("model"):
        not_conv = d["converged"].eq(False) if "converged" in d else pd.Series(False, d.index)
        ok = d[(d["status"] == "ok") & d[metric].notna() & ~not_conv]
        if ok.empty:
            log.warning("%s: không có cấu hình ok và hội tụ nào", model)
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
            if best[p] in (values[0], values[-1]):
                edges.append(p)
        for p in PARAM_COLS:
            row.setdefault(p, best.get(p))
        row["at_edge"] = ",".join(edges)
        rows.append(row)
    return pd.DataFrame(rows)


def grid_table(df: pd.DataFrame, model: str, metric: str = "acc") -> pd.DataFrame:
    """Bảng mọi điểm lưới của một mô hình: tham số, trạng thái, metric, thời gian."""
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
    """Lưới 2 tham số (thường C × γ): ô tô màu theo metric, ghi giá trị; timeout ghi 'TO'."""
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
    ax.set_title(f"{style_for(model)['label']}: {METRIC_LABEL.get(metric, metric)} trên val",
                 color=INK, fontsize=11, loc="left")  # fmt: skip
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    fig.tight_layout()
    return fig


def plot_curve(df: pd.DataFrame, model: str, metric: str = "acc") -> Figure:
    """Lưới 1 tham số: metric theo tham số (trục log), điểm tốt nhất được tô đậm."""
    d = df[(df["model"] == model) & (df["status"] == "ok")]
    p = varying_params(df[df["model"] == model])[0]
    g = d.groupby(p)[metric].mean().sort_index()
    st = style_for(model)
    fig, ax = _new_fig(f"{st['label']}: {METRIC_LABEL.get(metric, metric)} trên val theo {p}")
    ax.plot(g.index, g.values, color=st["color"], marker=st["marker"], linewidth=2, markersize=6)
    if len(g):
        ax.scatter([g.idxmax()], [g.max()], s=120, facecolors="none", edgecolors=INK, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(p)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _apply_style(ax)
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tổng hợp kết quả tune và chọn siêu tham số.")
    ap.add_argument("--root", default="results")
    ap.add_argument("--protocol", default="tuning")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--allow-mixed-hosts", action="store_true")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    df = load_tuning(
        args.root, args.dataset, args.protocol, allow_mixed_hosts=args.allow_mixed_hosts
    )
    if df.empty:
        log.error("Không có kết quả tune trong %s/%s/%s", args.root, args.protocol, args.dataset)
        return 1
    tables = Path(args.root) / "tables" / args.protocol / args.dataset
    figs = Path(args.root) / "figures" / args.protocol / args.dataset
    tables.mkdir(parents=True, exist_ok=True)

    best = best_configs(df, args.metric)
    best.to_csv(tables / "best.csv", index=False)
    for model in sorted(df["model"].unique()):
        grid_table(df, model, args.metric).to_csv(tables / f"grid_{model}.csv", index=False)
        n_params = len(varying_params(df[df["model"] == model]))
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
            "%s: điểm tốt nhất nằm ở mép lưới của %s → mở rộng lưới theo hướng đó rồi tune lại",
            r["model"],
            r["at_edge"],
        )
    log.info("Đã ghi %s và %s", tables, figs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
