"""Kiểm định thống kê giữa các mô hình (playbook §7). Chỉ đọc kết quả, không train.

    python -m svmscale.analysis.stats --protocol scaling --dataset covtype --reference rbf_svm

Hai phép kiểm định, chọn theo dữ liệu có sẵn:
- **McNemar** trên dự đoán của cùng tập test, một seed (mặc định seed 0). Dùng được cả khi mô
  hình đắt (SVC) chỉ chạy 1–3 seed.
- **Paired t-test** trên accuracy theo seed (cặp theo seed). Chỉ chạy khi có **ít nhất 5 seed**
  chung; với 3 seed, kiểm định không đủ độ tin cậy (và Wilcoxon với 3 seed không bao giờ đạt
  p < 0,05).

Mỗi phép kiểm định có hiệu chỉnh Holm–Bonferroni trên toàn bộ các so sánh trong bảng, và luôn
kèm effect size: chênh lệch accuracy với khoảng tin cậy 95%.

Bảng kết quả được ghi vào ``<root>/tables/<protocol>/<dataset>/compare_<reference>.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from svmscale.analysis.load import load_results
from svmscale.data.splits import load_part
from svmscale.tracking.results import preds_path
from svmscale.utils.logging import get_logger, setup_logging

log = get_logger("svmscale.analysis.stats")

MIN_SEEDS_TTEST = 5
Z95 = 1.959963984540054


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """McNemar cho hai bộ phân loại trên cùng tập test.

    ``b``: A đúng, B sai; ``c``: A sai, B đúng. Dùng kiểm định chính xác (nhị thức) khi
    ``b + c < 25``, ngược lại dùng chi-bình phương có hiệu chỉnh liên tục.
    Effect size: ``acc_A - acc_B = (b - c) / n`` với khoảng tin cậy Wald cho hiệu hai tỉ lệ
    ghép cặp.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a, pred_b phải cùng độ dài")
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n = len(y_true)
    table = [[int(np.sum(ok_a & ok_b)), b], [c, int(np.sum(~ok_a & ~ok_b))]]
    exact = (b + c) < 25
    res = mcnemar(table, exact=exact, correction=not exact)
    diff = (b - c) / n
    var = max((b + c) - (b - c) ** 2 / n, 0.0) / n**2
    half = Z95 * np.sqrt(var)
    return {
        "n_test": n,
        "b": b,
        "c": c,
        "acc_a": float(ok_a.mean()),
        "acc_b": float(ok_b.mean()),
        "diff": diff,
        "ci_low": diff - half,
        "ci_high": diff + half,
        "pvalue": float(res.pvalue),
        "exact": exact,
    }


def paired_ttest(acc_a: np.ndarray, acc_b: np.ndarray) -> dict[str, float]:
    """Paired t-test trên accuracy ghép theo seed, kèm khoảng tin cậy 95% của chênh lệch."""
    from scipy import stats

    acc_a, acc_b = np.asarray(acc_a, float), np.asarray(acc_b, float)
    d = acc_a - acc_b
    k = len(d)
    if k < 2:
        raise ValueError("cần ít nhất 2 cặp")
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(k))
    if se == 0:
        pvalue = 1.0 if mean == 0 else 0.0
        half = 0.0
    else:
        pvalue = float(stats.ttest_rel(acc_a, acc_b).pvalue)
        half = float(stats.t.ppf(0.975, k - 1) * se)
    return {
        "n_seeds": k,
        "diff": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "pvalue": pvalue,
    }


def holm(pvalues: pd.Series) -> pd.Series:
    """Hiệu chỉnh Holm–Bonferroni; giá trị trống giữ nguyên trống."""
    from statsmodels.stats.multitest import multipletests

    out = pd.Series(np.nan, index=pvalues.index)
    mask = pvalues.notna()
    if mask.any():
        out[mask] = multipletests(pvalues[mask].to_numpy(), method="holm")[1]
    return out


def compare_to_reference(
    df: pd.DataFrame,
    reference: str,
    *,
    results_root: str | Path,
    data_root: str | Path,
    protocol: str,
    dataset: str,
    mcnemar_seed: int = 0,
) -> pd.DataFrame:
    """So sánh mọi mô hình với ``reference`` ở từng n mà cả hai cùng có kết quả ok."""
    ok = df[df["status"] == "ok"]
    if reference not in set(ok["model"]):
        raise ValueError(f"Mô hình tham chiếu '{reference}' không có kết quả ok")
    y_true = None
    rows = []
    ref = ok[ok["model"] == reference]
    for model in sorted(set(ok["model"]) - {reference}):
        other = ok[ok["model"] == model]
        for n in sorted(set(ref["n_train"]) & set(other["n_train"])):
            row: dict[str, object] = {"model": model, "reference": reference, "n_train": int(n)}
            a = other[other["n_train"] == n].set_index("seed")["acc"]
            r = ref[ref["n_train"] == n].set_index("seed")["acc"]
            seeds = sorted(set(a.index) & set(r.index))
            row["seeds_common"] = len(seeds)
            if len(seeds) >= MIN_SEEDS_TTEST:
                t = paired_ttest(a[seeds].to_numpy(), r[seeds].to_numpy())
                row.update({f"ttest_{k}": v for k, v in t.items() if k != "n_seeds"})

            pa = preds_path(results_root, protocol, dataset, model, int(n), mcnemar_seed)
            pr = preds_path(results_root, protocol, dataset, reference, int(n), mcnemar_seed)
            if pa.exists() and pr.exists():
                if y_true is None:
                    y_true = np.asarray(load_part(dataset, "test", data_root, mmap=False)[1])
                m = mcnemar_test(y_true, np.load(pa), np.load(pr))
                row.update({f"mcnemar_{k}": v for k, v in m.items()})
            rows.append(row)

    table = pd.DataFrame(rows)
    for test in ("mcnemar", "ttest"):
        col = f"{test}_pvalue"
        if col in table:
            table[f"{test}_pvalue_holm"] = holm(table[col])
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm định thống kê so với một mô hình tham chiếu.")
    ap.add_argument("--root", default="results", help="thư mục kết quả (mặc định: results)")
    ap.add_argument("--data", default="data", help="thư mục dữ liệu (mặc định: data)")
    ap.add_argument("--protocol", default="scaling")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default="rbf_svm", help="mô hình tham chiếu")
    ap.add_argument("--mcnemar-seed", type=int, default=0)
    ap.add_argument("--include-default", action="store_true")
    ap.add_argument("--allow-mixed-hosts", action="store_true")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    df = load_results(
        args.root,
        args.protocol,
        args.dataset,
        include_default=args.include_default,
        allow_mixed_hosts=args.allow_mixed_hosts,
    )
    if df.empty:
        log.error("Không có kết quả.")
        return 1
    table = compare_to_reference(
        df,
        args.reference,
        results_root=args.root,
        data_root=args.data,
        protocol=args.protocol,
        dataset=args.dataset,
        mcnemar_seed=args.mcnemar_seed,
    )
    out = Path(args.root) / "tables" / args.protocol / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"compare_{args.reference}.csv"
    table.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))
    log.info("Đã ghi %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
