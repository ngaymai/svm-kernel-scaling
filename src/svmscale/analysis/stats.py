"""Statistical tests between models. Reads results only; never trains.

    python -m svmscale.analysis.stats --protocol scaling --dataset covtype --reference rbf_svm

Two tests, depending on the available data:
- **McNemar** on predictions for the same test set at one seed (seed 0 by default). Works even
  when an expensive model (SVC) only has 1-3 seeds. The prediction files are the ones written by
  the exact rows being compared (matched by ``config_hash``); if seed 0 is not ``ok`` for either
  model at that n, McNemar is left empty for that n.
- **Paired t-test** on per-seed accuracy (paired by seed). Only with **at least 5 common seeds**;
  with 3 seeds the test is unreliable (and Wilcoxon with 3 seeds can never reach p < 0.05).

Every test is Holm-Bonferroni corrected across all comparisons in the table and always reports
an effect size: the accuracy difference with a 95% confidence interval.

The table is written to ``<root>/tables/<protocol>/<dataset>/compare_<reference>.csv``.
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
    """McNemar test for two classifiers on the same test set.

    ``b``: A right, B wrong; ``c``: A wrong, B right. Exact (binomial) test when ``b + c < 25``,
    otherwise chi-squared with continuity correction.
    Effect size: ``acc_A - acc_B = (b - c) / n`` with a Wald interval for paired proportions.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a and pred_b must have the same length")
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
    """Paired t-test on seed-paired accuracy, with a 95% CI of the difference."""
    from scipy import stats

    acc_a, acc_b = np.asarray(acc_a, float), np.asarray(acc_b, float)
    d = acc_a - acc_b
    k = len(d)
    if k < 2:
        raise ValueError("at least 2 pairs are required")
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
    """Holm-Bonferroni correction; missing values stay missing."""
    from statsmodels.stats.multitest import multipletests

    out = pd.Series(np.nan, index=pvalues.index)
    mask = pvalues.notna()
    if mask.any():
        out[mask] = multipletests(pvalues[mask].to_numpy(), method="holm")[1]
    return out


def _preds_for(
    rows: pd.DataFrame,
    results_root: str | Path,
    protocol: str,
    dataset: str,
    model: str,
    n: float,
    seed: int,
) -> Path | None:
    """Prediction file of the ok row (model, n, seed) in ``rows``; ``None`` if absent."""
    match = rows[(rows["n_train"] == n) & (rows["seed"] == seed)]
    if match.empty:
        return None
    path = preds_path(
        results_root, protocol, dataset, model, str(match.iloc[-1]["config_hash"]), int(n), seed
    )
    if not path.exists():
        log.warning("Missing predictions for %s n=%d seed=%d: %s", model, int(n), seed, path)
        return None
    return path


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
    """Compare every model with ``reference`` at each n where both have ok results."""
    ok = df[df["status"] == "ok"]
    if reference not in set(ok["model"]):
        raise ValueError(f"Reference model '{reference}' has no ok results")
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

            pa = _preds_for(other, results_root, protocol, dataset, model, n, mcnemar_seed)
            pr = _preds_for(ref, results_root, protocol, dataset, reference, n, mcnemar_seed)
            if pa is not None and pr is not None:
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
    ap = argparse.ArgumentParser(description="Statistical tests against a reference model.")
    ap.add_argument("--root", default="results", help="results directory (default: results)")
    ap.add_argument("--data", default="data", help="data directory (default: data)")
    ap.add_argument("--protocol", default="scaling")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default="rbf_svm", help="reference model")
    ap.add_argument("--mcnemar-seed", type=int, default=0)
    ap.add_argument("--include-default", action="store_true")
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
    if df.empty:
        log.error("No results.")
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
    log.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
