"""Load and filter results for analysis. Reads CSVs only; never trains.

Default filters (each one is logged, so readers know why a model is missing from a figure):
1. **One machine per directory** ``<protocol>/<dataset>/``: time and memory measured on
   different machines are not comparable. Several machines -> ``MixedHostsError``.
2. **Drop ``params_status=default``** (untuned parameters) unless ``include_default=True``.
3. **Keep only the latest configuration per model** (``config_hash`` of the newest row): after
   re-tuning, old results stay in the CSV but are not plotted.
4. **Keep only the latest row per job** (``rerun=true`` appends rows with the same key).
5. **One BLAS thread setting** across the kept rows: fit times of jobs run with different
   ``threads_per_job`` are not comparable -> ``MixedThreadsError``. Different ``n_workers``
   (parallel jobs, i.e. contention) are allowed but logged as a warning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from svmscale.tracking.results import SCHEMA
from svmscale.utils.logging import get_logger

log = get_logger(__name__)

NUMERIC = [
    "n_train",
    "seed",
    "D_or_m",
    "C",
    "gamma",
    "acc",
    "macro_f1",
    "balanced_acc",
    "t_fit_s",
    "t_fit_reported_s",
    "t_fit_cpu_s",
    "t_pred_s",
    "peak_mem_mb",
    "peak_fit_mem_mb",
    "baseline_mem_mb",
    "n_sv",
    "n_params",
    "model_bytes",
    "n_iter",
    "kernel_err_fro",
    "kernel_err_max",
    "n_workers",
    "threads_per_job",
    "timeout_s",
]


class MixedHostsError(RuntimeError):
    """A results directory contains data from several machines."""


class MixedThreadsError(RuntimeError):
    """The rows to compare were run with different numbers of BLAS threads per job."""


def results_dir(root: str | Path, protocol: str, dataset: str) -> Path:
    return Path(root) / protocol / dataset


def read_raw(root: str | Path, protocol: str, dataset: str) -> pd.DataFrame:
    """Every row of every CSV in the directory, unfiltered. Empty directory -> empty DataFrame."""
    folder = results_dir(root, protocol, dataset)
    frames = [
        pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""])
        for p in sorted(folder.glob("*.csv"))
    ]
    if not frames:
        return pd.DataFrame(columns=SCHEMA)
    df = pd.concat(frames, ignore_index=True)
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "converged" in df:
        df["converged"] = df["converged"].map({"true": True, "false": False})
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


def load_results(
    root: str | Path,
    protocol: str,
    dataset: str,
    *,
    include_default: bool = False,
    allow_mixed_hosts: bool = False,
    allow_mixed_threads: bool = False,
) -> pd.DataFrame:
    """Results filtered by the five rules in the module docstring."""
    df = read_raw(root, protocol, dataset)
    if df.empty:
        log.warning("No results in %s", results_dir(root, protocol, dataset))
        return df

    hosts = sorted(df["host"].dropna().unique())
    if len(hosts) > 1 and not allow_mixed_hosts:
        raise MixedHostsError(
            f"{results_dir(root, protocol, dataset)} has results from several machines {hosts}. "
            "Time and memory are not comparable across machines; use one results directory "
            "per machine (paths.results in configs/local/)."
        )

    if not include_default:
        dropped = sorted(df.loc[df["params_status"] == "default", "model"].unique())
        if dropped:
            log.info("Dropping untuned results (params_status=default): %s", dropped)
        df = df[df["params_status"] != "default"]

    df = df.sort_values("timestamp")
    latest_cfg = df.groupby("model")["config_hash"].last()
    old = df["config_hash"] != df["model"].map(latest_cfg)
    if old.any():
        log.info(
            "Dropping %d rows of older configurations (keeping the latest per model): %s",
            int(old.sum()),
            sorted(df.loc[old, "model"].unique()),
        )
    df = df[~old]
    df = df.drop_duplicates("key", keep="last").reset_index(drop=True)
    check_execution(df, results_dir(root, protocol, dataset), allow_mixed_threads)
    return df


def check_execution(df: pd.DataFrame, where: Path | str, allow_mixed_threads: bool = False) -> None:
    """Refuse rows run with different BLAS threads; warn when ``n_workers`` differs."""
    if "threads_per_job" not in df:
        return
    threads = df.groupby("model")["threads_per_job"].unique()
    values = sorted({float(v) for vs in threads for v in vs if pd.notna(v)})
    if df["threads_per_job"].isna().any():
        log.warning("%s: some rows do not record threads_per_job", where)
    if len(values) > 1:
        detail = {m: sorted(float(v) for v in vs if pd.notna(v)) for m, vs in threads.items()}
        msg = (
            f"{where}: rows ran with different BLAS threads per job {detail}. Fit times are not "
            "comparable; rerun with one threads_per_job (default 1)."
        )
        if not allow_mixed_threads:
            raise MixedThreadsError(msg)
        log.warning("%s", msg)
    if "n_workers" in df:
        workers = df.groupby("model")["n_workers"].unique()
        if len({float(v) for vs in workers for v in vs if pd.notna(v)}) > 1:
            log.warning(
                "%s: models ran with different numbers of parallel jobs %s: their fit times "
                "include different CPU contention",
                where,
                {m: sorted(float(v) for v in vs if pd.notna(v)) for m, vs in workers.items()},
            )


def summarize(df: pd.DataFrame, metric: str, statuses: tuple[str, ...] = ("ok",)) -> pd.DataFrame:
    """Mean, standard deviation and seed count of ``metric`` per (model, n).

    Uses ok jobs by default. Fit time can also use ``timeout`` rows (a predict timeout still
    has ``t_fit_s``); rows with an empty value are dropped.
    """
    ok = df[df["status"].isin(statuses) & df[metric].notna()]
    g = ok.groupby(["model", "n_train"])[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out.sort_values(["model", "n_train"]).reset_index(drop=True)


def timeouts(df: pd.DataFrame) -> pd.DataFrame:
    """(model, n) pairs with at least one timed-out job, with the number of timed-out seeds."""
    t = df[df["status"] == "timeout"]
    return t.groupby(["model", "n_train"]).size().rename("n_timeout").reset_index()


def machine_ram_gb(df: pd.DataFrame, root: str | Path) -> float | None:
    """RAM of the measuring machine, read from the snapshot referenced by ``env_file``."""
    files = df["env_file"].dropna().unique() if "env_file" in df else []
    for name in files:
        path = Path(root) / "env" / name
        if path.exists():
            return float(json.loads(path.read_text(encoding="utf-8"))["ram_gb"])
    return None
