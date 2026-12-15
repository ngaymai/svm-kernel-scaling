"""Results store: one CSV row per job, append-only.

Location: ``<paths.results>/<protocol>/<dataset>/<model>.csv``. One file per model, so two people
running different models never edit the same file.

Only the **main process** (executor) writes; child processes send results back through a pipe.
Each row is flushed and ``fsync``-ed immediately, so a crash loses only the running jobs.

Columns are fixed in ``SCHEMA``. New columns are only ever appended at the end: a file whose
header is a prefix of ``SCHEMA`` is upgraded in place (new columns left empty). Any other header
difference is refused with ``SchemaMismatchError``.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA: list[str] = [
    # job identity
    "key",  # hash(config_hash, src_hash, n_train, seed): skip key for finished jobs
    "protocol",
    "dataset",
    "model",
    "params_status",  # default | tuned
    "config_hash",  # hash of the resolved dataset + preprocess + model
    "src_hash",  # hash of custom model code ("" for library models only)
    "preprocess",
    "n_train",
    "seed",
    # main parameters, copied out for filtering and plotting
    "D_or_m",
    "C",
    "gamma",
    # results
    "status",  # ok | timeout | skipped | skipped_oom_budget | error | pretrained
    "error",  # shortened error message when status is not ok
    "acc",
    "macro_f1",
    "balanced_acc",
    "t_fit_s",
    "t_fit_reported_s",  # only when status=pretrained
    "t_fit_cpu_s",
    "t_pred_s",
    "peak_mem_mb",  # peak of the whole job (fit + predict)
    "baseline_mem_mb",
    "n_sv",
    "n_params",
    "model_bytes",
    "n_iter",
    "converged",
    "kernel_err_fro",  # experiment E2 only
    "kernel_err_max",
    # environment
    "host",
    "n_workers",
    "git_commit",
    "env_file",
    "timestamp",
    # added after the first results: old files are upgraded in place (see ResultStore)
    "peak_fit_mem_mb",  # peak at the end of fit: the training memory, used for figure F3
    "threads_per_job",  # BLAS threads the job ran with: fit times are compared at equal threads
    "timeout_s",  # time limit for fit and for predict when the job ran
    "hparams",  # JSON of model.hparams: identifies configurations whose parameters have no column
]

log = logging.getLogger(__name__)

DONE_STATUSES = frozenset({"ok", "timeout", "skipped", "skipped_oom_budget", "pretrained"})
"""Jobs with one of these statuses count as finished and are not rerun.
``error`` is not included: running again retries failed jobs. Timed-out and skipped jobs are
retried only with ``retry_timeouts=true`` (see ``ResultStore.done_keys``)."""
RETRYABLE_STATUSES = frozenset({"timeout", "skipped"})


class SchemaMismatchError(RuntimeError):
    """An existing CSV file has a header different from ``SCHEMA``."""


def result_path(root: str | Path, protocol: str, dataset: str, model: str) -> Path:
    return Path(root) / protocol / dataset / f"{model}.csv"


def preds_path(
    root: str | Path,
    protocol: str,
    dataset: str,
    model: str,
    config_hash: str,
    n_train: int,
    seed: int,
) -> Path:
    """Where a job's test predictions are saved (for McNemar tests without retraining).

    The name includes ``config_hash``, so an untuned and a tuned run, or two ablation variants,
    of the same model never overwrite each other's predictions.
    """
    name = f"{model}_{config_hash[:10]}_n{n_train}_s{seed}.npy"
    return Path(root) / "preds" / protocol / dataset / name


def save_predictions(path: str | Path, y_pred: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(y_pred, dtype=np.int16))


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else repr(float(v))
    if isinstance(v, np.integer):
        return str(int(v))
    return str(v)


class ResultStore:
    """One results CSV file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists() and self.path.stat().st_size > 0:
            header = self._read_header()
            if header != SCHEMA and header == SCHEMA[: len(header)]:
                self._upgrade(len(header))
            elif header != SCHEMA:
                missing = [c for c in SCHEMA if c not in header]
                extra = [c for c in header if c not in SCHEMA]
                raise SchemaMismatchError(
                    f"{self.path} has a header that differs from the current SCHEMA "
                    f"(missing {missing}, extra {extra}). Migrate the old file to the new "
                    "schema or write new results to another directory."
                )

    def _upgrade(self, n_old: int) -> None:
        """Append the missing trailing columns (empty) to every row, then replace the file."""
        with self.path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        pad = [""] * (len(SCHEMA) - n_old)
        tmp = self.path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(SCHEMA)
            writer.writerows(r + pad for r in rows)
        os.replace(tmp, self.path)
        log.info("Upgraded %s to the current schema (+%s)", self.path, SCHEMA[n_old:])

    def _read_header(self) -> list[str]:
        with self.path.open(newline="", encoding="utf-8") as f:
            return next(csv.reader(f), [])

    def rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def done_keys(self, retry_timeouts: bool = False) -> set[str]:
        """Keys of finished jobs (status in ``DONE_STATUSES``).

        With ``retry_timeouts``, timed-out and skipped jobs are not counted as finished, unless a
        later row of the same job is ok: raising ``timeout_s`` and running again retries them.
        """
        latest: dict[str, str] = {}
        for r in self.rows():
            latest[r["key"]] = r.get("status", "")
        done = {k for k, s in latest.items() if s in DONE_STATUSES}
        if retry_timeouts:
            done -= {k for k, s in latest.items() if s in RETRYABLE_STATUSES}
        return done

    def hosts(self) -> set[str]:
        return {r["host"] for r in self.rows() if r.get("host")}

    def append(self, row: Mapping[str, Any]) -> None:
        unknown = sorted(set(row) - set(SCHEMA))
        if unknown:
            raise KeyError(f"Columns not in SCHEMA: {unknown}")
        for required in ("key", "status"):
            if not row.get(required):
                raise ValueError(f"Missing required column '{required}'")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(SCHEMA)
            writer.writerow([_fmt(row.get(c)) for c in SCHEMA])
            f.flush()
            os.fsync(f.fileno())

    def extend(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for r in rows:
            self.append(r)
