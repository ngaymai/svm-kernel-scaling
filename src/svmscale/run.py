"""Single entry point for running experiments.

    python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
    python -m svmscale.run experiment=covtype_rbf_svm dry_run=true
    python -m svmscale.run -m "model.hparams.C=1,4,16" protocol=tuning
    python -m svmscale.run model=logreg --cfg job        # only print the composed config

One run = one (dataset, model) pair: compose config -> validate -> build (n, seed) jobs, skip
finished ones -> run in parallel with a timeout -> append one row per finished job to
``<paths.results>/<protocol>/<dataset>/<model>.csv``. Details: docs/architecture.md, section 3.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from svmscale.config import config_dir, config_hash, load
from svmscale.data.splits import load_meta
from svmscale.experiment.executor import default_threads_per_job, execute
from svmscale.experiment.jobs import Job, describe, plan, resolve_n_grid
from svmscale.models.builder import source_hash
from svmscale.tracking.env import save_snapshot, snapshot
from svmscale.tracking.results import ResultStore, preds_path, result_path
from svmscale.utils.issues import ConfigError
from svmscale.utils.logging import get_logger, setup_logging

log = get_logger("svmscale.run")


def _uses_gamma(steps: list[dict[str, Any]]) -> bool:
    return any("gamma" in s for s in steps)


def run(plain: dict[str, Any]) -> int:
    """Run a validated config. Returns the exit code (0: every job ok or already done)."""
    ds, model, proto = plain["dataset"], plain["model"], plain["protocol"]
    paths = plain["paths"]
    pre_steps, model_steps = plain["preprocess"]["steps"], model["steps"]

    try:
        meta = load_meta(ds["name"], paths["data"])
    except FileNotFoundError as e:
        log.error("%s", e)
        return 2
    pool_size = meta["sizes"]["pool"]
    ref = ds.get("split_sha256")
    if ref and meta["split_sha256"] != ref:
        log.error(
            "%s: the local split (%s...) differs from split_sha256 in configs/dataset/%s.yaml "
            "(%s...). Results would not be comparable; run "
            "python -m svmscale.data.prepare --dataset %s --verify",
            ds["name"],
            meta["split_sha256"][:12],
            ds["name"],
            ref[:12],
            ds["name"],
        )
        return 2

    n_values, dropped = resolve_n_grid(proto["n_grid"], pool_size)
    if dropped:
        log.info("Dropping n=%s: larger than the pool (%d samples)", dropped, pool_size)

    c_hash = config_hash(plain)
    s_hash = source_hash(pre_steps, model_steps)
    store = ResultStore(result_path(paths["results"], proto["name"], ds["name"], model["name"]))
    todo, all_jobs = plan(
        config_hash=c_hash,
        src_hash=s_hash,
        split_part=proto["split_part"],
        n_values=n_values,
        seeds=proto["seeds"],
        done=store.done_keys(retry_timeouts=plain["retry_timeouts"]),
        rerun=plain["rerun"],
        max_seeds=model.get("max_seeds"),
        deterministic=bool(model.get("deterministic", False)),
        pool_size=pool_size,
    )
    log.info(
        "%s / %s / %s (%s) → %s",
        proto["name"],
        ds["name"],
        model["name"],
        model["params_status"],
        store.path,
    )
    if plain["dry_run"]:
        print(describe(all_jobs, todo))
        return 0
    if not todo:
        log.info("Every job already has a result. Add rerun=true to run again.")
        return 0

    other_hosts = store.hosts() - {plain["host_label"]}
    if other_hosts:
        log.warning(
            "%s already has results from other machines %s. Time and memory are not comparable "
            "across machines; keep one machine per results directory.",
            store.path,
            sorted(other_hosts),
        )

    snap = snapshot(host_label=plain["host_label"])
    env_path = save_snapshot(snap, Path(paths["results"]) / "env")
    git = snap["git"]
    if git["dirty"]:
        log.warning("Repo has uncommitted changes: results cannot be tied to an exact commit.")

    gamma = ds["gamma"] if _uses_gamma(model_steps) else None
    common = {
        "protocol": proto["name"],
        "dataset": ds["name"],
        "model": model["name"],
        "params_status": model["params_status"],
        "config_hash": c_hash,
        "src_hash": s_hash,
        "preprocess": plain["preprocess"]["name"],
        "C": model["hparams"].get("C"),
        "gamma": gamma,
        "host": plain["host_label"],
        "n_workers": plain["n_workers"],
        "threads_per_job": plain["threads_per_job"] or default_threads_per_job(plain["n_workers"]),
        "timeout_s": proto["timeout_s"],
        "git_commit": (git["commit"] or "")[:12] + ("-dirty" if git["dirty"] else ""),
        "env_file": env_path.name,
        "hparams": json.dumps(dict(model["hparams"]), sort_keys=True, default=str),
    }

    def make_payload(job: Job) -> dict[str, Any]:
        preds = None
        if plain["save_predictions"] and proto["split_part"] == "test":
            preds = str(
                preds_path(
                    paths["results"],
                    proto["name"],
                    ds["name"],
                    model["name"],
                    c_hash,
                    job.n_train,
                    job.seed,
                )
            )
        return {
            "dataset": ds["name"],
            "data_root": paths["data"],
            "split_part": proto["split_part"],
            "n_train": job.n_train,
            "seed": job.seed,
            "preprocess_steps": pre_steps,
            "model_steps": model_steps,
            "preds_path": preds,
        }

    def on_result(job: Job, result: dict[str, Any]) -> None:
        row = {
            **common,
            **result,
            "key": job.key,
            "n_train": job.n_train,
            "seed": job.seed,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if row.get("D_or_m") is None:
            row["D_or_m"] = model["hparams"].get("n_components")
        store.append(row)

    summary = execute(
        todo,
        make_payload,
        on_result,
        n_workers=plain["n_workers"],
        timeout_s=proto["timeout_s"],
        threads_per_job=plain["threads_per_job"],
    )
    log.info("Done: %s. Results: %s", summary, store.path)
    return 1 if summary.counts.get("error") else 0


@hydra.main(config_path=str(config_dir()), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging("INFO")
    try:
        plain, warnings = load(cfg)
    except ConfigError as e:
        log.error("%s", e)
        if _is_multirun():
            log.error("Skipping this run of the sweep; continuing with the next one.")
            return
        sys.exit(2)
    for w in warnings:
        log.warning("%s", w)
    code = run(plain)
    if code and not _is_multirun():
        sys.exit(code)
    if code:
        # In a sweep (-m), exiting would abort the remaining runs: report and carry on.
        log.error(
            "Some jobs failed (exit code %d); continuing with the next run of the sweep.", code
        )


def _is_multirun() -> bool:
    """True inside a Hydra sweep (``-m``), where sys.exit would stop every later run."""
    from hydra.core.hydra_config import HydraConfig
    from hydra.types import RunMode

    try:
        return HydraConfig.get().mode == RunMode.MULTIRUN
    except ValueError:  # HydraConfig not set (called outside @hydra.main)
        return False


if __name__ == "__main__":
    main()
