"""Điểm vào duy nhất để chạy thí nghiệm.

    python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
    python -m svmscale.run experiment=covtype_rbf_svm dry_run=true
    python -m svmscale.run -m "model.hparams.C=1,4,16" protocol=tuning
    python -m svmscale.run model=logreg --cfg job        # chỉ in config đã ghép

Một lần chạy = một cặp (dataset, mô hình): ghép config → kiểm tra → sinh job (n, seed), bỏ job
đã có → chạy song song có timeout → mỗi job xong ghi ngay một dòng vào
``<paths.results>/<protocol>/<dataset>/<model>.csv``. Luồng chi tiết: docs/architecture.md mục 3.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from svmscale.config import config_dir, config_hash, load
from svmscale.data.splits import load_meta
from svmscale.experiment.executor import execute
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
    """Chạy một config đã kiểm tra. Trả về mã thoát (0: mọi job ok hoặc đã có)."""
    ds, model, proto = plain["dataset"], plain["model"], plain["protocol"]
    paths = plain["paths"]
    pre_steps, model_steps = plain["preprocess"]["steps"], model["steps"]

    try:
        meta = load_meta(ds["name"], paths["data"])
    except FileNotFoundError as e:
        log.error("%s", e)
        return 2
    pool_size = meta["sizes"]["pool"]

    n_values, dropped = resolve_n_grid(proto["n_grid"], pool_size)
    if dropped:
        log.info("Bỏ n=%s vì lớn hơn pool (%d mẫu)", dropped, pool_size)

    c_hash = config_hash(plain)
    s_hash = source_hash(pre_steps, model_steps)
    store = ResultStore(result_path(paths["results"], proto["name"], ds["name"], model["name"]))
    todo, all_jobs = plan(
        config_hash=c_hash,
        src_hash=s_hash,
        split_part=proto["split_part"],
        n_values=n_values,
        seeds=proto["seeds"],
        done=store.done_keys(),
        rerun=plain["rerun"],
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
        log.info("Mọi job đã có kết quả. Thêm rerun=true để chạy lại.")
        return 0

    other_hosts = store.hosts() - {plain["host_label"]}
    if other_hosts:
        log.warning(
            "%s đã có kết quả từ máy khác %s. Thời gian và bộ nhớ của các máy không so được với "
            "nhau; mỗi thư mục kết quả chỉ nên có một máy.",
            store.path,
            sorted(other_hosts),
        )

    snap = snapshot(host_label=plain["host_label"])
    env_path = save_snapshot(snap, Path(paths["results"]) / "env")
    git = snap["git"]
    if git["dirty"]:
        log.warning("Repo có thay đổi chưa commit: kết quả sẽ khó tái lập đúng commit này.")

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
        "git_commit": (git["commit"] or "")[:12] + ("-dirty" if git["dirty"] else ""),
        "env_file": env_path.name,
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
    log.info("Xong: %s. Kết quả: %s", summary, store.path)
    return 1 if summary.counts.get("error") else 0


@hydra.main(config_path=str(config_dir()), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging("INFO")
    try:
        plain, warnings = load(cfg)
    except ConfigError as e:
        log.error("%s", e)
        sys.exit(2)
    for w in warnings:
        log.warning("%s", w)
    code = run(plain)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
