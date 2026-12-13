"""Load, validate and hash Hydra configs.

``run.py`` uses ``@hydra.main`` with ``config_dir()``; tests and other tools use ``compose`` to
get the same config without a command line. After composition the config becomes a plain dict
(``to_plain``): lower layers do not depend on Hydra, and plain dicts can be pickled and sent to
child processes.

Minimal schema of each group: ``REQUIRED`` (matches ``docs/architecture.md``, section 5).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from svmscale.models import builder
from svmscale.utils.hashing import stable_hash
from svmscale.utils.issues import ConfigError, Issue, errors

REQUIRED: dict[str, list[str]] = {
    "paths": ["root", "data", "results", "checkpoints"],
    "dataset": ["name", "split_type", "split_seed", "val_size", "gamma"],
    "preprocess": ["name", "steps"],
    "model": ["name", "params_status", "hparams", "steps"],
    "protocol": ["name", "split_part", "n_grid", "seeds", "timeout_s"],
}
TOP_LEVEL: list[str] = [
    "host_label",
    "n_workers",
    "threads_per_job",
    "rerun",
    "retry_timeouts",
    "dry_run",
    "save_predictions",
]
# Dataset keys that define the data a job sees (the split); gamma reaches the hash only
# through the model steps that use it.
SPLIT_KEYS = ("name", "split_type", "split_seed", "val_size", "test_size", "loader_options")

_HPARAM_REF = re.compile(r"\$\{model\.hparams\.([A-Za-z0-9_]+)")
_DATASET_GAMMA_REF = "${dataset.gamma}"


def config_dir() -> Path:
    """The ``configs/`` directory: ``SVMSCALE_CONFIG_DIR`` if set, else ``./configs``, else the
    ``configs/`` folder of the repo that contains the package (``pip install -e .``)."""
    env = os.environ.get("SVMSCALE_CONFIG_DIR")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd() / "configs"
    if (cwd / "config.yaml").exists():
        return cwd.resolve()
    return (Path(__file__).resolve().parents[2] / "configs").resolve()


def compose(overrides: Iterable[str] = (), directory: str | Path | None = None) -> DictConfig:
    """Compose the config exactly as ``python -m svmscale.run <overrides>`` would."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(Path(directory or config_dir()).resolve()), version_base="1.3"
    ):
        return hydra_compose(config_name="config", overrides=list(overrides))


def to_plain(cfg: DictConfig) -> dict[str, Any]:
    """Plain dict with every ``${...}`` resolved, ``hydra`` dropped and absolute paths."""
    plain = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(plain, dict)
    plain.pop("hydra", None)
    paths = plain.get("paths")
    if isinstance(paths, dict):
        plain["paths"] = {k: str(Path(v).resolve()) for k, v in paths.items()}
    return plain


def config_hash(plain: Mapping[str, Any]) -> str:
    """Hash of what determines a job's result: the data split, the preprocessing steps and the
    model steps, all with ``${...}`` resolved.

    Deliberately excluded, because they do not change what is fitted:
    - ``protocol`` (it only decides which (n, seed) jobs run);
    - descriptive keys: ``model.name``, ``params_status``, ``search_space``, ``hparams`` (their
      values are already inside the steps), ``dataset.gamma_status``, ``n_features``...;
    - ``dataset.gamma`` itself: it enters through the steps of kernel models only, so retuning
      gamma does not invalidate the linear baselines.
    """
    ds = plain["dataset"]
    return stable_hash(
        {
            "split": {k: ds.get(k) for k in SPLIT_KEYS},
            "preprocess": plain["preprocess"]["steps"],
            "model": plain["model"]["steps"],
        }
    )


# --------------------------------------------------------------------------- validation


def _schema_issues(plain: Mapping[str, Any]) -> list[Issue]:
    issues = []
    for group, keys in REQUIRED.items():
        section = plain.get(group)
        if not isinstance(section, Mapping):
            issues.append(
                Issue("error", group, "missing config group", f"select it with {group}=<name>")
            )
            continue
        for k in keys:
            if k not in section:
                issues.append(Issue("error", f"{group}.{k}", "missing required key"))
    model = plain.get("model")
    if isinstance(model, Mapping):
        ms = model.get("max_seeds")
        if ms is not None and (not isinstance(ms, int) or isinstance(ms, bool) or ms < 1):
            issues.append(Issue("error", "model.max_seeds", f"must be null or >= 1, got {ms!r}"))
        if not isinstance(model.get("deterministic", False), bool):
            issues.append(Issue("error", "model.deterministic", "must be true or false"))
    for k in TOP_LEVEL:
        if k not in plain:
            issues.append(Issue("error", k, "missing top-level key (configs/config.yaml)"))
    if issues:
        return issues

    model, proto, ds = plain["model"], plain["protocol"], plain["dataset"]
    if model["params_status"] not in ("default", "tuned"):
        issues.append(Issue("error", "model.params_status", "must be 'default' or 'tuned'"))
    if proto["split_part"] not in ("test", "val"):
        issues.append(Issue("error", "protocol.split_part", "must be 'test' or 'val'"))
    if not proto["seeds"]:
        issues.append(Issue("error", "protocol.seeds", "empty"))
    if not proto["n_grid"]:
        issues.append(Issue("error", "protocol.n_grid", "empty"))
    for n in proto["n_grid"] or []:
        if n is not None and (not isinstance(n, int) or n < 1):
            issues.append(
                Issue(
                    "error",
                    "protocol.n_grid",
                    f"invalid value {n!r}",
                    "an integer >= 1 or null",
                )
            )
    if not isinstance(plain["n_workers"], int) or plain["n_workers"] < 1:
        issues.append(Issue("error", "n_workers", "must be an integer >= 1"))
    tpj = plain["threads_per_job"]
    if tpj is not None and (not isinstance(tpj, int) or tpj < 1):
        issues.append(Issue("error", "threads_per_job", "must be null or an integer >= 1"))
    if ds.get("gamma") is not None and ds["gamma"] <= 0:
        issues.append(Issue("error", "dataset.gamma", "must be > 0"))
    return issues


def _hparam_issues(raw_model: Mapping[str, Any], plain: Mapping[str, Any]) -> list[Issue]:
    """An hparam that no step uses is almost certainly a typo."""
    steps_text = str(raw_model.get("steps"))
    used = set(_HPARAM_REF.findall(steps_text))
    issues = []
    for name in plain["model"]["hparams"] or {}:
        if name not in used:
            close = [u for u in used if u.lower() == name.lower()] or sorted(used)
            issues.append(
                Issue(
                    "error",
                    f"model.hparams.{name}",
                    "no step uses this parameter (typo?)",
                    f"hparams in use: {', '.join(close) or '(none)'}",
                )
            )
    if (
        plain["model"]["params_status"] == "tuned"
        and _DATASET_GAMMA_REF in steps_text
        and plain["dataset"].get("gamma_status") != "tuned"
    ):
        issues.append(
            Issue(
                "warning",
                "dataset.gamma",
                "the model is marked tuned but the dataset gamma is still the default",
                "tune gamma, then set gamma_status: tuned in configs/dataset/<dataset>.yaml",
            )
        )
    return issues


def validate(cfg: DictConfig) -> list[Issue]:
    """All errors and warnings of a composed config. Runs and fits nothing."""
    try:
        plain = to_plain(cfg)
    except Exception as e:  # unresolvable ${...} or missing mandatory value
        return [Issue("error", "config", f"cannot resolve: {e}")]
    issues = _schema_issues(plain)
    if errors(issues):
        return issues
    raw_model = OmegaConf.to_container(cfg.model, resolve=False)
    issues += _hparam_issues(raw_model, plain)
    issues += builder.validate(plain)
    return issues


def load(cfg: DictConfig) -> tuple[dict[str, Any], list[Issue]]:
    """Validate and return ``(plain dict, warnings)``; raise ``ConfigError`` on any error."""
    issues = validate(cfg)
    if errors(issues):
        raise ConfigError(issues)
    return to_plain(cfg), issues
