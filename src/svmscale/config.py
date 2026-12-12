"""Nạp, kiểm tra và băm config Hydra.

``run.py`` dùng ``@hydra.main`` với ``config_dir()``; test và công cụ khác dùng ``compose`` để
lấy cùng một config mà không cần dòng lệnh. Sau khi ghép, config được chuyển sang dict thường
(``to_plain``) trước khi đi tiếp: các tầng bên dưới không phụ thuộc Hydra, và dict thường
pickle được để gửi sang tiến trình con.

Schema tối thiểu của từng nhóm: ``REQUIRED`` (khớp ``docs/architecture.md`` mục 5).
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
    "dry_run",
    "save_predictions",
]
HASHED_GROUPS = ("dataset", "preprocess", "model")

_HPARAM_REF = re.compile(r"\$\{model\.hparams\.([A-Za-z0-9_]+)")
_DATASET_GAMMA_REF = "${dataset.gamma}"


def config_dir() -> Path:
    """Thư mục ``configs/``: biến môi trường ``SVMSCALE_CONFIG_DIR``, rồi ``./configs``, rồi
    thư mục ``configs/`` của repo chứa package (khi cài ``pip install -e .``)."""
    env = os.environ.get("SVMSCALE_CONFIG_DIR")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd() / "configs"
    if (cwd / "config.yaml").exists():
        return cwd.resolve()
    return (Path(__file__).resolve().parents[2] / "configs").resolve()


def compose(overrides: Iterable[str] = (), directory: str | Path | None = None) -> DictConfig:
    """Ghép config như khi chạy ``python -m svmscale.run <overrides>``."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(Path(directory or config_dir()).resolve()), version_base="1.3"
    ):
        return hydra_compose(config_name="config", overrides=list(overrides))


def to_plain(cfg: DictConfig) -> dict[str, Any]:
    """Dict thường, đã giải mọi ``${...}``, bỏ khóa ``hydra``, đường dẫn thành tuyệt đối."""
    plain = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(plain, dict)
    plain.pop("hydra", None)
    paths = plain.get("paths")
    if isinstance(paths, dict):
        plain["paths"] = {k: str(Path(v).resolve()) for k, v in paths.items()}
    return plain


def config_hash(plain: Mapping[str, Any]) -> str:
    """Hash phần quyết định kết quả của một job: dataset + preprocess + model.

    ``protocol`` không nằm trong hash vì nó chỉ quyết định chạy những job nào (n, seed),
    không đổi kết quả của từng job.
    """
    return stable_hash({g: plain[g] for g in HASHED_GROUPS})


# --------------------------------------------------------------------------- kiểm tra


def _schema_issues(plain: Mapping[str, Any]) -> list[Issue]:
    issues = []
    for group, keys in REQUIRED.items():
        section = plain.get(group)
        if not isinstance(section, Mapping):
            issues.append(Issue("error", group, "thiếu nhóm config", f"chọn bằng {group}=<tên>"))
            continue
        for k in keys:
            if k not in section:
                issues.append(Issue("error", f"{group}.{k}", "thiếu khóa bắt buộc"))
    for k in TOP_LEVEL:
        if k not in plain:
            issues.append(Issue("error", k, "thiếu khóa cấp gốc (configs/config.yaml)"))
    if issues:
        return issues

    model, proto, ds = plain["model"], plain["protocol"], plain["dataset"]
    if model["params_status"] not in ("default", "tuned"):
        issues.append(Issue("error", "model.params_status", "phải là 'default' hoặc 'tuned'"))
    if proto["split_part"] not in ("test", "val"):
        issues.append(Issue("error", "protocol.split_part", "phải là 'test' hoặc 'val'"))
    if not proto["seeds"]:
        issues.append(Issue("error", "protocol.seeds", "rỗng"))
    if not proto["n_grid"]:
        issues.append(Issue("error", "protocol.n_grid", "rỗng"))
    for n in proto["n_grid"] or []:
        if n is not None and (not isinstance(n, int) or n < 1):
            issues.append(
                Issue(
                    "error",
                    "protocol.n_grid",
                    f"giá trị {n!r} không hợp lệ",
                    "số nguyên >= 1 hoặc null",
                )
            )
    if not isinstance(plain["n_workers"], int) or plain["n_workers"] < 1:
        issues.append(Issue("error", "n_workers", "phải là số nguyên >= 1"))
    tpj = plain["threads_per_job"]
    if tpj is not None and (not isinstance(tpj, int) or tpj < 1):
        issues.append(Issue("error", "threads_per_job", "phải là null hoặc số nguyên >= 1"))
    if ds.get("gamma") is not None and ds["gamma"] <= 0:
        issues.append(Issue("error", "dataset.gamma", "phải > 0"))
    return issues


def _hparam_issues(raw_model: Mapping[str, Any], plain: Mapping[str, Any]) -> list[Issue]:
    """hparams nào không được bước nào dùng thì gần như chắc chắn là gõ sai tên."""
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
                    "không bước nào dùng tham số này (gõ sai tên?)",
                    f"các hparams được dùng: {', '.join(close) or '(không có)'}",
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
                "mô hình ghi tuned nhưng γ của dataset vẫn là giá trị mặc định",
                "tune γ rồi đặt gamma_status: tuned trong configs/dataset/<dataset>.yaml",
            )
        )
    return issues


def validate(cfg: DictConfig) -> list[Issue]:
    """Mọi lỗi và cảnh báo của một config đã ghép. Không chạy hay fit gì."""
    try:
        plain = to_plain(cfg)
    except Exception as e:  # ${...} không giải được, giá trị bắt buộc bị thiếu
        return [Issue("error", "config", f"không giải được: {e}")]
    issues = _schema_issues(plain)
    if errors(issues):
        return issues
    raw_model = OmegaConf.to_container(cfg.model, resolve=False)
    issues += _hparam_issues(raw_model, plain)
    issues += builder.validate(plain)
    return issues


def load(cfg: DictConfig) -> tuple[dict[str, Any], list[Issue]]:
    """Kiểm tra rồi trả ``(dict thường, cảnh báo)``. Có lỗi thì ném ``ConfigError``."""
    issues = validate(cfg)
    if errors(issues):
        raise ConfigError(issues)
    return to_plain(cfg), issues
