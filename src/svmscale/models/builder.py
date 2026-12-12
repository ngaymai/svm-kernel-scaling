"""Dựng mô hình từ config.

Một mô hình là danh sách các bước; mỗi bước là một dict có ``_target_`` (đường dẫn class) và
các tham số. Bước tiền xử lý (``preprocess.steps``) đứng trước bước mô hình (``model.steps``),
tất cả ghép thành một ``sklearn.pipeline.Pipeline``.

Ba hàm công khai:
- ``build_pipeline``: dựng Pipeline, gán ``random_state = seed`` cho bước nào có tham số đó.
- ``validate``: dựng thử, không fit, trả về danh sách ``Issue`` dễ đọc.
- ``source_hash``: hash code của các class tự viết trong repo mà config dùng tới.

Hợp đồng của class tự viết: ``docs/integration_guide.md``, kịch bản C.
"""

from __future__ import annotations

import copy
import difflib
import importlib
import importlib.util
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from svmscale.utils.hashing import paths_hash
from svmscale.utils.issues import Issue

TARGET = "_target_"
PROJECT_PACKAGE = "svmscale"
SCALER_CLASSES = {
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "Normalizer",
    "QuantileTransformer",
    "PowerTransformer",
}


# --------------------------------------------------------------------------- tiện ích


def locate(path: str) -> type:
    """Import class theo đường dẫn ``gói.module.Class``."""
    module_path, _, name = path.rpartition(".")
    if not module_path:
        raise ImportError(f"'{path}' không phải đường dẫn đầy đủ dạng gói.module.Class")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, name)
    except AttributeError as e:
        raise ImportError(f"Module '{module_path}' không có '{name}'") from e


def _init_params(cls: type) -> tuple[set[str], bool]:
    """Tên tham số của ``__init__`` và việc có nhận ``**kwargs`` hay không."""
    sig = inspect.signature(cls.__init__)
    names = {n for n in sig.parameters if n != "self"}
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return names, var_kw


def _instantiate(spec: Any) -> Any:
    """Dựng đệ quy: dict có ``_target_`` thành object, list/tuple/dict thường giữ cấu trúc."""
    if isinstance(spec, Mapping):
        if TARGET in spec:
            cls = locate(spec[TARGET])
            kwargs = {k: _instantiate(v) for k, v in spec.items() if k != TARGET}
            return cls(**kwargs)
        return {k: _instantiate(v) for k, v in spec.items()}
    if isinstance(spec, (list, tuple)):
        items = [_instantiate(v) for v in spec]
        # ColumnTransformer cần các phần tử (tên, bộ biến đổi, cột) là tuple
        return tuple(items) if isinstance(spec, tuple) else items
    return spec


def _step_name(est: Any, used: set[str]) -> str:
    base = type(est).__name__.lower()
    name, k = base, 2
    while name in used:
        name, k = f"{base}{k}", k + 1
    used.add(name)
    return name


def _set_random_state(est: Any, seed: int) -> None:
    """Gán ``random_state = seed`` cho estimator và các estimator lồng bên trong (nếu có)."""
    if not hasattr(est, "get_params"):
        return
    params = est.get_params(deep=True)
    updates = {k: seed for k in params if k == "random_state" or k.endswith("__random_state")}
    if updates:
        est.set_params(**updates)


# --------------------------------------------------------------------------- dựng pipeline


def build_pipeline(
    preprocess_steps: Sequence[Mapping[str, Any]],
    model_steps: Sequence[Mapping[str, Any]],
    seed: int,
) -> Any:
    """Dựng ``Pipeline`` từ các bước, gán ``random_state = seed`` ở mọi chỗ có tham số này.

    Seed của thí nghiệm điều khiển mọi nguồn ngẫu nhiên của mô hình (ω của RFF, điểm mốc của
    Nyström, trọng số khởi tạo của MLP), playbook §2.4. Vì vậy ``random_state`` trong config,
    nếu có, cũng bị ghi đè; ``validate`` cảnh báo trường hợp này.
    """
    from sklearn.pipeline import Pipeline

    if not model_steps:
        raise ValueError("model.steps rỗng: cần ít nhất một bước có predict")
    used: set[str] = set()
    named = []
    for spec in [*preprocess_steps, *model_steps]:
        est = _instantiate(copy.deepcopy(dict(spec)))
        _set_random_state(est, seed)
        named.append((_step_name(est, used), est))
    return Pipeline(named)


# --------------------------------------------------------------------------- kiểm tra


def _check_step(spec: Any, where: str, *, is_last: bool, in_model: bool) -> list[Issue]:
    issues: list[Issue] = []
    if not isinstance(spec, Mapping) or TARGET not in spec:
        return [
            Issue(
                "error",
                where,
                "mỗi bước phải là một dict có khóa _target_",
                "ví dụ: - _target_: sklearn.svm.SVC",
            )
        ]
    target = spec[TARGET]
    where = f"{where} ({target})"
    try:
        cls = locate(target)
    except ImportError as e:
        hint = "kiểm tra chính tả; class tự viết phải nằm trong src/svmscale/models/<file>.py"
        return [Issue("error", where, f"không import được: {e}", hint)]

    names, var_kw = _init_params(cls)
    for key, value in spec.items():
        if key == TARGET:
            continue
        if not var_kw and key not in names:
            close = difflib.get_close_matches(key, sorted(names), n=1)
            hint = f"có phải ý bạn là '{close[0]}'?" if close else ""
            valid = ", ".join(sorted(names))
            issues.append(
                Issue("error", where, f"tham số '{key}' không tồn tại", hint or f"hợp lệ: {valid}")
            )
        if key == "gamma" and value is None:
            issues.append(
                Issue(
                    "error",
                    where,
                    "gamma đang là null",
                    "điền gamma trong configs/dataset/<dataset>.yaml",
                )
            )
        if key == "random_state":
            issues.append(
                Issue(
                    "warning",
                    where,
                    "random_state trong config sẽ bị ghi đè bằng seed của thí nghiệm",
                    "bỏ random_state khỏi config",
                )
            )
    if "seed" in names and "random_state" not in names:
        issues.append(
            Issue(
                "warning",
                where,
                "class có tham số 'seed' nhưng không có 'random_state': runner không gán "
                "được seed, mọi seed sẽ cho cùng kết quả",
                "đổi tên tham số thành random_state",
            )
        )
    if in_model and cls.__name__ in SCALER_CLASSES:
        issues.append(
            Issue(
                "warning",
                where,
                "bước chuẩn hóa nằm trong model.steps",
                "chuẩn hóa thuộc nhóm preprocess; ablation chuẩn hóa sẽ sai nếu để ở đây",
            )
        )

    from sklearn.base import BaseEstimator

    if not (isinstance(cls, type) and issubclass(cls, BaseEstimator)):
        issues.append(
            Issue(
                "error",
                where,
                "class không kế thừa sklearn.base.BaseEstimator",
                "xem hợp đồng class trong docs/integration_guide.md, kịch bản C",
            )
        )
    elif is_last and not hasattr(cls, "predict"):
        issues.append(Issue("error", where, "bước cuối phải có predict(X)"))
    elif not is_last and not (hasattr(cls, "transform") or hasattr(cls, "fit_transform")):
        issues.append(Issue("error", where, "bước giữa phải có transform(X)"))
    return issues


def validate(cfg: Mapping[str, Any]) -> list[Issue]:
    """Kiểm tra phần ``preprocess`` và ``model`` của config đã giải. Không fit gì cả."""
    issues: list[Issue] = []
    pre = list(cfg.get("preprocess", {}).get("steps") or [])
    steps = list(cfg.get("model", {}).get("steps") or [])
    if not steps:
        return [Issue("error", "model.steps", "rỗng", "cần ít nhất một bước có predict")]

    for i, s in enumerate(pre):
        issues += _check_step(s, f"preprocess.steps[{i}]", is_last=False, in_model=False)
    for i, s in enumerate(steps):
        issues += _check_step(s, f"model.steps[{i}]", is_last=i == len(steps) - 1, in_model=True)
    if any(i.level == "error" for i in issues):
        return issues

    try:
        pipe = build_pipeline(pre, steps, seed=0)
    except Exception as e:  # dựng thử thất bại vì lý do khác (giá trị sai kiểu, ...)
        return [*issues, Issue("error", "model", f"không dựng được pipeline: {e!r}")]

    for name, est in pipe.steps:
        # Kiểm tra giá trị như lúc fit. Chỉ class khai _parameter_constraints (class của sklearn)
        # mới kiểm tra được; class tự viết kế thừa BaseEstimator có _validate_params nhưng không
        # có ràng buộc, gọi vào sẽ báo lỗi giả.
        check = getattr(est, "_validate_params", None)
        if check is None or not hasattr(type(est), "_parameter_constraints"):
            continue
        try:
            check()
        except Exception as e:
            issues.append(Issue("error", f"bước '{name}'", f"giá trị tham số không hợp lệ: {e}"))
    return issues


# --------------------------------------------------------------------------- hash code


def _targets(spec: Any) -> list[str]:
    if isinstance(spec, Mapping):
        found = [spec[TARGET]] if TARGET in spec else []
        for v in spec.values():
            found += _targets(v)
        return found
    if isinstance(spec, (list, tuple)):
        return [t for v in spec for t in _targets(v)]
    return []


def source_hash(*step_lists: Sequence[Mapping[str, Any]]) -> str:
    """Hash file mã nguồn của các class thuộc package ``svmscale`` mà các bước dùng tới.

    Chỉ dùng class của thư viện (sklearn, ...) thì trả về chuỗi rỗng. Sửa code class tự viết
    thì hash đổi, nên runner biết phải chạy lại các job liên quan.
    """
    files: set[Path] = set()
    for target in _targets(list(step_lists)):
        module = target.rpartition(".")[0]
        if module.split(".")[0] != PROJECT_PACKAGE:
            continue
        spec = importlib.util.find_spec(module)
        if spec is not None and spec.origin:
            files.add(Path(spec.origin).resolve())
    if not files:
        return ""
    root = Path(importlib.util.find_spec(PROJECT_PACKAGE).origin).resolve().parent
    return paths_hash(sorted(files), root=root)
