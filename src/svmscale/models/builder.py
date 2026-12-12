"""Build models from configs.

A model is a list of steps; each step is a dict with ``_target_`` (class path) and parameters.
Preprocessing steps (``preprocess.steps``) come before model steps (``model.steps``); together
they form one ``sklearn.pipeline.Pipeline``.

Public functions:
- ``build_pipeline``: build the Pipeline and set ``random_state = seed`` wherever it exists.
- ``validate``: build without fitting and return readable ``Issue`` objects.
- ``source_hash``: hash of the repo's custom classes that the config uses.

Contract for custom classes: ``docs/integration_guide.md``, scenario C.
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


# --------------------------------------------------------------------------- helpers


def locate(path: str) -> type:
    """Import a class from its ``package.module.Class`` path."""
    module_path, _, name = path.rpartition(".")
    if not module_path:
        raise ImportError(f"'{path}' is not a full package.module.Class path")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, name)
    except AttributeError as e:
        raise ImportError(f"Module '{module_path}' has no '{name}'") from e


def _init_params(cls: type) -> tuple[set[str], bool]:
    """Parameter names of ``__init__`` and whether it accepts ``**kwargs``."""
    sig = inspect.signature(cls.__init__)
    names = {n for n in sig.parameters if n != "self"}
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return names, var_kw


def _instantiate(spec: Any) -> Any:
    """Build recursively: dicts with ``_target_`` become objects; other containers keep shape."""
    if isinstance(spec, Mapping):
        if TARGET in spec:
            cls = locate(spec[TARGET])
            kwargs = {k: _instantiate(v) for k, v in spec.items() if k != TARGET}
            return cls(**kwargs)
        return {k: _instantiate(v) for k, v in spec.items()}
    if isinstance(spec, (list, tuple)):
        items = [_instantiate(v) for v in spec]
        # ColumnTransformer needs (name, transformer, columns) items as tuples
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
    """Set ``random_state = seed`` on the estimator and any nested estimators."""
    if not hasattr(est, "get_params"):
        return
    params = est.get_params(deep=True)
    updates = {k: seed for k in params if k == "random_state" or k.endswith("__random_state")}
    if updates:
        est.set_params(**updates)


# --------------------------------------------------------------------------- pipeline


def build_pipeline(
    preprocess_steps: Sequence[Mapping[str, Any]],
    model_steps: Sequence[Mapping[str, Any]],
    seed: int,
) -> Any:
    """Build a ``Pipeline`` from the steps, setting ``random_state = seed`` wherever it exists.

    The experiment seed controls every source of model randomness (RFF frequencies, Nystroem
    landmarks, MLP initial weights). A ``random_state`` in the config is therefore overridden;
    ``validate`` warns about it.
    """
    from sklearn.pipeline import Pipeline

    if not model_steps:
        raise ValueError("model.steps is empty: at least one step with predict is required")
    used: set[str] = set()
    named = []
    for spec in [*preprocess_steps, *model_steps]:
        est = _instantiate(copy.deepcopy(dict(spec)))
        _set_random_state(est, seed)
        named.append((_step_name(est, used), est))
    return Pipeline(named)


# --------------------------------------------------------------------------- validation


def _check_step(spec: Any, where: str, *, is_last: bool, in_model: bool) -> list[Issue]:
    issues: list[Issue] = []
    if not isinstance(spec, Mapping) or TARGET not in spec:
        return [
            Issue(
                "error",
                where,
                "each step must be a dict with a _target_ key",
                "e.g. - _target_: sklearn.svm.SVC",
            )
        ]
    target = spec[TARGET]
    where = f"{where} ({target})"
    try:
        cls = locate(target)
    except ImportError as e:
        hint = "check the spelling; custom classes live in src/svmscale/models/<file>.py"
        return [Issue("error", where, f"cannot import: {e}", hint)]

    names, var_kw = _init_params(cls)
    for key, value in spec.items():
        if key == TARGET:
            continue
        if not var_kw and key not in names:
            close = difflib.get_close_matches(key, sorted(names), n=1)
            hint = f"did you mean '{close[0]}'?" if close else ""
            valid = ", ".join(sorted(names))
            issues.append(
                Issue("error", where, f"unknown parameter '{key}'", hint or f"valid: {valid}")
            )
        if key == "gamma" and value is None:
            issues.append(
                Issue(
                    "error",
                    where,
                    "gamma is null",
                    "set gamma in configs/dataset/<dataset>.yaml",
                )
            )
        if key == "random_state":
            issues.append(
                Issue(
                    "warning",
                    where,
                    "random_state in the config is overridden by the experiment seed",
                    "remove random_state from the config",
                )
            )
    if "seed" in names and "random_state" not in names:
        issues.append(
            Issue(
                "warning",
                where,
                "class has a 'seed' parameter but no 'random_state': the runner cannot set "
                "the seed, so every seed gives the same result",
                "rename the parameter to random_state",
            )
        )
    if in_model and cls.__name__ in SCALER_CLASSES:
        issues.append(
            Issue(
                "warning",
                where,
                "scaling step inside model.steps",
                "scaling belongs to the preprocess group; the scaling ablation breaks otherwise",
            )
        )

    from sklearn.base import BaseEstimator

    if not (isinstance(cls, type) and issubclass(cls, BaseEstimator)):
        issues.append(
            Issue(
                "error",
                where,
                "class does not inherit from sklearn.base.BaseEstimator",
                "see the class contract in docs/integration_guide.md, scenario C",
            )
        )
    elif is_last and not hasattr(cls, "predict"):
        issues.append(Issue("error", where, "the last step must have predict(X)"))
    elif not is_last and not (hasattr(cls, "transform") or hasattr(cls, "fit_transform")):
        issues.append(Issue("error", where, "intermediate steps must have transform(X)"))
    return issues


def validate(cfg: Mapping[str, Any]) -> list[Issue]:
    """Validate the ``preprocess`` and ``model`` parts of a resolved config. Fits nothing."""
    issues: list[Issue] = []
    pre = list(cfg.get("preprocess", {}).get("steps") or [])
    steps = list(cfg.get("model", {}).get("steps") or [])
    if not steps:
        return [Issue("error", "model.steps", "empty", "add at least one step with predict")]

    for i, s in enumerate(pre):
        issues += _check_step(s, f"preprocess.steps[{i}]", is_last=False, in_model=False)
    for i, s in enumerate(steps):
        issues += _check_step(s, f"model.steps[{i}]", is_last=i == len(steps) - 1, in_model=True)
    if any(i.level == "error" for i in issues):
        return issues

    try:
        pipe = build_pipeline(pre, steps, seed=0)
    except Exception as e:  # building failed for another reason (wrong value type, ...)
        return [*issues, Issue("error", "model", f"cannot build the pipeline: {e!r}")]

    for name, est in pipe.steps:
        # Validate values as fit would. Only classes that declare _parameter_constraints
        # (sklearn's) can be checked; custom BaseEstimator subclasses inherit _validate_params
        # without constraints, and calling it would raise a false error.
        check = getattr(est, "_validate_params", None)
        if check is None or not hasattr(type(est), "_parameter_constraints"):
            continue
        try:
            check()
        except Exception as e:
            issues.append(Issue("error", f"step '{name}'", f"invalid parameter value: {e}"))
    return issues


# --------------------------------------------------------------------------- source hash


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
    """Hash of the source files of ``svmscale`` classes used by the steps.

    Returns an empty string when only library classes (sklearn, ...) are used. Editing a custom
    class changes the hash, so the runner knows to rerun the affected jobs.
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
