"""Fixed pool / val / test split, stored on disk.

On-disk layout (``root`` defaults to ``data/``)::

    data/raw/                         sklearn download cache
    data/processed/<name>/
        X_pool.npy  y_pool.npy  idx_pool.npy     pool: training subsets of size n come from here
        X_val.npy   y_val.npy   idx_val.npy      val: tuning only
        X_test.npy  y_test.npy  idx_test.npy     test: reporting only
        meta.json                                 split parameters, sizes, class counts, hash

``idx_*`` are row indices in the original data (for a ``known`` split, ``idx_test`` indexes the
standard test set), kept for checks and traceability. ``meta.json`` is written **last**: its
presence means the split completed.

Split once, use forever: calling ``make_split`` again with the same parameters does nothing;
different parameters raise an error, because changing the split invalidates every old result.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from svmscale.data.datasets import SPLIT_TYPE, SplitType, load_raw
from svmscale.utils.logging import get_logger

log = get_logger(__name__)

Part = Literal["pool", "val", "test"]
PARTS: tuple[Part, ...] = ("pool", "val", "test")


class SplitMismatchError(RuntimeError):
    """A split exists on disk but with different parameters than requested."""


@dataclass(frozen=True)
class SplitSpec:
    """Parameters that define a split. Equal specs produce the same split."""

    name: str
    split_type: SplitType
    split_seed: int
    val_size: int
    test_size: int | None = None  # only for split_type="random"
    options: dict[str, Any] = field(default_factory=dict)  # loader_options in the config

    # Other dataset config keys (gamma, n_features, n_classes) are descriptive or used for
    # training; they do not affect the split and are not part of the spec.

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> SplitSpec:
        """Build from a dataset config (``configs/dataset/<name>.yaml``)."""
        cfg = dict(cfg)
        name = cfg.pop("name")
        split_type = cfg.pop("split_type")
        if split_type != SPLIT_TYPE.get(name, split_type):
            raise ValueError(
                f"configs/dataset/{name}.yaml declares split_type={split_type}, "
                f"but the loader for '{name}' is {SPLIT_TYPE[name]}"
            )
        split_seed = int(cfg.pop("split_seed"))
        val_size = int(cfg.pop("val_size"))
        test_size = cfg.pop("test_size", None)
        if split_type == "random" and test_size is None:
            raise ValueError(f"Dataset '{name}' uses a random split, so test_size is required")
        if split_type == "known" and test_size is not None:
            raise ValueError(f"Dataset '{name}' has a standard test set; do not set test_size")
        options = dict(cfg.pop("loader_options", None) or {})
        return cls(
            name=name,
            split_type=split_type,
            split_seed=split_seed,
            val_size=val_size,
            test_size=None if test_size is None else int(test_size),
            options=options,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_dir(name: str, root: str | Path) -> Path:
    return Path(root) / "processed" / name


def _array_digest(h: hashlib._Hash, label: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr)
    h.update(f"{label}|{arr.dtype.str}|{arr.shape}|".encode())
    h.update(memoryview(arr).cast("B"))


def compute_split_sha256(name: str, root: str | Path) -> str:
    """Hash of the content (dtype, shape, values) of every X, y array in the split.

    Hashes array content rather than ``.npy`` file bytes, so it does not depend on the numpy
    version that wrote the files.
    """
    h = hashlib.sha256()
    for part in PARTS:
        X, y = load_part(name, part, root, mmap=True, _check_meta=False)
        _array_digest(h, f"X_{part}", X)
        _array_digest(h, f"y_{part}", y)
    return h.hexdigest()


def _class_counts(y: np.ndarray, n_classes: int) -> list[int]:
    return np.bincount(y, minlength=n_classes).tolist()


def _random_split(spec: SplitSpec, y: np.ndarray) -> dict[Part, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    idx_rest, idx_test = train_test_split(
        idx, test_size=spec.test_size, stratify=y, random_state=spec.split_seed
    )
    idx_pool, idx_val = train_test_split(
        idx_rest, test_size=spec.val_size, stratify=y[idx_rest], random_state=spec.split_seed
    )
    return {"pool": np.sort(idx_pool), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def _known_split(spec: SplitSpec, y_train: np.ndarray) -> dict[Part, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y_train))
    idx_pool, idx_val = train_test_split(
        idx, test_size=spec.val_size, stratify=y_train, random_state=spec.split_seed
    )
    return {"pool": np.sort(idx_pool), "val": np.sort(idx_val)}


def load_meta(name: str, root: str | Path) -> dict[str, Any]:
    path = split_dir(name, root) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No split found for '{name}' in {path.parent}. "
            f"Run: python -m svmscale.data.prepare --dataset {name}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def make_split(spec: SplitSpec, root: str | Path, force: bool = False) -> Path:
    """Download, split and save the data. Returns the split directory.

    If a split with the same spec exists, return immediately (no download, no rewrite).
    If a split with a different spec exists, raise ``SplitMismatchError`` unless ``force=True``.
    """
    out = split_dir(spec.name, root)
    meta_path = out / "meta.json"
    if meta_path.exists() and not force:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing["spec"] == json.loads(json.dumps(spec.as_dict())):
            log.info("Split '%s' already exists with matching parameters; skipping.", spec.name)
            return out
        raise SplitMismatchError(
            f"Split '{spec.name}' on disk was created with {existing['spec']}, "
            f"which differs from {spec.as_dict()}. Changing the split invalidates old results. "
            "To re-split anyway: pass --force (and delete this dataset's old results)."
        )

    log.info("Loading '%s'...", spec.name)
    raw = load_raw(spec.name, Path(root) / "raw", **spec.options)

    if spec.split_type == "random":
        idx = _random_split(spec, raw.y)
        arrays = {p: (raw.X[idx[p]], raw.y[idx[p]], idx[p]) for p in PARTS}
    else:
        assert raw.X_test is not None and raw.y_test is not None
        idx = _known_split(spec, raw.y)
        arrays = {p: (raw.X[idx[p]], raw.y[idx[p]], idx[p]) for p in ("pool", "val")}
        arrays["test"] = (raw.X_test, raw.y_test, np.arange(len(raw.y_test)))

    out.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        meta_path.unlink()  # re-split (force): remove the "complete" marker before overwriting
    for part, (X, y, ix) in arrays.items():
        np.save(out / f"X_{part}.npy", np.ascontiguousarray(X, dtype=np.float32))
        np.save(out / f"y_{part}.npy", np.ascontiguousarray(y, dtype=np.int64))
        np.save(out / f"idx_{part}.npy", ix.astype(np.int64))

    n_classes = raw.n_classes
    meta = {
        "spec": json.loads(json.dumps(spec.as_dict())),
        "n_features": int(raw.X.shape[1]),
        "n_classes": n_classes,
        "sizes": {p: int(len(arrays[p][1])) for p in PARTS},
        "class_counts": {p: _class_counts(arrays[p][1], n_classes) for p in PARTS},
        "split_sha256": compute_split_sha256(spec.name, root),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": _versions(),
    }
    meta_tmp = out / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_tmp.replace(meta_path)  # atomic rename: meta.json appears only when complete
    log.info("Saved split '%s' to %s: %s", spec.name, out, meta["sizes"])
    return out


def load_part(
    name: str,
    part: Part,
    root: str | Path,
    mmap: bool = True,
    _check_meta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(X, y)`` of one part. ``mmap=True`` memory-maps the files instead of copying them."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got '{part}'")
    if _check_meta:
        load_meta(name, root)  # clear error if the data has not been split
    d = split_dir(name, root)
    mode = "r" if mmap else None
    return np.load(d / f"X_{part}.npy", mmap_mode=mode), np.load(
        d / f"y_{part}.npy", mmap_mode=mode
    )


def split_sha256(name: str, root: str | Path) -> str:
    """Hash recorded in meta.json (fast). Use ``verify_split`` to recompute and compare."""
    return load_meta(name, root)["split_sha256"]


def verify_split(name: str, root: str | Path) -> bool:
    """Recompute the hash from the files and compare with meta.json: detects edits or corruption."""
    return compute_split_sha256(name, root) == split_sha256(name, root)


def _versions() -> dict[str, str]:
    import sklearn

    return {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
