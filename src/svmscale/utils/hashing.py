"""Stable hashes for configs and files.

Used for:
- ``config_hash`` (which configuration was run) and the key that skips finished jobs;
- ``src_hash`` (whether custom model code has changed);
- ``split_sha256`` (whether the split on disk is the one in use).

"Stable" means: same content, same hash, regardless of dict key order, numpy vs Python
number types, and the machine.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

_CHUNK = 1 << 20  # 1 MiB


def _to_jsonable(obj: Any) -> Any:
    """Convert types that JSON does not support into a canonical form."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        # Sort by each element's JSON form: deterministic even for mixed types.
        return sorted(obj, key=canonical_json)
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(f"Cannot hash an object of type {type(obj).__name__}: {obj!r}")


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no extra whitespace."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_to_jsonable,
    )


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 (truncated to ``length`` hex characters) of a JSON-like object."""
    if not 1 <= length <= 64:
        raise ValueError(f"length must be in [1, 64], got {length}")
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest[:length]


def file_sha256(path: str | Path) -> str:
    """Full SHA-256 of a file's content, read in chunks to keep memory low."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def paths_hash(
    paths: Iterable[str | Path], root: str | Path | None = None, length: int = 16
) -> str:
    """Combined hash of several files, independent of the order they are given in.

    File names (relative to ``root`` if given) are part of the hash, so renaming a file
    changes it. An empty list hashes to the (stable) hash of an empty list.
    """
    root_path = Path(root) if root is not None else None
    entries = []
    for p in paths:
        p = Path(p)
        name = p.relative_to(root_path).as_posix() if root_path is not None else p.name
        entries.append((name, file_sha256(p)))
    return stable_hash(sorted(entries), length=length)
