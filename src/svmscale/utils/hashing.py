"""Hash ổn định cho config và file.

Dùng để:
- tính ``config_hash`` (cấu hình nào đã chạy) và khóa bỏ qua job đã xong;
- tính ``src_hash`` (code mô hình tự viết đã đổi chưa);
- tính ``split_sha256`` (dữ liệu đã chia có đúng là bản đang dùng không).

"Ổn định" nghĩa là: cùng nội dung thì cùng hash, bất kể thứ tự khóa trong dict,
kiểu số của numpy hay Python, và máy đang chạy.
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
    """Chuyển các kiểu không có sẵn trong JSON về dạng chuẩn hóa."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        # Sắp theo dạng JSON của từng phần tử: tất định kể cả khi lẫn kiểu.
        return sorted(obj, key=canonical_json)
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(f"Không hash được đối tượng kiểu {type(obj).__name__}: {obj!r}")


def canonical_json(obj: Any) -> str:
    """JSON chuẩn hóa: khóa sắp xếp, không khoảng trắng thừa."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_to_jsonable,
    )


def stable_hash(obj: Any, length: int = 16) -> str:
    """Hash SHA-256 (rút gọn còn ``length`` ký tự hex) của một đối tượng giống JSON."""
    if not 1 <= length <= 64:
        raise ValueError(f"length phải trong [1, 64], nhận {length}")
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest[:length]


def file_sha256(path: str | Path) -> str:
    """SHA-256 đầy đủ của nội dung một file, đọc theo khối để không tốn RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def paths_hash(
    paths: Iterable[str | Path], root: str | Path | None = None, length: int = 16
) -> str:
    """Hash chung của nhiều file, không phụ thuộc thứ tự truyền vào.

    Tên file (tương đối so với ``root`` nếu có) cũng nằm trong hash, nên đổi tên file
    cũng làm hash đổi. Danh sách rỗng cho hash của danh sách rỗng (ổn định).
    """
    root_path = Path(root) if root is not None else None
    entries = []
    for p in paths:
        p = Path(p)
        name = p.relative_to(root_path).as_posix() if root_path is not None else p.name
        entries.append((name, file_sha256(p)))
    return stable_hash(sorted(entries), length=length)
