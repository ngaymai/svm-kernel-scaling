"""Chia dữ liệu cố định thành pool / val / test và lưu ra đĩa.

Bố cục trên đĩa (``root`` mặc định là ``data/``)::

    data/raw/                         cache tải về của sklearn
    data/processed/<name>/
        X_pool.npy  y_pool.npy  idx_pool.npy     pool: nơi lấy tập con train theo n
        X_val.npy   y_val.npy   idx_val.npy      val: chỉ dùng để tune
        X_test.npy  y_test.npy  idx_test.npy     test: chỉ dùng để báo cáo
        meta.json                                 thông số chia, số mẫu, phân phối lớp, hash

``idx_*`` là chỉ số dòng trong dữ liệu gốc (với split ``known``, ``idx_test`` đánh số trong
tập test chuẩn), giữ lại để kiểm tra và truy vết. ``meta.json`` được ghi **sau cùng**: có file
này nghĩa là lần chia đã hoàn tất.

Chia một lần, dùng mãi: gọi lại ``make_split`` với cùng thông số thì không làm gì; khác thông số
thì báo lỗi, vì đổi split làm mọi kết quả cũ mất giá trị.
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
    """Đã có split trên đĩa nhưng thông số khác với yêu cầu."""


@dataclass(frozen=True)
class SplitSpec:
    """Thông số quyết định một lần chia. Hai spec bằng nhau thì cho đúng cùng một split."""

    name: str
    split_type: SplitType
    split_seed: int
    val_size: int
    test_size: int | None = None  # chỉ dùng khi split_type="random"
    options: dict[str, Any] = field(default_factory=dict)  # loader_options trong config

    # Các khóa khác của config dataset (gamma, n_features, n_classes) chỉ để mô tả hoặc dùng
    # khi train, không ảnh hưởng việc chia nên không nằm trong spec.

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> SplitSpec:
        """Tạo từ một config dataset (``configs/dataset/<name>.yaml``)."""
        cfg = dict(cfg)
        name = cfg.pop("name")
        split_type = cfg.pop("split_type")
        if split_type != SPLIT_TYPE.get(name, split_type):
            raise ValueError(
                f"configs/dataset/{name}.yaml khai split_type={split_type}, "
                f"nhưng loader của '{name}' là {SPLIT_TYPE[name]}"
            )
        split_seed = int(cfg.pop("split_seed"))
        val_size = int(cfg.pop("val_size"))
        test_size = cfg.pop("test_size", None)
        if split_type == "random" and test_size is None:
            raise ValueError(f"Dataset '{name}' chia ngẫu nhiên nên cần test_size trong config")
        if split_type == "known" and test_size is not None:
            raise ValueError(f"Dataset '{name}' có test chuẩn nên không được khai test_size")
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
    """Hash nội dung (dtype, shape, giá trị) của mọi mảng X, y trong split.

    Hash theo nội dung mảng chứ không theo byte của file ``.npy``, nên không phụ thuộc
    phiên bản numpy đã ghi file.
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
            f"Chưa có dữ liệu đã chia cho '{name}' tại {path.parent}. "
            f"Chạy: python -m svmscale.data.prepare --dataset {name}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def make_split(spec: SplitSpec, root: str | Path, force: bool = False) -> Path:
    """Tải, chia và lưu dữ liệu. Trả về thư mục chứa split.

    Đã có split cùng spec thì trả về ngay (không tải, không ghi lại).
    Đã có split khác spec thì báo ``SplitMismatchError``, trừ khi ``force=True``.
    """
    out = split_dir(spec.name, root)
    meta_path = out / "meta.json"
    if meta_path.exists() and not force:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing["spec"] == json.loads(json.dumps(spec.as_dict())):
            log.info("Split '%s' đã có và khớp thông số, bỏ qua.", spec.name)
            return out
        raise SplitMismatchError(
            f"Split '{spec.name}' trên đĩa được tạo với {existing['spec']}, "
            f"khác thông số hiện tại {spec.as_dict()}. Đổi split làm mọi kết quả cũ mất giá trị. "
            "Nếu thật sự muốn chia lại: thêm --force (và xóa kết quả cũ của dataset này)."
        )

    log.info("Tải dữ liệu '%s'...", spec.name)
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
        meta_path.unlink()  # chia lại (force): xóa dấu "hoàn tất" trước khi ghi đè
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
    meta_tmp.replace(meta_path)  # đổi tên là thao tác nguyên tử: meta.json chỉ xuất hiện khi đã đủ
    log.info("Đã lưu split '%s' vào %s: %s", spec.name, out, meta["sizes"])
    return out


def load_part(
    name: str,
    part: Part,
    root: str | Path,
    mmap: bool = True,
    _check_meta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Đọc ``(X, y)`` của một phần. ``mmap=True``: ánh xạ file, không chép cả mảng vào RAM."""
    if part not in PARTS:
        raise ValueError(f"part phải là một trong {PARTS}, nhận '{part}'")
    if _check_meta:
        load_meta(name, root)  # báo lỗi rõ ràng nếu chưa chia
    d = split_dir(name, root)
    mode = "r" if mmap else None
    return np.load(d / f"X_{part}.npy", mmap_mode=mode), np.load(
        d / f"y_{part}.npy", mmap_mode=mode
    )


def split_sha256(name: str, root: str | Path) -> str:
    """Hash đã ghi trong meta.json (nhanh). Dùng ``verify_split`` để tính lại và đối chiếu."""
    return load_meta(name, root)["split_sha256"]


def verify_split(name: str, root: str | Path) -> bool:
    """Tính lại hash từ file và so với meta.json: phát hiện file bị sửa hoặc hỏng."""
    return compute_split_sha256(name, root) == split_sha256(name, root)


def _versions() -> dict[str, str]:
    import sklearn

    return {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
