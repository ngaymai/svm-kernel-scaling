"""Tải dữ liệu thô.

Mỗi dataset có một loại split [Falkon: KnownSplitDataset / RandomSplitDataset]:
- ``known``: dataset có sẵn tập test chuẩn (Fashion-MNIST). Giữ nguyên tập test đó.
- ``random``: không có split chuẩn (Covertype, toy). ``splits.make_split`` tự chia.

Mọi loader trả về cùng một dạng: ``X`` float32, ``y`` int64 với nhãn liên tiếp ``0..k-1``.
Thêm dataset mới: viết một hàm ``_load_<tên>`` rồi đăng ký vào ``_LOADERS`` và ``SPLIT_TYPE``,
thêm ``configs/dataset/<tên>.yaml``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

SplitType = Literal["known", "random"]

SPLIT_TYPE: dict[str, SplitType] = {
    "covtype": "random",
    "fashion_mnist": "known",
    "toy": "random",
}

FASHION_MNIST_OPENML_ID = 40996
FASHION_MNIST_N_TRAIN = 60_000  # 60 000 dòng đầu là train chuẩn, 10 000 dòng cuối là test chuẩn


@dataclass(frozen=True)
class RawData:
    """Dữ liệu thô của một dataset.

    Với ``split_type="known"``: ``X, y`` là phần train chuẩn, ``X_test, y_test`` là test chuẩn.
    Với ``split_type="random"``: toàn bộ dữ liệu nằm trong ``X, y``; ``X_test`` là ``None``.
    """

    name: str
    split_type: SplitType
    X: np.ndarray
    y: np.ndarray
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None

    @property
    def n_classes(self) -> int:
        return int(self.y.max()) + 1


def encode_labels(*ys: np.ndarray) -> tuple[np.ndarray, ...]:
    """Đổi nhãn bất kỳ về ``0..k-1`` (int64), dùng chung một bảng mã cho mọi mảng truyền vào."""
    classes = np.unique(np.concatenate([np.asarray(y) for y in ys]))
    return tuple(np.searchsorted(classes, np.asarray(y)).astype(np.int64) for y in ys)


def _load_covtype(data_home: Path, **_: object) -> RawData:
    from sklearn.datasets import fetch_covtype

    X, y = fetch_covtype(data_home=str(data_home), return_X_y=True, download_if_missing=True)
    (y,) = encode_labels(y)  # nhãn gốc 1..7
    return RawData("covtype", "random", X.astype(np.float32), y)


def _load_fashion_mnist(data_home: Path, **_: object) -> RawData:
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml(
        data_id=FASHION_MNIST_OPENML_ID,
        data_home=str(data_home),
        return_X_y=True,
        as_frame=False,
        parser="liac-arff",
    )
    y = y.astype(np.int64)
    n_tr = FASHION_MNIST_N_TRAIN
    y_tr, y_te = encode_labels(y[:n_tr], y[n_tr:])
    return RawData(
        "fashion_mnist",
        "known",
        X[:n_tr].astype(np.float32),
        y_tr,
        X[n_tr:].astype(np.float32),
        y_te,
    )


def _load_toy(
    data_home: Path,  # noqa: ARG001 - cùng chữ ký với các loader khác
    n_samples: int = 3000,
    n_features: int = 20,
    n_classes: int = 3,
    **_: object,
) -> RawData:
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_classes=n_classes,
        random_state=0,
    )
    return RawData("toy", "random", X.astype(np.float32), y.astype(np.int64))


_LOADERS: dict[str, Callable[..., RawData]] = {
    "covtype": _load_covtype,
    "fashion_mnist": _load_fashion_mnist,
    "toy": _load_toy,
}


def available() -> list[str]:
    return sorted(_LOADERS)


def load_raw(name: str, data_home: str | Path, **options: object) -> RawData:
    """Tải (hoặc đọc từ cache trong ``data_home``) dữ liệu thô của ``name``.

    ``options``: tham số riêng của loader, ví dụ ``n_samples`` cho ``toy``.
    """
    if name not in _LOADERS:
        raise KeyError(f"Dataset '{name}' chưa được đăng ký. Có: {', '.join(available())}")
    data_home = Path(data_home)
    data_home.mkdir(parents=True, exist_ok=True)
    raw = _LOADERS[name](data_home, **options)
    if raw.split_type != SPLIT_TYPE[name]:
        raise AssertionError(f"Loader của '{name}' trả split_type sai: {raw.split_type}")
    return raw
