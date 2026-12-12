"""Ghi kết quả: mỗi job một dòng CSV, chỉ ghi nối (append-only).

Vị trí: ``<paths.results>/<protocol>/<dataset>/<model>.csv``. Mỗi mô hình một file nên hai người
chạy hai mô hình khác nhau không bao giờ sửa chung một file.

Chỉ **tiến trình chính** (executor) ghi file; các tiến trình con trả kết quả qua hàng đợi.
Mỗi dòng được flush và ``fsync`` ngay, nên máy tắt giữa chừng chỉ mất job đang chạy.

Cột cố định trong ``SCHEMA`` (giải thích ở playbook §8). Đổi schema thì file cũ phải được
chuyển đổi, ``ResultStore`` sẽ từ chối ghi vào file có header khác.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA: list[str] = [
    # định danh job
    "key",  # hash(config_hash, src_hash, n_train, seed): khóa bỏ qua job đã chạy
    "protocol",
    "dataset",
    "model",
    "params_status",  # default | tuned
    "config_hash",  # hash phần dataset + preprocess + model đã giải
    "src_hash",  # hash code mô hình tự viết ("" nếu chỉ dùng thư viện)
    "preprocess",
    "n_train",
    "seed",
    # tham số chính, chép ra để lọc và vẽ cho tiện
    "D_or_m",
    "C",
    "gamma",
    # kết quả
    "status",  # ok | timeout | skipped | skipped_oom_budget | error | pretrained
    "error",  # thông điệp lỗi rút gọn khi status=error
    "acc",
    "macro_f1",
    "balanced_acc",
    "t_fit_s",
    "t_fit_reported_s",  # chỉ khi status=pretrained
    "t_fit_cpu_s",
    "t_pred_s",
    "peak_mem_mb",
    "baseline_mem_mb",
    "n_sv",
    "n_params",
    "model_bytes",
    "n_iter",
    "converged",
    "kernel_err_fro",  # chỉ thí nghiệm E2
    "kernel_err_max",
    # môi trường
    "host",
    "n_workers",
    "git_commit",
    "env_file",
    "timestamp",
]

DONE_STATUSES = frozenset({"ok", "timeout", "skipped", "skipped_oom_budget", "pretrained"})
"""Job có status thuộc nhóm này được coi là đã xong và không chạy lại.
``error`` không thuộc nhóm này: chạy lại sẽ thử lại job lỗi."""


class SchemaMismatchError(RuntimeError):
    """File CSV có sẵn mang header khác ``SCHEMA``."""


def result_path(root: str | Path, protocol: str, dataset: str, model: str) -> Path:
    return Path(root) / protocol / dataset / f"{model}.csv"


def preds_path(
    root: str | Path, protocol: str, dataset: str, model: str, n_train: int, seed: int
) -> Path:
    """Nơi lưu dự đoán trên tập test của một job (dùng cho McNemar mà không phải train lại)."""
    return Path(root) / "preds" / protocol / dataset / f"{model}_n{n_train}_s{seed}.npy"


def save_predictions(path: str | Path, y_pred: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(y_pred, dtype=np.int16))


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else repr(float(v))
    if isinstance(v, np.integer):
        return str(int(v))
    return str(v)


class ResultStore:
    """Một file CSV kết quả."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists() and self.path.stat().st_size > 0:
            header = self._read_header()
            if header != SCHEMA:
                missing = [c for c in SCHEMA if c not in header]
                extra = [c for c in header if c not in SCHEMA]
                raise SchemaMismatchError(
                    f"{self.path} có header khác SCHEMA hiện tại "
                    f"(thiếu {missing}, thừa {extra}). Chuyển file cũ sang schema mới "
                    "hoặc ghi kết quả mới vào thư mục khác."
                )

    def _read_header(self) -> list[str]:
        with self.path.open(newline="", encoding="utf-8") as f:
            return next(csv.reader(f), [])

    def rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def done_keys(self) -> set[str]:
        """Khóa của các job đã xong (status thuộc ``DONE_STATUSES``)."""
        return {r["key"] for r in self.rows() if r.get("status") in DONE_STATUSES}

    def hosts(self) -> set[str]:
        return {r["host"] for r in self.rows() if r.get("host")}

    def append(self, row: Mapping[str, Any]) -> None:
        unknown = sorted(set(row) - set(SCHEMA))
        if unknown:
            raise KeyError(f"Cột không có trong SCHEMA: {unknown}")
        for required in ("key", "status"):
            if not row.get(required):
                raise ValueError(f"Thiếu cột bắt buộc '{required}'")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(SCHEMA)
            writer.writerow([_fmt(row.get(c)) for c in SCHEMA])
            f.flush()
            os.fsync(f.fileno())

    def extend(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for r in rows:
            self.append(r)
