"""Đọc và lọc kết quả cho phân tích. Chỉ đọc CSV, không bao giờ train.

Quy tắc lọc mặc định (mỗi lần lọc đều được ghi log để người đọc biết vì sao một mô hình vắng
mặt trên biểu đồ):
1. **Chỉ một máy cho mỗi thư mục** ``<protocol>/<dataset>/``: thời gian và bộ nhớ đo trên các máy
   khác nhau không so được với nhau. Nhiều máy → ``MixedHostsError``.
2. **Bỏ ``params_status=default``** (tham số chưa tune), trừ khi ``include_default=True``.
3. **Mỗi mô hình chỉ giữ cấu hình mới nhất** (``config_hash`` của dòng mới nhất): khi tham số
   được tune lại, kết quả cũ vẫn nằm trong CSV nhưng không lên biểu đồ.
4. **Mỗi job chỉ giữ dòng mới nhất** (chạy lại với ``rerun=true`` sinh dòng trùng khóa).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from svmscale.tracking.results import SCHEMA
from svmscale.utils.logging import get_logger

log = get_logger(__name__)

NUMERIC = [
    "n_train",
    "seed",
    "D_or_m",
    "C",
    "gamma",
    "acc",
    "macro_f1",
    "balanced_acc",
    "t_fit_s",
    "t_fit_reported_s",
    "t_fit_cpu_s",
    "t_pred_s",
    "peak_mem_mb",
    "baseline_mem_mb",
    "n_sv",
    "n_params",
    "model_bytes",
    "n_iter",
    "kernel_err_fro",
    "kernel_err_max",
    "n_workers",
]


class MixedHostsError(RuntimeError):
    """Một thư mục kết quả chứa số liệu từ nhiều máy."""


def results_dir(root: str | Path, protocol: str, dataset: str) -> Path:
    return Path(root) / protocol / dataset


def read_raw(root: str | Path, protocol: str, dataset: str) -> pd.DataFrame:
    """Mọi dòng của mọi CSV trong thư mục, chưa lọc. Thư mục trống → DataFrame rỗng."""
    folder = results_dir(root, protocol, dataset)
    frames = [
        pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""])
        for p in sorted(folder.glob("*.csv"))
    ]
    if not frames:
        return pd.DataFrame(columns=SCHEMA)
    df = pd.concat(frames, ignore_index=True)
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "converged" in df:
        df["converged"] = df["converged"].map({"true": True, "false": False})
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


def load_results(
    root: str | Path,
    protocol: str,
    dataset: str,
    *,
    include_default: bool = False,
    allow_mixed_hosts: bool = False,
) -> pd.DataFrame:
    """Kết quả đã lọc theo 4 quy tắc ở đầu module."""
    df = read_raw(root, protocol, dataset)
    if df.empty:
        log.warning("Không có kết quả trong %s", results_dir(root, protocol, dataset))
        return df

    hosts = sorted(df["host"].dropna().unique())
    if len(hosts) > 1 and not allow_mixed_hosts:
        raise MixedHostsError(
            f"{results_dir(root, protocol, dataset)} có kết quả từ nhiều máy {hosts}. "
            "Thời gian và bộ nhớ của các máy khác nhau không so được; tách thư mục kết quả "
            "theo máy (paths.results trong configs/local/)."
        )

    if not include_default:
        dropped = sorted(df.loc[df["params_status"] == "default", "model"].unique())
        if dropped:
            log.info("Bỏ kết quả chưa tune (params_status=default): %s", dropped)
        df = df[df["params_status"] != "default"]

    df = df.sort_values("timestamp")
    latest_cfg = df.groupby("model")["config_hash"].last()
    old = df["config_hash"] != df["model"].map(latest_cfg)
    if old.any():
        log.info(
            "Bỏ %d dòng của cấu hình cũ (giữ cấu hình mới nhất của mỗi mô hình): %s",
            int(old.sum()),
            sorted(df.loc[old, "model"].unique()),
        )
    df = df[~old]
    df = df.drop_duplicates("key", keep="last")
    return df.reset_index(drop=True)


def summarize(df: pd.DataFrame, metric: str, statuses: tuple[str, ...] = ("ok",)) -> pd.DataFrame:
    """Trung bình, độ lệch chuẩn, số seed của ``metric`` theo (mô hình, n).

    Mặc định chỉ lấy job ok. Thời gian fit có thể lấy thêm ``timeout`` (job chỉ quá giờ ở
    predict vẫn có ``t_fit_s``); dòng có giá trị trống bị bỏ.
    """
    ok = df[df["status"].isin(statuses) & df[metric].notna()]
    g = ok.groupby(["model", "n_train"])[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out.sort_values(["model", "n_train"]).reset_index(drop=True)


def timeouts(df: pd.DataFrame) -> pd.DataFrame:
    """Các (mô hình, n) có ít nhất một job quá thời gian, kèm số seed timeout."""
    t = df[df["status"] == "timeout"]
    return t.groupby(["model", "n_train"]).size().rename("n_timeout").reset_index()


def machine_ram_gb(df: pd.DataFrame, root: str | Path) -> float | None:
    """RAM của máy đo, đọc từ ảnh chụp môi trường mà cột ``env_file`` trỏ tới."""
    files = df["env_file"].dropna().unique() if "env_file" in df else []
    for name in files:
        path = Path(root) / "env" / name
        if path.exists():
            return float(json.loads(path.read_text(encoding="utf-8"))["ram_gb"])
    return None
