"""Ảnh chụp môi trường chạy: phần cứng, phiên bản thư viện, BLAS, git.

Mỗi lần chạy lưu một file ``<paths.results>/env/env_<hash>.json``; cột ``env_file`` của CSV trỏ
tới file đó. Hash tính trên nội dung trừ thời điểm chụp, nên cùng máy, cùng môi trường thì dùng
lại cùng một file thay vì sinh file mới mỗi lần.

Không ghi tên máy thật mặc định: tên máy lấy từ ``host_label`` trong ``configs/local/`` (repo
được commit kèm kết quả, tên máy thật có thể chứa thông tin cá nhân).
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import psutil

from svmscale.utils.hashing import stable_hash

PACKAGES = [
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "hydra-core",
    "omegaconf",
    "psutil",
    "threadpoolctl",
    "joblib",
]


def _run(cmd: list[str], cwd: str | Path | None = None, timeout: float = 10.0) -> str | None:
    try:
        out = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _gpus() -> list[str]:
    if shutil.which("nvidia-smi") is None:
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return [line.strip() for line in out.splitlines()] if out else []


def _versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            result[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            result[pkg] = None
    return result


def _blas() -> list[dict[str, Any]]:
    from threadpoolctl import threadpool_info

    keep = ("user_api", "internal_api", "version", "num_threads", "threading_layer")
    return [{k: info.get(k) for k in keep} for info in threadpool_info()]


def git_info(repo: str | Path | None = None) -> dict[str, Any]:
    """Commit hiện tại và repo có thay đổi chưa commit hay không."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    if commit is None:
        return {"commit": None, "dirty": None}
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    return {"commit": commit, "dirty": bool(status)}


def snapshot(host_label: str | None = None, repo: str | Path | None = None) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "host": host_label or "unnamed",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "cpu": _cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(vm.total / 2**30, 1),
        "gpus": _gpus(),
        "packages": _versions(),
        "blas": _blas(),
        "git": git_info(repo),
        "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_snapshot(snap: dict[str, Any], out_dir: str | Path) -> Path:
    """Lưu ảnh chụp, trả về đường dẫn. Cùng nội dung (trừ thời điểm) thì dùng lại file cũ."""
    content = {k: v for k, v in snap.items() if k != "captured_utc"}
    path = Path(out_dir) / f"env_{stable_hash(content, length=12)}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
