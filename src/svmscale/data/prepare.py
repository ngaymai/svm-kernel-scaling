"""Tải và chia dữ liệu theo ``configs/dataset/<name>.yaml``.

Dùng::

    python -m svmscale.data.prepare                          # covtype và fashion_mnist
    python -m svmscale.data.prepare --dataset toy            # một dataset
    python -m svmscale.data.prepare --check                  # chỉ in thông tin split đã có
    python -m svmscale.data.prepare --dataset covtype --verify  # tính lại hash để kiểm tra file

Thông số chia lấy từ file config, không có giá trị nào ghi cứng trong code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svmscale.data.splits import PARTS, SplitSpec, load_meta, make_split, verify_split
from svmscale.utils.logging import setup_logging

DEFAULT_DATASETS = ["covtype", "fashion_mnist"]


def load_dataset_config(name: str, config_dir: str | Path) -> dict:
    path = Path(config_dir) / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy config dataset: {path}")
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def summary(name: str, root: str | Path) -> str:
    meta = load_meta(name, root)
    lines = [
        f"== {name}  ({meta['spec']['split_type']} split, seed={meta['spec']['split_seed']}, "
        f"d={meta['n_features']}, k={meta['n_classes']})",
        f"   split_sha256 = {meta['split_sha256'][:16]}...",
    ]
    for p in PARTS:
        counts = meta["class_counts"][p]
        n = meta["sizes"][p]
        pct = " ".join(f"{100 * c / n:5.1f}" for c in counts)
        lines.append(f"   {p:<5} n={n:>7}  % theo lớp: {pct}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=DEFAULT_DATASETS, help="tên dataset")
    ap.add_argument("--root", default="data", help="thư mục dữ liệu (mặc định: data)")
    ap.add_argument("--config-dir", default="configs/dataset", help="thư mục config dataset")
    ap.add_argument("--force", action="store_true", help="chia lại dù đã có split khác thông số")
    ap.add_argument("--check", action="store_true", help="chỉ in thông tin split đã có")
    ap.add_argument("--verify", action="store_true", help="tính lại hash và so với meta.json")
    args = ap.parse_args(argv)

    setup_logging("INFO")
    ok = True
    for name in args.dataset:
        if not args.check:
            spec = SplitSpec.from_config(load_dataset_config(name, args.config_dir))
            make_split(spec, args.root, force=args.force)
        print(summary(name, args.root))
        if args.verify:
            good = verify_split(name, args.root)
            ok &= good
            print(f"   verify: {'OK' if good else 'SAI: file không khớp meta.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
