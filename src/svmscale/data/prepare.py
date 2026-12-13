"""Download and split data according to ``configs/dataset/<name>.yaml``.

Usage::

    python -m svmscale.data.prepare                          # covtype and fashion_mnist
    python -m svmscale.data.prepare --dataset toy            # one dataset
    python -m svmscale.data.prepare --check                  # only print existing splits
    python -m svmscale.data.prepare --dataset covtype --verify  # recompute hashes of the files

Split parameters come from the config file; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svmscale.data.splits import PARTS, SplitSpec, load_meta, make_split, verify_split
from svmscale.utils.logging import setup_logging

DEFAULT_DATASETS = ["covtype", "fashion_mnist"]
REF_MISMATCH = (
    "FAILED: this split differs from split_sha256 in configs/dataset/<name>.yaml, so results "
    "are not comparable with the committed ones (different download or library version?)"
)


def load_dataset_config(name: str, config_dir: str | Path) -> dict:
    path = Path(config_dir) / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Dataset config not found: {path}")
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
        lines.append(f"   {p:<5} n={n:>7}  class %: {pct}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=DEFAULT_DATASETS, help="dataset name(s)")
    ap.add_argument("--root", default="data", help="data directory (default: data)")
    ap.add_argument("--config-dir", default="configs/dataset", help="dataset config directory")
    ap.add_argument("--force", action="store_true", help="re-split even if parameters differ")
    ap.add_argument("--check", action="store_true", help="only print existing splits")
    ap.add_argument(
        "--verify", action="store_true", help="recompute hashes, compare with meta.json"
    )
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
            print(f"   verify: {'OK' if good else 'FAILED: files do not match meta.json'}")
            ref = load_dataset_config(name, args.config_dir).get("split_sha256")
            if ref:
                same = load_meta(name, args.root)["split_sha256"] == ref
                status = "OK, identical to the committed split" if same else REF_MISMATCH
                print(f"   reference: {status}")
                good &= same
            ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
