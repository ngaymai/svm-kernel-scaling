"""Sinh danh sách job (n, seed) từ protocol và bỏ những job đã có kết quả.

Một lần gọi ``python -m svmscale.run`` là một cặp (dataset, mô hình). Mỗi job là một lần fit
ở một cỡ dữ liệu ``n_train`` với một ``seed``.

Khóa của job (``key``) gồm mọi thứ quyết định kết quả của lần fit đó: ``config_hash`` (dataset,
tiền xử lý, mô hình), ``src_hash`` (code mô hình tự viết), ``split_part`` (đánh giá trên val hay
test), ``n_train`` và ``seed``. Cùng khóa thì cùng kết quả, nên job có khóa đã ghi trong CSV
được bỏ qua (trừ khi ``rerun=true``).

Thứ tự chạy: ``n`` tăng dần, các seed xen kẽ nhau. Nhờ vậy kết quả n nhỏ có sớm, và khi một job
quá thời gian ở n thì executor bỏ được các n lớn hơn của cùng seed trước khi chúng kịp chạy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from svmscale.utils.hashing import stable_hash


@dataclass(frozen=True)
class Job:
    key: str
    n_train: int
    seed: int


def job_key(config_hash: str, src_hash: str, split_part: str, n_train: int, seed: int) -> str:
    return stable_hash(
        {
            "config_hash": config_hash,
            "src_hash": src_hash,
            "split_part": split_part,
            "n_train": int(n_train),
            "seed": int(seed),
        }
    )


def resolve_n_grid(n_grid: Iterable[int | None], pool_size: int) -> tuple[list[int], list[int]]:
    """Đổi ``null`` thành cỡ pool; trả về ``(các n dùng được, các n bị bỏ vì lớn hơn pool)``."""
    used, dropped = set(), set()
    for n in n_grid:
        if n is None or n == pool_size:
            used.add(pool_size)
        elif n > pool_size:
            dropped.add(int(n))
        else:
            used.add(int(n))
    return sorted(used), sorted(dropped)


def plan(
    *,
    config_hash: str,
    src_hash: str,
    split_part: str,
    n_values: Sequence[int],
    seeds: Sequence[int],
    done: set[str],
    rerun: bool = False,
) -> tuple[list[Job], list[Job]]:
    """Trả về ``(job cần chạy, mọi job theo protocol)``, cùng thứ tự n tăng dần, seed xen kẽ."""
    all_jobs = [
        Job(job_key(config_hash, src_hash, split_part, n, s), int(n), int(s))
        for n in sorted(n_values)
        for s in seeds
    ]
    todo = all_jobs if rerun else [j for j in all_jobs if j.key not in done]
    return todo, all_jobs


def describe(all_jobs: Sequence[Job], todo: Sequence[Job]) -> str:
    """Bảng job dùng cho ``dry_run=true``."""
    pending = {j.key for j in todo}
    lines = [f"{'n_train':>9}  {'seed':>4}  {'key':<16}  trạng thái", "-" * 46]
    for j in all_jobs:
        state = "sẽ chạy" if j.key in pending else "đã có kết quả, bỏ qua"
        lines.append(f"{j.n_train:>9}  {j.seed:>4}  {j.key:<16}  {state}")
    lines.append(f"Tổng: {len(all_jobs)} job, sẽ chạy {len(todo)}.")
    return "\n".join(lines)
