"""Build the (n, seed) job list from the protocol and drop jobs that already have results.

One ``python -m svmscale.run`` call covers one (dataset, model) pair. Each job is one fit at
training size ``n_train`` with one ``seed``.

The job ``key`` covers everything that determines the result of that fit: ``config_hash``
(dataset, preprocessing, model), ``src_hash`` (custom model code), ``split_part`` (evaluated on
val or test), ``n_train`` and ``seed``. Same key, same result, so jobs whose key is already in
the CSV are skipped (unless ``rerun=true``).

Which seeds run, per model (optional model config keys, not part of the hash):
- ``max_seeds``: use only the first ``max_seeds`` seeds of the protocol (expensive models such
  as the RBF SVM run fewer seeds than cheap ones);
- ``deterministic: true``: the fit depends only on the training data, so at ``n = pool size``,
  where every seed sees the same data, only the first seed runs.

Order: increasing ``n`` with seeds interleaved. Small-n results arrive early, and when a job
times out at some n the executor can drop the larger n of the same seed before they start.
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
    """Replace ``null`` with the pool size; return ``(usable n, n larger than the pool)``."""
    used, dropped = set(), set()
    for n in n_grid:
        if n is None or n == pool_size:
            used.add(pool_size)
        elif n > pool_size:
            dropped.add(int(n))
        else:
            used.add(int(n))
    return sorted(used), sorted(dropped)


def seeds_for(
    n: int,
    seeds: Sequence[int],
    max_seeds: int | None = None,
    deterministic: bool = False,
    pool_size: int | None = None,
) -> list[int]:
    """Seeds that run at training size ``n`` (see the module docstring)."""
    out = list(seeds)[:max_seeds] if max_seeds else list(seeds)
    if deterministic and pool_size is not None and n >= pool_size:
        out = out[:1]
    return out


def plan(
    *,
    config_hash: str,
    src_hash: str,
    split_part: str,
    n_values: Sequence[int],
    seeds: Sequence[int],
    done: set[str],
    rerun: bool = False,
    max_seeds: int | None = None,
    deterministic: bool = False,
    pool_size: int | None = None,
) -> tuple[list[Job], list[Job]]:
    """Return ``(jobs to run, all jobs)``, by increasing n with seeds interleaved."""
    all_jobs = [
        Job(job_key(config_hash, src_hash, split_part, n, s), int(n), int(s))
        for n in sorted(n_values)
        for s in seeds_for(n, seeds, max_seeds, deterministic, pool_size)
    ]
    todo = all_jobs if rerun else [j for j in all_jobs if j.key not in done]
    return todo, all_jobs


def describe(all_jobs: Sequence[Job], todo: Sequence[Job]) -> str:
    """Job table printed by ``dry_run=true``."""
    pending = {j.key for j in todo}
    lines = [f"{'n_train':>9}  {'seed':>4}  {'key':<16}  status", "-" * 46]
    for j in all_jobs:
        state = "will run" if j.key in pending else "done, skipped"
        lines.append(f"{j.n_train:>9}  {j.seed:>4}  {j.key:<16}  {state}")
    lines.append(f"Total: {len(all_jobs)} jobs, {len(todo)} to run.")
    return "\n".join(lines)
