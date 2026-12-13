# Archived results

Rows kept for traceability but excluded from every figure and table.

| Folder | What | Why archived |
|---|---|---|
| `scaling_covtype_3threads/` | Covertype scaling rows of RFF, Nystroem and the MLP, run with 2 parallel jobs and 3 BLAS threads per job | Every other model ran with 1 BLAS thread, so their fit times were not comparable. Rerun with `threads_per_job=1` (still 2 parallel jobs, for memory). Their prediction files in `results/preds/` were overwritten by the rerun (same configuration). |
