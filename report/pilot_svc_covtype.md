# Pilot: RBF SVM training cost on Covertype

A short calibration run before the main scaling experiment. It measures how the exact RBF SVM's
cost grows with n, so that the n grid and the time limit of the scaling run are chosen from
measurements rather than guesses. It is also the reference for **uncontended** timings: the
scaling run executes 4 jobs in parallel, this pilot ran one job at a time.

## Setup

| Item | Setting |
|---|---|
| Model | `SVC(kernel="rbf", C=32, gamma=4/54, cache_size=1000, tol=1e-3)` (tuned, see [`tuning_covtype.md`](tuning_covtype.md)) |
| Data | Covertype, standardised; nested stratified training subsets of the pool, seed 0; evaluated on the 50,000-sample test set |
| n | 5k, 10k, 20k, 40k, 80k |
| Execution | One job at a time (`n_workers=1`), 6 BLAS threads (libsvm itself is single-threaded: CPU time = wall time), each job in its own process |
| Machine | `laptop-i7-9750h`: Intel i7-9750H (6 cores), 32 GB RAM, Windows 11, Python 3.10.11, scikit-learn 1.7.2 |

Command:

```powershell
python -m svmscale.run experiment=covtype_rbf_svm "protocol.n_grid=[5000,10000,20000,40000,80000]" "protocol.seeds=[0]" n_workers=1 threads_per_job=6 "paths.results=results_local/pilot"
```

The pilot uses the scaling protocol, so its rows land in `results_local/pilot/scaling/covtype/`;
the committed copy is `results/pilot/covtype/` (moved by hand, with its env snapshot).

## Results

| n | Test accuracy | Fit (s) | Predict 50k (s) | Support vectors | Peak memory in fit (MB) |
|---|---|---|---|---|---|
| 5,000 | 0.7506 | 1.4 | 15.1 | 3,222 | 187 |
| 10,000 | 0.7860 | 4.5 | 26.5 | 5,826 | 313 |
| 20,000 | 0.8195 | 17.4 | 48.2 | 10,263 | 743 |
| 40,000 | 0.8413 | 72.1 | 89.2 | 18,510 | 1,352 |
| 80,000 | 0.8591 | 306.9 | 174.9 | 33,108 | 1,484 |

CPU time equals wall time for every fit (e.g. 306.1 s CPU for 306.9 s wall at 80k): libsvm runs
on a single thread.

## Extrapolation

Power law `t = a * n^k` fitted on the three largest n (the smallest are dominated by overheads):

| Quantity | Exponent k | n = 100k | n = 200k | n = 511,012 (full pool) |
|---|---|---|---|---|
| Fit time | **2.07** | ~8 min | ~34 min | ~3.9 h |
| Predict time (50k test) | 0.93 | ~3.5 min | ~7 min | ~16 min |
| Support vectors | 0.84 | ~40k | ~72k | ~159k |

## Observations

- **Training time grows as n^2**, as expected for SMO-type solvers on a dense kernel problem.
  Doubling n multiplies the fit time by about 4.
- **Prediction time grows linearly with the number of support vectors**, which itself grows
  almost linearly with n (about 40% of the training points at 80k). At large n prediction is
  far from free: an exact SVM trained on 200k points needs minutes to label 50k samples.
- **Memory levels off from n ≈ 40k** (1.35 GB → 1.48 GB) because libsvm's kernel cache is capped
  at `cache_size = 1000` MB. Beyond this point the solver recomputes kernel rows instead of
  storing them, which is part of why the time exponent is slightly above 2.
- **Accuracy is still rising at 80k** (0.841 → 0.859 from 40k to 80k), so the largest n the exact
  SVM can reach matters for the comparison with the approximations.

## Decisions for the scaling run

| Decision | Value | Reason |
|---|---|---|
| n grid | 1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, full pool | 200k is the largest n the SVM is expected to finish; the full pool is kept to record where it stops |
| Fit time limit | 2 h (`timeout_s: 7200`) | 200k needs ~34 min alone; 4 parallel jobs typically slow memory-bound code by 1.2-1.5x, so 1 h would be marginal |
| Expected SVM outcome | ok up to 200k, timeout at the full pool | ~3.9 h extrapolated for 511k |
| Seeds | RBF SVM: 3; cheap models: 5; deterministic models: 1 at the full pool | Cost; 5 seeds allow a paired t-test |

## Sources

| File | Contents |
|---|---|
| `results/pilot/covtype/rbf_svm.csv` | Raw rows (protocol column reads `scaling`: the pilot used the scaling protocol with a reduced n grid) |
| `results/pilot/env/env_dc343f15a29f.json` | Machine and library snapshot |

The rows carry `git_commit = 11b82959e154-dirty`: the uncommitted changes at the time only
affected which seeds are scheduled (`max_seeds`, `deterministic`), not how a job is fitted or
measured.
