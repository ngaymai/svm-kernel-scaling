# Pilot: RBF SVM training cost on Fashion-MNIST

A short calibration run before the Fashion-MNIST scaling experiment, done the same way as the
Covertype pilot ([`pilot_svc_covtype.md`](pilot_svc_covtype.md)). It measures how the exact RBF
SVM's cost grows with n on high-dimensional data (d = 784), to fix the n grid and the time limit.
Timings are **uncontended**: one job at a time.

## Setup

| Item | Setting |
|---|---|
| Model | `SVC(kernel="rbf", C=8, gamma=1/784, cache_size=1000, tol=1e-3)` (tuned, see [`tuning_fashion_mnist.md`](tuning_fashion_mnist.md)) |
| Data | Fashion-MNIST, standardised; nested stratified training subsets of the pool, seed 0; evaluated on the standard 10,000-image test set |
| n | 5k, 10k, 20k, 40k, 50k (= the full pool) |
| Execution | One job at a time (`n_workers=1`), 6 BLAS threads (libsvm itself is single-threaded: CPU time = wall time), each job in its own process |
| Machine | `laptop-i7-9750h`: Intel i7-9750H (6 cores), 32 GB RAM, Windows 11, Python 3.10.11, scikit-learn 1.7.2 |
| Code | commit `b23a094`, clean working tree |

Command:

```powershell
python -m svmscale.run experiment=fashion_mnist_rbf_svm "protocol.n_grid=[5000,10000,20000,40000,null]" "protocol.seeds=[0]" n_workers=1 threads_per_job=6 "paths.results=results_local/pilot"
```

The pilot uses the scaling protocol, so its rows land in `results_local/pilot/scaling/fashion_mnist/`;
the committed copy is `results/pilot/fashion_mnist/` (moved by hand, with its env snapshot).

## Results

| n | Test accuracy | Fit (s) | Predict 10k (s) | Support vectors | Peak memory in fit (MB) |
|---|---|---|---|---|---|
| 5,000 | 0.8535 | 2.3 | 14.4 | 2,770 | 235 |
| 10,000 | 0.8634 | 9.2 | 24.9 | 4,852 | 308 |
| 20,000 | 0.8767 | 35.3 | 43.4 | 8,410 | 449 |
| 40,000 | 0.8895 | 128.7 | 77.9 | 14,690 | 753 |
| 50,000 | **0.8949** | **191.6** | 89.6 | 17,617 | 931 |

The whole pilot took 10.7 minutes.

## Scaling exponents

Power law `t = a * n^k` fitted on the three largest n:

| Quantity | Exponent k (3 largest n) | Exponent k (all 5 points) |
|---|---|---|
| Fit time | **1.85** | 1.93 |
| Predict time (10k test) | 0.80 | 0.80 |
| Support vectors | 0.81 | 0.80 |
| Peak memory in fit | 0.78 | 0.60 |

In the parallel scaling run (4 jobs at a time) the same fits were 1.3–2.2x slower and the
exponent fitted from n = 10k drops to 1.56: CPU contention inflates the small-n times more. Quote
the exponents above, measured one job at a time.

## Observations

- **The exact SVM trains on the full pool in about 3 minutes.** Fashion-MNIST's pool is ten times
  smaller than Covertype's (50k vs 511k), so the time limit never binds here; the scaling curve
  of this dataset covers the whole range for every model.
- **Fit time still grows close to n^2** (exponent 1.85-1.93), slightly below Covertype's 2.07.
  Each kernel evaluation costs more (784 features against 54), but fewer of them are needed:
  only 35% of the training points end up as support vectors at 50k, against 41% on Covertype
  at 80k.
- **Prediction is a large share of the cost at small n**: labelling 10k test images takes longer
  than training up to n = 20k, because every prediction evaluates the kernel against all
  support vectors in 784 dimensions.
- **Memory stays under 1 GB**: the kernel cache (1000 MB) is not yet full at 50k.
- **Accuracy is still rising at the full pool** (0.8895 → 0.8949 from 40k to 50k).

## Decisions for the scaling run

| Decision | Value | Reason |
|---|---|---|
| n grid | Unchanged protocol grid; on this dataset it resolves to 1k, 2k, 5k, 10k, 20k, 50k (full pool) | 100k and 200k exceed the pool and are dropped by the runner |
| Fit time limit | Unchanged, 2 h | The SVM needs ~3 min at the full pool; the limit only guards against failures |
| Expected SVM outcome | ok at every n | |
| Seeds | As on Covertype: RBF SVM 3, other models 5, deterministic models 1 at the full pool | Same rules for both datasets |
| Parallel jobs | The same `n_workers` for all six models on this dataset | Timings are only comparable within one machine and one execution setting |

## Sources

| File | Contents |
|---|---|
| `results/pilot/fashion_mnist/rbf_svm.csv` | Raw rows (protocol column reads `scaling`: the pilot used the scaling protocol with a reduced n grid) |
| `results/pilot/env/env_8b81424e3e94.json` | Machine and library snapshot |
