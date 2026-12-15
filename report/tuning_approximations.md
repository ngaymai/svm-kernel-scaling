# Hyperparameter tuning: Random Fourier Features, Nyström, MLP

Tuning of the three models that the scaling runs had used with default parameters
(`D = m = 1000, C = 1`; MLP `256-128`). Every value here comes from the committed result files
under `results_ptl/` (see *Sources*); regenerate the tables and figures with
`python -m svmscale.analysis.tuning --root results_ptl --dataset <dataset>`.

**Status:** final for all three models. The selected values are in
`configs/experiment/<dataset>_{rff_svm,nystroem_svm,mlp}.yaml` and are used by
`scripts/benchmark.sh`.

## Machine and environment

These results were produced on a different machine from the earlier tuning and scaling runs
(`laptop-i7-9750h`, Windows 11). Accuracies do not depend on the machine (a trial run on this
machine reproduced 21 of 24 committed accuracies to 4 decimals; the other 3 differ by 0.0001,
i.e. 1-5 test samples, from floating-point differences between operating systems), but **fit
times and memory are only comparable within this machine**.

| Item | Setting |
|---|---|
| Host label (`configs/local/default.yaml`) | `ryzen5-7640hs-ubuntu` |
| CPU | AMD Ryzen 5 7640HS, 6 physical / 12 logical cores |
| RAM | 16 GB (15.3 GiB usable; `ram_gb` 14.9 in the snapshot) |
| GPU | Not used (all models run on CPU) |
| OS | Ubuntu 24.04 (Linux 7.0.0-34-generic), dual boot |
| Python | 3.12.3 (the earlier runs used 3.10.11; library versions are identical) |
| Libraries | numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, pandas 2.3.3, hydra-core 1.3.8; OpenBLAS 0.3.29 |
| Parallelism | 1 job at a time, 6 BLAS threads per job (`n_workers=1 threads_per_job=6`) |
| Time limit | 1800 s per fit (`protocol=tuning` default) |
| Wall time | about 10 h (14-15 Dec 2026), of which about 5 h are the 10 timed-out jobs; plus about 10 min for the wider MLP grid (15 Dec) |
| Environment snapshots | `results_ptl/env/*.json` |

Notes on the run:
- The laptop suspended once (lid closed) during the Covertype RFF sweep. Suspension pauses a job
  without changing its result; at most one job's fit time is affected. Fit times are used here
  only to break ties.
- `git_commit` is `d80538108067-dirty`: the runs used commit `d805381` plus the uncommitted
  changes committed together with this report (recording `hparams`, the `top_`/`best_per_D_`
  tables, `scripts/tune.sh`). The model code is unchanged.

## Protocol

Same as the earlier tuning ([Covertype](tuning_covtype.md), [Fashion-MNIST](tuning_fashion_mnist.md)).

| Item | Setting |
|---|---|
| Tuning set | Stratified subset of the pool, n = 10,000, seed 0 |
| Evaluation | Accuracy on the **validation** set (Covertype 20,000, Fashion-MNIST 10,000); the test set is never used |
| Kernel | gamma is **not** tuned: RFF and Nyström use the shared gamma\* of the RBF SVM (Covertype 4/54, Fashion-MNIST 1/784), so all three approximate the same kernel |
| Selection rule | Highest val accuracy; ties go to the faster fit; timeouts and non-converged fits excluded. Standard error of the best score `sqrt(p(1-p)/n_val)` is about 0.003 on both datasets: differences below it are treated as ties |
| D and m | A budget, not a free hyperparameter: larger D is (almost) always more accurate and costs memory linearly. D is chosen by the memory budget of the largest n to be run on this 16 GB machine, then C is taken at that D |

## Grids

| Model | Grid | Configurations |
|---|---|---|
| RFF, Nyström | C in 2^{-5, -3, ..., 15} x D (m) in {500, 1000, 2000, 4000} | 44 per dataset |
| MLP | hidden {128, 256-128, 512-256} x alpha 10^{-5, -4, -3, -2} x learning rate {3e-4, 1e-3, 3e-3} | 36 per dataset |
| MLP, widened (best point was on the edge) | Covertype: hidden {512-256, 1024-512} x alpha {1e-3, 1e-2, 1e-1} x lr {3e-3, 1e-2}; Fashion-MNIST: hidden 1024-512 x alpha {1e-4, 1e-3} x lr {3e-4, 1e-3} | +10 / +4 |

Command: `bash scripts/tune.sh` (equivalent to the `python -m svmscale.run -m protocol=tuning ...`
sweeps listed in the script).

## Selected values

| Dataset | Model | Selected | Val accuracy | Exact RBF SVM (val) |
|---|---|---|---|---|
| Covertype | RFF | **D = 2000, C = 8** | 0.7716 | 0.7864 |
| Covertype | Nyström | **m = 2000, C = 8** | 0.7712 | 0.7864 |
| Fashion-MNIST | RFF | **D = 4000, C = 2** | 0.8667 | 0.8743 |
| Fashion-MNIST | Nyström | **m = 4000, C = 8** | 0.8719 | 0.8743 |
| Covertype | MLP | **512-256, alpha = 0.01, lr = 0.003** | 0.7965 | 0.7864 |
| Fashion-MNIST | MLP | **512-256, alpha = 1e-4, lr = 1e-3** | 0.8717 | 0.8743 |

**Why D = 2000 on Covertype** although D = 4000 scores higher (RFF 0.7770, Nyström 0.7839):
feature memory grows linearly with D, and the earlier runs measured about 5.5 GiB per job at
n = 200k with D = 1000. **Pilot** (Nyström, m = 2000, C = 8, n = 200k, seed 0, one job alone,
`results_ptl_pilot/`): peak memory **10.3 GiB** (10,535 MB), fit **1122 s**, so D = 2000 fits when
one job runs at a time. D = 4000 would need about 22 GiB, above this machine's RAM, and even
D = 2000 does not fit at the full pool (about 27 GB at 511k): on Covertype RFF and Nyström stop at
n = 200k in the benchmark. On
Fashion-MNIST the pool is 50k, so D = 4000 needs an estimated 5-6 GiB per job at the full pool.
RFF and Nyström use the same D on each dataset so that they are compared at equal cost.

## Validation accuracy grids

Covertype, RFF (`-` = timeout at 1800 s):

| C \ D | 500 | 1000 | **2000** | 4000 |
|---|---|---|---|---|
| 2^-5 | 0.6832 | 0.7068 | 0.7156 | 0.7171 |
| 2^-3 | 0.7163 | 0.7311 | 0.7436 | 0.7474 |
| 2^-1 | 0.7303 | 0.7472 | 0.7568 | 0.7609 |
| 2^1 | 0.7355 | 0.7556 | 0.7678 | 0.7711 |
| **2^3** | 0.7363 | 0.7582 | **0.7716** | 0.7770 |
| 2^5 | 0.7350 | 0.7571 | 0.7676 | 0.7765 |
| 2^7 | 0.7318 | 0.7520 | 0.7593 | 0.7711 |
| 2^9 | 0.7246 | 0.7450 | 0.7513 | 0.7578 |
| 2^11 | 0.7183 | 0.7404 | 0.7428 | - |
| 2^13 | 0.7113 | 0.7368\* | - | - |
| 2^15 | 0.7096\* | 0.7363\* | - | - |

Covertype, Nyström:

| C \ m | 500 | 1000 | **2000** | 4000 |
|---|---|---|---|---|
| 2^-5 | 0.6945 | 0.7083 | 0.7133 | 0.7171 |
| 2^-3 | 0.7180 | 0.7316 | 0.7410 | 0.7470 |
| 2^-1 | 0.7246 | 0.7413 | 0.7542 | 0.7628 |
| 2^1 | 0.7292 | 0.7475 | 0.7652 | 0.7760 |
| **2^3** | 0.7322 | 0.7524 | **0.7712** | 0.7839 |
| 2^5 | 0.7338 | 0.7532 | 0.7685 | 0.7836 |
| 2^7 | 0.7342 | 0.7506 | 0.7630 | 0.7727 |
| 2^9 | 0.7328 | 0.7462 | 0.7544 | 0.7600 |
| 2^11 | 0.7306 | 0.7428 | 0.7472 | - |
| 2^13 | 0.7272\* | 0.7392\* | - | - |
| 2^15 | 0.7244\* | 0.7390\* | - | - |

Fashion-MNIST, RFF:

| C \ D | 500 | 1000 | 2000 | **4000** |
|---|---|---|---|---|
| 2^-5 | 0.7920 | 0.8005 | 0.8031 | 0.8046 |
| 2^-3 | 0.8204 | 0.8325 | 0.8376 | 0.8369 |
| 2^-1 | 0.8264 | 0.8487 | 0.8531 | 0.8584 |
| **2^1** | 0.8239 | 0.8472 | 0.8554 | **0.8667** |
| 2^3 | 0.8149 | 0.8330 | 0.8447 | 0.8608 |
| 2^5 | 0.8049 | 0.8164 | 0.8289 | 0.8529 |
| 2^7 | 0.7956 | 0.8005 | 0.8180 | 0.8476 |
| 2^9 | 0.7891 | 0.7929 | 0.8162 | 0.8440 |
| 2^11 | 0.7831 | 0.7870 | 0.8150 | 0.8445 |
| 2^13 | 0.7805 | 0.7861 | 0.8151 | 0.8443 |
| 2^15 | 0.7788 | 0.7855 | 0.8156 | 0.8437 |

Fashion-MNIST, Nyström:

| C \ m | 500 | 1000 | 2000 | **4000** |
|---|---|---|---|---|
| 2^-5 | 0.7867 | 0.7946 | 0.8008 | 0.8041 |
| 2^-3 | 0.8207 | 0.8307 | 0.8365 | 0.8422 |
| 2^-1 | 0.8414 | 0.8497 | 0.8565 | 0.8608 |
| 2^1 | 0.8511 | 0.8619 | 0.8668 | 0.8695 |
| **2^3** | 0.8545 | 0.8615 | 0.8676 | **0.8719** |
| 2^5 | 0.8531 | 0.8565 | 0.8627 | 0.8658 |
| 2^7 | 0.8489 | 0.8522 | 0.8542 | 0.8602 |
| 2^9 | 0.8453 | 0.8438 | 0.8460 | 0.8561 |
| 2^11 | 0.8427 | 0.8364 | 0.8397 | 0.8544 |
| 2^13 | 0.8409 | 0.8299 | 0.8364 | 0.8540 |
| 2^15 | 0.8410 | 0.8247\* | 0.8360 | 0.8540 |

\* `LinearSVC` did not converge (hit `max_iter = 5000`); excluded from selection.

## Observations

- **The best C is stable across D**: C = 8 for RFF at every D on Covertype; C = 8 for Nyström at
  m = 2000 and 4000 on both datasets (at smaller m, C = 32 or 128 differs from C = 8 by less
  than one standard error). Every best point lies inside the grid, with accuracy falling on both
  sides.
- **Large C is both worse and expensive**: every timeout (10 on Covertype) and every
  non-converged fit is at C >= 2048, where accuracy is well below the best. They do not affect
  the selection.
- **At equal dimension, Nyström is closer to the exact kernel than RFF**: at D = m = 4000 it is
  within one standard error of the exact RBF SVM on both datasets (Covertype 0.7839 vs 0.7864,
  Fashion-MNIST 0.8719 vs 0.8743), while RFF trails by 0.8-0.9 points. This agrees with Yang et
  al. (NIPS 2012): Nyström's data-dependent landmarks approximate the kernel better.
- **Accuracy keeps rising with D** up to 4000 on both datasets; the D = 4000 column is reported
  as an ablation, even where memory rules it out for the scaling runs.
- **MLP is the most accurate model at n = 10k on Covertype** (0.7965 vs 0.7864 for the exact RBF
  SVM).

## MLP

The first grid put the best point on its edge (largest network on both datasets; on Covertype
also the largest alpha and learning rate), so it was widened.

Covertype, best configurations (46 in total; standard error of the best 0.0028):

| Hidden | alpha | lr | Val accuracy | Fit (s) |
|---|---|---|---|---|
| 1024-512 | 1e-3 | 3e-3 | 0.7975 | 10.6 |
| **512-256** | **1e-2** | **3e-3** | **0.7965** | 5.0 |
| 1024-512 | 1e-2 | 3e-3 | 0.7941 | 12.1 |
| 512-256 | 1e-3 | 3e-3 | 0.7939 | 4.6 |
| 512-256 | 1e-1 | 3e-3 | 0.7834 | 2.9 |

Fashion-MNIST, best configurations (40 in total; standard error 0.0033):

| Hidden | alpha | lr | Val accuracy | Fit (s) |
|---|---|---|---|---|
| **512-256** | **1e-4** | **1e-3** | **0.8717** | 7.4 |
| 1024-512 | 1e-3 | 3e-4 | 0.8699 | 15.6 |
| 512-256 | 1e-3 | 3e-4 | 0.8697 | 6.7 |
| 1024-512 | 1e-4 | 3e-4 | 0.8684 | 19.0 |

- **Covertype:** 1024-512 is 0.0010 ahead of 512-256, about a third of the standard error. By the
  one-standard-error rule the smaller network is kept (a quarter of the weights, half the fit
  time). Alpha and learning rate are now inside the grid (alpha 0.1 and lr 0.01 are worse); the
  hidden size is still at the edge of the grid, but doubling it no longer helps measurably.
- **Fashion-MNIST:** the larger 1024-512 does not improve (best 0.8699), so 512-256 is interior.
- Tuned at n = 10k; a larger network may pay off at larger n, which this tuning cannot show
  (the same limitation as C for the SVMs).

## Sources

| File | Contents |
|---|---|
| `results_ptl/tuning/<dataset>/{rff_svm,nystroem_svm,mlp}.csv` | Raw rows, one per configuration (with `hparams`) |
| `results_ptl/tables/tuning/<dataset>/best.csv` | Best configuration per model |
| `results_ptl/tables/tuning/<dataset>/best_per_D_<model>.csv` | Best C at each D (m) |
| `results_ptl/tables/tuning/<dataset>/top_<model>.csv` | Ten best configurations, gap to the best, within one standard error |
| `results_ptl/tables/tuning/<dataset>/grid_<model>.csv` | Full grid |
| `results_ptl/figures/tuning/<dataset>/tune_<model>.{pdf,png}` | C x D heatmaps |
| `results_ptl/env/*.json` | Machine and library snapshot of each run |
| `results_ptl_pilot/scaling/covtype/nystroem_svm.csv` | Memory and time pilot at n = 200k (its test accuracy was not used for any choice) |
