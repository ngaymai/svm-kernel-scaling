# Scaling benchmark with tuned hyperparameters (16 GB machine)

The final scaling benchmark: all six models, every one with hyperparameters tuned on the
validation set ([earlier tuning](tuning_covtype.md), [Fashion-MNIST](tuning_fashion_mnist.md),
[RFF, Nyström, MLP](tuning_approximations.md)), run on **one machine** so that training times and
memory are comparable. It replaces the earlier run in which RFF, Nyström and the MLP used default
hyperparameters. Every number here comes from `results_ptl/` (see *Sources*).

## Summary

- **Complete and clean:** 390 jobs, 389 `ok` and 1 expected timeout (exact RBF SVM on the full
  Covertype pool, stopped at 2 h); one machine, one clean commit (`96e6037`), every model tuned,
  every fit converged.
- **Reproducible:** the three models whose hyperparameters did not change (logistic regression,
  linear SVM, RBF SVM) give the same test accuracy as the earlier run on another machine and
  operating system (e.g. RBF SVM at n = 200k: 0.8751 in both).
- **Tuning closed part of the gap:** at n = 200k on Covertype, RFF rose from 0.789 to **0.826** and
  Nyström from 0.775 to **0.813**; the gap to the exact RBF SVM (0.875) shrank from 8.6 to 4.9
  points (RFF). On Fashion-MNIST Nyström is now within 0.9 points of the exact SVM at the full pool.
- **The approximations pay off in time only at large n:** they are slower than the exact SVM up to
  n = 50k and about 2x faster at n = 200k on Covertype; their memory (O(n D)) kept them from the
  full pool on 16 GB, where the exact SVM ran out of time.
- **The MLP is the most accurate model on Covertype** from n = 10k on, and the cheapest non-linear
  model in time and memory. Its alpha, tuned at n = 10k, is too strong at large n: an ablation
  with alpha = 1e-4 gains 2.2 points at the full pool (0.946 vs 0.923).

## Machine and environment

| Item | Setting |
|---|---|
| Host label | `ryzen5-7640hs-ubuntu` (the machine of the [RFF/Nyström/MLP tuning](tuning_approximations.md)) |
| CPU | AMD Ryzen 5 7640HS, 6 physical / 12 logical cores |
| RAM | 16 GB (15.3 GiB usable) |
| GPU | Not used (all models run on CPU) |
| OS | Ubuntu 24.04 (Linux 7.0.0-34-generic) |
| Python, libraries | Python 3.12.3; numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2 (as the earlier runs); OpenBLAS 0.3.29 |
| Threads | One BLAS thread per job |
| Parallel jobs | 4 for logistic regression, linear SVM, RBF SVM and MLP; 2 for RFF and Nyström (memory); **1** for Covertype RFF and Nyström at n = 200k |
| Commit | `96e6037` (clean) |
| Wall time | 445 min (15 Dec 2026), on mains power, sleep inhibited |
| Command | `nohup bash scripts/benchmark.sh > benchmark.log 2>&1 &` |
| Environment snapshots | `results_ptl/env/*.json` |

## Protocol

`protocol=scaling`, as in `scripts/reproduce.sh full`: stratified subsets of the training pool
with n in {1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, full pool}, evaluated on the **test** set
(Covertype 50,000, Fashion-MNIST 10,000), 5 seeds (3 for the RBF SVM; deterministic models run one
seed at the full pool), 2 h limit per fit (on a timeout larger n are skipped).

Two differences from the earlier run, both because of 16 GB of RAM (`scripts/benchmark.sh`):

1. **Covertype RFF and Nyström stop at n = 200k.** With D = m = 2000 a job measured 10.5 GiB there
   (pilot: 10.3 GiB); the full pool (511k) would need about 27 GB.
2. Fewer parallel jobs for the memory-heavy models (table above), which changes how much CPU
   contention their fit times include (see *Limitations*).

## Hyperparameters

| Model | Covertype | Fashion-MNIST |
|---|---|---|
| Logistic regression | C = 2 | C = 2^-7 |
| Linear SVM | C = 2^-3 | C = 2^-7 |
| RBF SVM | C = 32, gamma = 4/54 | C = 8, gamma = 1/784 |
| RFF | D = 2000, C = 8 | D = 4000, C = 2 |
| Nyström | m = 2000, C = 8 | m = 4000, C = 8 |
| MLP | 512-256, alpha = 0.01, lr = 0.003 | 512-256, alpha = 1e-4, lr = 1e-3 |

Files: `configs/experiment/<dataset>_<model>.yaml`; gamma is shared by the three kernel models.

## Results at the largest n each model reached

Test accuracy (mean over seeds), training time and peak training memory.

| Model | Covertype (pool 511k) | Fashion-MNIST (pool 50k) |
|---|---|---|
| RBF SVM | 0.875 at n = 200k, 33 min, 1.7 GiB; **timed out (2 h) on the full pool** | **0.895**, 2.8 min, 0.9 GiB |
| Random Fourier Features | 0.826 at n = 200k, 15 min, 10.5 GiB; full pool does not fit in 16 GB | 0.875, 2.6 min, 5.5 GiB |
| Nyström | 0.813 at n = 200k, 19 min, 10.6 GiB; full pool does not fit in 16 GB | 0.886, 4.1 min, 5.7 GiB |
| MLP | **0.923**, 7 min, 0.6 GiB | 0.888, 56 s, 0.6 GiB |
| Logistic regression | 0.727, 21 s, 0.7 GiB | 0.845, 42 s, 0.8 GiB |
| Linear SVM | 0.712, 61 s, 1.1 GiB | 0.837, 108 s, 1.4 GiB |

## Results at equal n

| Model | Covertype n = 200k: acc / macro-F1 | fit / predict | Fashion-MNIST n = 50k: acc / macro-F1 | fit / predict |
|---|---|---|---|---|
| RBF SVM | 0.875 / 0.832 | 1952 s / 154 s | **0.895 / 0.895** | 168 s / 51 s |
| Random Fourier Features | 0.826 / 0.771 | 906 s / 0.4 s | 0.875 / 0.875 | 155 s / 0.7 s |
| Nyström | 0.813 / 0.684 | 1117 s / 3.9 s | 0.886 / 0.886 | 244 s / 3.6 s |
| MLP | **0.916 / 0.868** | 272 s / 0.2 s | 0.888 / 0.887 | 56 s / 0.1 s |
| Logistic regression | 0.727 / 0.538 | 9 s / 0.02 s | 0.845 / 0.844 | 42 s / 0.03 s |
| Linear SVM | 0.712 / 0.457 | 35 s / 0.02 s | 0.837 / 0.834 | 108 s / 0.03 s |

Seeds: 5 for every model at Covertype n = 200k except the RBF SVM (3); at the Fashion-MNIST full
pool, RFF, Nyström and the MLP have 5 seeds and the deterministic models 1. Standard deviations
across seeds are at most 0.004 (Covertype n = 200k: RBF SVM 0.0008, RFF 0.0015, Nyström 0.0007,
MLP 0.0017).

## Comparison with the earlier run

Earlier run: `results/`, machine `laptop-i7-9750h` (Intel i7-9750H, 32 GB RAM, Windows 11), with
RFF and Nyström at D = m = 1000, C = 1 and the MLP at 256-128, alpha = 1e-4, lr = 1e-3 (defaults).

| Model | Covertype n = 200k: earlier → now | Fashion-MNIST n = 50k: earlier → now |
|---|---|---|
| RBF SVM (unchanged) | 0.8751 → 0.8751 | 0.8949 → 0.8949 |
| Logistic regression (unchanged) | 0.7270 → 0.7269 | 0.8450 → 0.8447 |
| Linear SVM (unchanged) | 0.7121 → 0.7121 | 0.8368 → 0.8368 |
| RFF (default → tuned) | 0.7890 → **0.8257** (+3.7) | 0.8570 → **0.8754** (+1.8) |
| Nyström (default → tuned) | 0.7753 → **0.8130** (+3.8) | 0.8658 → **0.8863** (+2.0) |
| MLP (default → tuned) | 0.9167 → 0.9158 (-0.1) | 0.8861 → 0.8876 (+0.2) |
| MLP at the Covertype full pool | 0.9375 → **0.9233 (-1.4)** | |

- The unchanged models reproduce to 4 decimals except logistic regression (difference of 0.0001 to
  0.0003, a few test samples), as in the earlier trial run on this machine.
- Fit times are not comparable across the two machines. For reference, the same RBF SVM fits at
  n = 200k took 2990 s there and 1952 s here.
- The tuned RFF and Nyström are slower than before (906 s vs 396 s for RFF at 200k) because D and
  C are larger: more features, and a larger C makes the linear solver take more iterations.
- **The tuned MLP is worse at the Covertype full pool** (see *Limitations*; an ablation is below).

## Observations

- **Exact RBF SVM:** fit time grows about as n^2.2 on Covertype on this machine (n from 10k to
  200k; with 4 parallel jobs, so including contention; the one-job [pilot](pilot_svc_covtype.md)
  measured 2.07). Extrapolating from 200k gives about 4 h at the full pool, consistent with the 2 h
  timeout. Prediction is also expensive: 154 s for the 50k test set at n = 200k.
- **Approximations:** fit time grows about linearly (n^1.2 on Covertype), so they cross the exact
  SVM between 50k and 100k: the RBF SVM is 0.6x as slow as RFF at 50k (i.e. faster), 1.3x as slow
  at 100k and 2.2x as slow at 200k (Nyström: 0.5x, 1.0x, 1.8x). The proposal's target of a 10x
  speed-up was not reached at the sizes that fit in 16 GB.
- **Memory is what limits the approximations:** 10.5 GiB at n = 200k with D = 2000, against
  1.7 GiB for the exact SVM, whose kernel cache is capped by libsvm. On this machine the exact SVM
  runs out of time and the approximations run out of memory before the full Covertype pool.
- **The accuracy gap to the exact kernel depends on the data:** 4.9 (RFF) and 6.2 (Nyström) points
  on Covertype at n = 200k, 2.0 and 0.9 points on Fashion-MNIST at 50k. The original paper reports
  the same pattern on Forest Cover (11.6% error for random features vs 2.2% for the exact SVM).
- **RFF vs Nyström:** on Covertype RFF is ahead at large n, mostly on the rare classes (macro-F1
  0.771 vs 0.684); on Fashion-MNIST Nyström is ahead (0.886 vs 0.875), as its validation scores
  predicted. At n = 10k on Covertype they were tied on validation, so the tuning set did not
  anticipate the larger-n ordering.
- **MLP:** most accurate on Covertype from n = 10k on (0.916 vs 0.875 for the RBF SVM at 200k),
  with fit time growing linearly and memory under 1 GiB. On Fashion-MNIST it is level with
  Nyström and 0.7 points behind the RBF SVM.
- **Linear models plateau** early (Covertype: 0.727 and 0.712 from n = 20k on): the data are not
  linearly separable, which is why kernels matter here.

## Limitations

- **CPU contention differs between models.** At Covertype n = 200k, RFF and Nyström ran one job at
  a time while the RBF SVM shared the CPU with three other jobs; the analysis flags this
  (`models ran with different numbers of parallel jobs`). The RBF SVM / RFF time ratio at 200k
  (2.2x) is therefore likely an overestimate in RFF's favour. The pilot SVC fit alone at 200k (on
  the other machine) is the reference for the exact SVM's solo cost.
- **Hyperparameters were tuned at n = 10k** and reused for every n. This matters most for the MLP
  on Covertype: alpha = 0.01, best at 10k, regularises too strongly at large n; with alpha = 1e-4
  it scores 2.2 points higher at the full pool (*MLP ablation*).
- **Covertype RFF and Nyström stop at 200k** because of 16 GB of RAM, and D = m = 2000 there (not
  the 4000 that scored best on validation) for the same reason.
- Timings and memory are only comparable within this machine; accuracies are comparable across
  machines.
- p-values in `results_ptl/tables/scaling/` are tiny because the test sets are large: read the
  differences and their confidence intervals.

## MLP ablation (alpha, Covertype)

The tuned MLP (512-256, lr = 0.003) rerun with **alpha = 1e-4 instead of 0.01**, everything else
unchanged: n >= 50k, 5 seeds, 4 parallel jobs (as in the main run), same machine and commit,
`results_ptl_ablation/`.

| n | alpha = 0.01 (tuned) | alpha = 1e-4 | Difference | Seeds where 1e-4 is better |
|---|---|---|---|---|
| 50k | 0.8784 ± 0.0066 | 0.8824 ± 0.0018 | +0.4 | 4 of 5 |
| 100k | 0.8988 ± 0.0065 | 0.9049 ± 0.0060 | +0.6 | 4 of 5 |
| 200k | 0.9158 ± 0.0017 | **0.9284** ± 0.0014 | **+1.3** | 5 of 5 |
| 511k (full pool) | 0.9233 ± 0.0033 | **0.9457** ± 0.0030 | **+2.2** | 5 of 5 |

- **The drop at the full pool comes from alpha.** With alpha = 1e-4 the MLP gains more the larger
  n is, up to 2.2 points (macro-F1 0.879 → 0.908) at the full pool, and also beats the earlier
  untuned 256-128 network there (0.9375).
- The reason is the tuning protocol: the best amount of regularisation shrinks as n grows, and
  alpha = 0.01 was chosen at n = 10k, where it was clearly best on validation (alpha = 1e-4
  scored 0.7917 vs 0.7965, more than one standard error behind). The ordering reverses at large n. The same holds for C in the SVMs; the MLP is simply the most sensitive.
- With alpha = 0.01 early stopping ends training sooner at the full pool (54 iterations on
  average vs 91), so it is also faster (417 s vs 643 s).
- **The main tables keep alpha = 0.01.** This ablation is evaluated on the test set, so choosing
  alpha from it would be selecting on test data. It shows the size of the effect; a fair fix is
  to tune at more than one n (e.g. 10k and 100k) on the validation set.

## Figures and tables

| Covertype | Fashion-MNIST |
|---|---|
| ![Accuracy vs n, Covertype](../results_ptl/figures/scaling/covtype/F1_acc_vs_n.png) | ![Accuracy vs n, Fashion-MNIST](../results_ptl/figures/scaling/fashion_mnist/F1_acc_vs_n.png) |
| ![Training time vs n, Covertype](../results_ptl/figures/scaling/covtype/F2_t_fit_vs_n.png) | ![Training time vs n, Fashion-MNIST](../results_ptl/figures/scaling/fashion_mnist/F2_t_fit_vs_n.png) |
| ![Peak memory vs n, Covertype](../results_ptl/figures/scaling/covtype/F3_peak_mem_vs_n.png) | ![Peak memory vs n, Fashion-MNIST](../results_ptl/figures/scaling/fashion_mnist/F3_peak_mem_vs_n.png) |

## Sources

| File | Contents |
|---|---|
| `results_ptl/scaling/<dataset>/<model>.csv` | Raw rows, one per (n, seed) |
| `results_ptl/figures/scaling/<dataset>/` | F1 accuracy and macro-F1, F2 fit time, F3 memory, F4 accuracy vs time, F7 prediction time and support vectors; `summary.csv` |
| `results_ptl/tables/scaling/<dataset>/compare_{rbf_svm,rff_svm}.csv` | McNemar and paired tests against the RBF SVM and RFF (Holm-corrected) |
| `results_ptl/env/*.json` | Machine and library snapshots |
| `results_ptl_ablation/scaling/covtype/mlp.csv` | MLP alpha ablation |
| `benchmark.log`, `ablation.log` | Run logs (not committed) |
