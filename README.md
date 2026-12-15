# SVM & kernel methods at scale

[![CI](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml/badge.svg)](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

How do kernel SVMs and their approximations scale? This repo measures **accuracy, training time
and peak memory** as the training set grows, on Covertype and Fashion-MNIST.

| Family | Models |
|---|---|
| Linear | Logistic regression, linear SVM |
| Exact kernel | RBF SVM (libsvm) |
| Kernel approximation | Random Fourier Features, Nyström (D = m = 2000 on Covertype, 4000 on Fashion-MNIST, then a linear SVM) |
| Neural baseline | MLP |

## Key results

Test accuracy, training time and peak training memory (GiB) at the **largest n each model
reached**, averaged over seeds. **Every model is tuned** on a validation set
([Covertype](report/tuning_covtype.md), [Fashion-MNIST](report/tuning_fashion_mnist.md),
[RFF, Nyström, MLP](report/tuning_approximations.md)). One machine: AMD Ryzen 5 7640HS (6 cores),
16 GB RAM, Ubuntu 24.04, one BLAS thread per job. Details: [`report/benchmark_ptl.md`](report/benchmark_ptl.md).

| Model | Covertype (pool 511k) | Fashion-MNIST (pool 50k) |
|---|---|---|
| RBF SVM | 0.875 at n = 200k, 33 min, 1.7 GiB; **timed out (2 h) on the full pool** | **0.895**, 2.8 min, 0.9 GiB |
| Random Fourier Features | 0.826 at n = 200k, 15 min, 10.5 GiB; full pool does not fit in 16 GB | 0.875, 2.6 min, 5.5 GiB |
| Nyström | 0.813 at n = 200k, 19 min, 10.6 GiB; full pool does not fit in 16 GB | 0.886, 4.1 min, 5.7 GiB |
| MLP | **0.923**, 7 min, 0.6 GiB | 0.888, 56 s, 0.6 GiB |
| Logistic regression | 0.727, 21 s, 0.7 GiB | 0.845, 42 s, 0.8 GiB |
| Linear SVM | 0.712, 61 s, 1.1 GiB | 0.837, 108 s, 1.4 GiB |

**At equal n** (test set: 50k Covertype, 10k Fashion-MNIST images):

| Model | Covertype n = 200k: acc / macro-F1 | fit / predict | Fashion-MNIST n = 50k: acc / macro-F1 | fit / predict |
|---|---|---|---|---|
| RBF SVM | 0.875 / 0.832 | 1952 s / 154 s | **0.895 / 0.895** | 168 s / 51 s |
| Random Fourier Features | 0.826 / 0.771 | 906 s / 0.4 s | 0.875 / 0.875 | 155 s / 0.7 s |
| Nyström | 0.813 / 0.684 | 1117 s / 3.9 s | 0.886 / 0.886 | 244 s / 3.6 s |
| MLP | **0.916 / 0.868** | 272 s / 0.2 s | 0.888 / 0.887 | 56 s / 0.1 s |
| Logistic regression | 0.727 / 0.538 | 9 s / 0.02 s | 0.845 / 0.844 | 42 s / 0.03 s |
| Linear SVM | 0.712 / 0.457 | 35 s / 0.02 s | 0.837 / 0.834 | 108 s / 0.03 s |

- **The exact RBF SVM's training time grows close to n^2** (exponent 2.07 on Covertype, 1.85 on
  Fashion-MNIST, measured one job at a time in the [pilots](report/pilot_svc_covtype.md)), so it
  reaches the full pool only on the smaller dataset. On Covertype the full pool hit the 2-hour
  budget; extrapolation gives about 4 hours. Prediction is costly too (154 s for the 50k test
  set at n = 200k).
- **The approximations grow about linearly, but pay off only at large n:** on Covertype they are
  slower than the exact SVM up to 50k and about 2x faster at 200k. Their memory grows as n x D
  (10.5 GiB at 200k with D = 2000), so on 16 GB they stop at 200k, while the exact SVM's memory
  stays flat (libsvm caps its kernel cache) but its time runs out.
- **Tuning closed part of the gap to the exact kernel:** at n = 200k on Covertype RFF rose from
  0.789 to 0.826 and Nyström from 0.775 to 0.813 (untuned: D = m = 1000, C = 1); the remaining gap
  is 4.9 and 6.2 points and falls mostly on the rare classes (macro-F1 0.832 vs 0.771 and 0.684).
  On Fashion-MNIST Nyström is within 0.9 points of the exact SVM.
- **The MLP is the most accurate model on Covertype** from n = 10k on, with linear time and under
  1 GiB of memory. Its alpha (0.01, tuned at n = 10k) is too strong at large n: with alpha = 1e-4
  it reaches 0.946 at the full pool ([ablation](report/benchmark_ptl.md#mlp-ablation-alpha-covertype)).
- **Feature scaling has to match γ**: with γ tuned on standardised features, dropping the scaling
  makes the RBF SVM fall to 0.49 on Covertype ([ablation](report/ablation_covtype.md)).

| Covertype | Fashion-MNIST |
|---|---|
| ![Accuracy vs n, Covertype](results_ptl/figures/scaling/covtype/F1_acc_vs_n.png) | ![Accuracy vs n, Fashion-MNIST](results_ptl/figures/scaling/fashion_mnist/F1_acc_vs_n.png) |
| ![Training time vs n, Covertype](results_ptl/figures/scaling/covtype/F2_t_fit_vs_n.png) | ![Training time vs n, Fashion-MNIST](results_ptl/figures/scaling/fashion_mnist/F2_t_fit_vs_n.png) |

All figures: `results_ptl/figures/scaling/<dataset>/` (F1 accuracy, F2 training time, F3 memory,
F4 accuracy vs time, F7 prediction time and support vectors). Statistical tests (McNemar and
paired t-tests, Holm-corrected): `results_ptl/tables/scaling/<dataset>/`. The earlier run with
untuned RFF, Nyström and MLP (Intel i7-9750H, 32 GB, Windows 11) stays in `results/`; the two are
compared in [`report/benchmark_ptl.md`](report/benchmark_ptl.md#comparison-with-the-earlier-run).

## Quick start

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt; pip install -e .[dev]
python -m svmscale.data.prepare --verify              # download + fixed split, ~400 MB
python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
```

Every run is driven by [Hydra](https://hydra.cc) configs: pick a `model`, `dataset` and
`protocol` (or a tuned `experiment`), add `dry_run=true` to preview the jobs. Each fit runs in its
own process with a timeout, and every result is one row in a CSV.

## Reproduce

```powershell
.\scripts\reproduce.ps1 -Mode quick     # ~4 min, trial run into results_local/
.\scripts\reproduce.ps1 -Mode full      # ~6 h, the scaling results into results/
```

Linux/Colab: `bash scripts/reproduce.sh quick|full`. On a 16 GB Linux machine use
`bash scripts/benchmark.sh` instead (~7.5 h): the same protocol with all six models tuned, Covertype
RFF and Nyström capped at n = 200k and fewer parallel jobs for memory
([details](report/benchmark_ptl.md#protocol)). Finished jobs are skipped, so an
interrupted run can simply be restarted. `full` runs each model from its tuned
`configs/experiment/<dataset>_<model>.yaml` when one exists, with the same parallelism as the
official run (4 jobs; 2 for RFF, Nyström and the MLP on Covertype, for memory).

| Output | Exact commands |
|---|---|
| Scaling runs, figures F1–F4, F7, statistical tests | `bash scripts/benchmark.sh` (16 GB, Linux; current results) or `scripts/reproduce.ps1 -Mode full` |
| Hyperparameter tuning | [`report/tuning_covtype.md`](report/tuning_covtype.md), [`report/tuning_fashion_mnist.md`](report/tuning_fashion_mnist.md) (section *Commands*); RFF, Nyström, MLP: `bash scripts/tune.sh`, [`report/tuning_approximations.md`](report/tuning_approximations.md) |
| RBF SVM cost pilots | [`report/pilot_svc_covtype.md`](report/pilot_svc_covtype.md), [`report/pilot_svc_fashion_mnist.md`](report/pilot_svc_fashion_mnist.md) |
| Preprocessing and gamma ablations (F8, F9) | [`report/ablation_covtype.md`](report/ablation_covtype.md), [`report/ablation_fashion_mnist.md`](report/ablation_fashion_mnist.md) |
| Clean-checkout reproducibility check | [`report/reproducibility.md`](report/reproducibility.md) |

Timings are only comparable within one machine and one thread setting: the analysis refuses to
mix results from different hosts or different BLAS threads per job in one figure.

## Limitations

- **Hyperparameters are tuned once, at n = 10k** on the validation set, and reused for every n.
  At small n the SVC's C (32 on Covertype) is too large: at n = 1k it scores 0.656, below the
  linear SVM (0.692). At large n the MLP's alpha (0.01 on Covertype) is too strong: with
  alpha = 1e-4 it scores 0.946 instead of 0.923 at the full pool, +1.3 points already at 200k
  ([MLP ablation](report/benchmark_ptl.md#mlp-ablation-alpha-covertype), evaluated on test, so
  not used to change the tuned value).
- **Parallel jobs share the CPU.** Every job uses one BLAS thread, but jobs ran 4 at a time (2 for
  RFF and Nyström, and 1 for Covertype RFF and Nyström at n = 200k, for memory), so fit times
  include different amounts of contention: the RBF SVM / RFF time ratio at 200k (about 2x) likely
  favours RFF. The pilots ran one job at a time; the fitted exponents are quoted from them.
- **16 GB of RAM** caps Covertype RFF and Nyström at n = 200k and at D = m = 2000 (D = 4000 scored
  higher on validation but needs about 22 GB at 200k).
- **The timeout is a budget, not a limit of the method**: the SVC on the full Covertype pool was
  stopped at 2 hours.
- **p-values are tiny because the test sets are large** (50k and 10k), so even small differences
  are significant; read the differences and their 95% confidence intervals. The SVC has 3 seeds
  (McNemar on seed 0); the other models have 5 seeds, and deterministic models run one seed at
  the full pool.
- **The γ ablation is evaluated on the test set** to describe sensitivity; it was not used to
  choose γ.
- Memory is the process's peak at the end of fit, including the loaded data.
- The current results (`results_ptl/`) ran at commit `96e6037` (clean) on one machine; the earlier
  run (`results/`) at `8e736ff` and `36425cd`.

## Status

| Experiment | Covertype | Fashion-MNIST |
|---|---|---|
| Hyperparameter tuning (linear models, RBF SVM) | Done | Done |
| RBF SVM cost pilot | Done | Done |
| Scaling with n, all six models (RFF, Nyström, MLP untuned; `results/`) | Done | Done |
| Preprocessing and gamma ablation | Done | Done (gamma only) |
| Tuning of RFF, Nyström, MLP | Done | Done |
| Scaling with n, all six models tuned (16 GB machine) | Done | Done |
| MLP alpha ablation | Done | – |
| Kernel approximation error vs D/m (Long) | In progress | In progress |

## Repository layout

```
configs/      Hydra configs: dataset, model, preprocess, protocol, experiment
src/svmscale/ data, models, experiment runner, tracking, analysis
tests/        unit and integration tests (pytest)
scripts/      reproduce.ps1 / reproduce.sh
templates/    starting points for new models and experiments
results/      official results: CSVs, predictions, figures, tables
report/       write-ups of finished experiments
docs/         architecture and integration guide
```

## Documentation

- [Architecture](docs/architecture.md): layers, interfaces, how one run works
- [Integration guide](docs/integration_guide.md): adding a model, tuning, reading results, common errors
