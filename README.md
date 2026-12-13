# SVM & kernel methods at scale

[![CI](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml/badge.svg)](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

How do kernel SVMs and their approximations scale? This repo measures **accuracy, training time
and peak memory** as the training set grows, on Covertype and Fashion-MNIST.

| Family | Models |
|---|---|
| Linear | Logistic regression, linear SVM |
| Exact kernel | RBF SVM (libsvm) |
| Kernel approximation | Random Fourier Features, Nyström (D = m = 1000, then a linear SVM) |
| Neural baseline | MLP |

## Key results

Test accuracy, training time and peak training memory (GiB) at the **largest n each model
reached**, averaged over seeds. One machine: Intel i7-9750H (6 cores), 32 GB RAM, Windows 11.

| Model | Covertype (pool 511k) | Fashion-MNIST (pool 50k) |
|---|---|---|
| RBF SVM | 0.875 at n = 200k, 50 min, 1.7 GiB; **timed out (2 h) on the full pool** | **0.895**, 4 min, 0.9 GiB |
| Random Fourier Features\* | 0.793, 17 min, 13.4 GiB | 0.857, 70 s, 1.6 GiB |
| Nyström\* | 0.778, 25 min, 13.4 GiB | 0.866, 92 s, 1.7 GiB |
| MLP\* | **0.939**, 14 min, 0.6 GiB | 0.886, 51 s, 0.6 GiB |
| Logistic regression | 0.727, 36 s, 0.6 GiB | 0.845, 60 s, 0.7 GiB |
| Linear SVM | 0.712, 73 s, 1.0 GiB | 0.837, 121 s, 1.3 GiB |

\* Default hyperparameters for now; their tuning is in progress. The other models are tuned on a
validation set ([Covertype](report/tuning_covtype.md), [Fashion-MNIST](report/tuning_fashion_mnist.md)).

- **The exact RBF SVM's training time grows as n^2** (exponent 2.07 on Covertype, 1.9 on
  Fashion-MNIST), so it reaches the full pool only on the smaller dataset. Its memory stays flat
  because libsvm caps its kernel cache.
- **With D = m = 1000 the approximations trail the exact SVM** by 8-10 points on Covertype and
  3-4 points on Fashion-MNIST, and at the full pool they use the most memory (a dense n × 1000
  feature matrix).
- **Feature scaling decides whether kernel methods work at all**: without it the RBF SVM falls to
  0.49 on Covertype ([ablation](report/ablation_covtype.md)).

| Covertype | Fashion-MNIST |
|---|---|
| ![Accuracy vs n, Covertype](results/figures/scaling/covtype/F1_acc_vs_n.png) | ![Accuracy vs n, Fashion-MNIST](results/figures/scaling/fashion_mnist/F1_acc_vs_n.png) |
| ![Training time vs n, Covertype](results/figures/scaling/covtype/F2_t_fit_vs_n.png) | ![Training time vs n, Fashion-MNIST](results/figures/scaling/fashion_mnist/F2_t_fit_vs_n.png) |

All figures: `results/figures/scaling/<dataset>/` (F1 accuracy, F2 training time, F3 memory,
F4 accuracy vs time, F7 prediction time and support vectors). Statistical tests (McNemar and
paired t-tests, Holm-corrected): `results/tables/scaling/<dataset>/`.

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
.\scripts\reproduce.ps1 -Mode quick     # ~7 min, trial run into results_local/
.\scripts\reproduce.ps1 -Mode full      # ~6 h, the scaling results into results/
```

Linux/Colab: `bash scripts/reproduce.sh quick|full`. Finished jobs are skipped, so an
interrupted run can simply be restarted. `full` runs each model from its tuned
`configs/experiment/<dataset>_<model>.yaml` when one exists, with the same parallelism as the
official run (4 jobs; 2 for RFF, Nyström and the MLP on Covertype, for memory).

| Output | Exact commands |
|---|---|
| Scaling runs, figures F1–F4, F7, statistical tests | `scripts/reproduce.ps1 -Mode full` |
| Hyperparameter tuning | [`report/tuning_covtype.md`](report/tuning_covtype.md), [`report/tuning_fashion_mnist.md`](report/tuning_fashion_mnist.md) (section *Commands*) |
| RBF SVM cost pilots | [`report/pilot_svc_covtype.md`](report/pilot_svc_covtype.md), [`report/pilot_svc_fashion_mnist.md`](report/pilot_svc_fashion_mnist.md) |
| Preprocessing and gamma ablations (F8, F9) | [`report/ablation_covtype.md`](report/ablation_covtype.md) |

Timings are only comparable within one machine: the analysis refuses to mix results from
different hosts in one figure.

## Status

| Experiment | Covertype | Fashion-MNIST |
|---|---|---|
| Hyperparameter tuning (linear models, RBF SVM) | Done | Done |
| RBF SVM cost pilot | Done | Done |
| Scaling with n, all six models | Done | Done |
| Preprocessing and gamma ablation | Done | — |
| Tuning of RFF, Nyström, MLP; kernel approximation error vs D/m | In progress | In progress |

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
