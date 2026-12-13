# SVM & kernel methods at scale

[![CI](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml/badge.svg)](https://github.com/ngaymai/svm-kernel-scaling/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

How do kernel SVMs and their approximations scale? This repo measures **accuracy, training time
and peak memory** as the training set grows, on Covertype and Fashion-MNIST.

| Family | Models |
|---|---|
| Linear | Logistic regression, linear SVM |
| Exact kernel | RBF SVM (libsvm) |
| Kernel approximation | Random Fourier Features, Nyström |
| Neural baseline | MLP |

## Quick start

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt; pip install -e .[dev]
python -m svmscale.data.prepare --verify              # download + fixed split, ~400 MB
python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
```

Every run is driven by [Hydra](https://hydra.cc) configs: pick a `model`, `dataset` and
`protocol`, add `dry_run=true` to preview the jobs. Each fit runs in its own process with a
timeout, and every result is one row in a CSV.

## Reproduce

```powershell
.\scripts\reproduce.ps1 -Mode quick     # ~7 min, trial run into results_local/
.\scripts\reproduce.ps1 -Mode full      # hours, official results into results/
```

Linux/Colab: `bash scripts/reproduce.sh quick|full`. Finished jobs are skipped, so an
interrupted run can simply be restarted.

| Output | Command |
|---|---|
| Figures F1–F4, F7 (accuracy, time, memory vs n) | `python -m svmscale.analysis.plots --dataset <ds>` |
| Statistical tests vs the RBF SVM | `python -m svmscale.analysis.stats --dataset <ds> --reference rbf_svm` |
| Hyperparameter tuning tables and heatmaps | `python -m svmscale.analysis.tuning --dataset <ds>` |
| Preprocessing and gamma ablations (F8, F9) | `python -m svmscale.analysis.ablation --dataset <ds>` |

## Results

| Experiment | Status |
|---|---|
| Hyperparameter tuning, Covertype | Done: [`report/tuning_covtype.md`](report/tuning_covtype.md) |
| Hyperparameter tuning, Fashion-MNIST | Done: [`report/tuning_fashion_mnist.md`](report/tuning_fashion_mnist.md) |
| RBF SVM cost pilot, Covertype | Done: [`report/pilot_svc_covtype.md`](report/pilot_svc_covtype.md) |
| RBF SVM cost pilot, Fashion-MNIST | Done: [`report/pilot_svc_fashion_mnist.md`](report/pilot_svc_fashion_mnist.md) |
| Scaling with n, Covertype | Done: figures in `results/figures/scaling/covtype/`, tests in `results/tables/scaling/covtype/` (RFF, Nystroem, MLP still untuned) |
| Preprocessing and gamma ablation, Covertype | Done: [`report/ablation_covtype.md`](report/ablation_covtype.md) |
| Scaling with n, Fashion-MNIST | Done: figures in `results/figures/scaling/fashion_mnist/`, tests in `results/tables/scaling/fashion_mnist/` (RFF, Nystroem, MLP still untuned) |

## Repository layout

```
configs/      Hydra configs: dataset, model, preprocess, protocol, experiment
src/svmscale/ data, models, experiment runner, tracking, analysis
tests/        unit and integration tests (pytest)
scripts/      reproduce.ps1 / reproduce.sh
templates/    starting points for new models and experiments
results/      official results: CSVs, figures, tables
report/       write-ups of finished experiments
docs/         architecture and integration guide
```

## Documentation

- [Architecture](docs/architecture.md): layers, interfaces, how one run works
- [Integration guide](docs/integration_guide.md): adding a model, tuning, reading results, common errors
