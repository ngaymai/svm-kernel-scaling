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
reached**, averaged over seeds. One machine: Intel i7-9750H (6 cores), 32 GB RAM, Windows 11,
one BLAS thread per job.

| Model | Covertype (pool 511k) | Fashion-MNIST (pool 50k) |
|---|---|---|
| RBF SVM | 0.875 at n = 200k, 50 min, 1.7 GiB; **timed out (2 h) on the full pool** | **0.895**, 4 min, 0.9 GiB |
| Random Fourier Features\* | 0.793, 18 min, 13.4 GiB | 0.857, 70 s, 1.6 GiB |
| Nyström\* | 0.778, 29 min, 13.3 GiB | 0.866, 92 s, 1.7 GiB |
| MLP\* | **0.937**, 17 min, 0.5 GiB | 0.886, 51 s, 0.6 GiB |
| Logistic regression | 0.727, 36 s, 0.6 GiB | 0.845, 60 s, 0.7 GiB |
| Linear SVM | 0.712, 73 s, 1.0 GiB | 0.837, 121 s, 1.3 GiB |

\* Default hyperparameters for now (D = m = 1000, C = 1); their tuning is in progress. The other
models are tuned on a validation set ([Covertype](report/tuning_covtype.md),
[Fashion-MNIST](report/tuning_fashion_mnist.md)).

The table above compares models at different n on Covertype. **At equal n** (test set: 50k
Covertype, 10k Fashion-MNIST images):

| Model | Covertype n = 200k: acc / macro-F1 | fit / predict | Fashion-MNIST n = 50k: acc / macro-F1 | fit / predict |
|---|---|---|---|---|
| RBF SVM | 0.875 / 0.832 | 50 min / **474 s** | **0.895 / 0.895** | 248 s / **92 s** |
| Random Fourier Features\* | 0.789 / 0.698 | 396 s / 0.5 s | 0.857 / 0.856 | 70 s / 0.4 s |
| Nyström\* | 0.775 / 0.587 | 476 s / 2.9 s | 0.866 / 0.864 | 92 s / 1.0 s |
| MLP\* | **0.917 / 0.873** | 261 s / 0.6 s | 0.886 / 0.886 | 51 s / 0.1 s |
| Logistic regression | 0.727 / 0.537 | 15 s / 0.03 s | 0.845 / 0.844 | 60 s / 0.07 s |
| Linear SVM | 0.712 / 0.457 | 35 s / 0.03 s | 0.837 / 0.834 | 121 s / 0.06 s |

- **The exact RBF SVM's training time grows close to n^2** (exponent 2.07 on Covertype, 1.85 on
  Fashion-MNIST, measured one job at a time in the [pilots](report/pilot_svc_covtype.md)), so it
  reaches the full pool only on the smaller dataset. On Covertype the full pool hit the 2-hour
  budget; the pilot extrapolates about 4 hours. Its prediction time grows with the number of
  support vectors: 474 s for the 50k test set at n = 200k.
- **At equal n, the untuned approximations trail the exact SVM** by 8.6 (RFF) and 10.0 (Nyström)
  points on Covertype and 3-4 points on Fashion-MNIST. Covertype is imbalanced, and macro-F1
  shows the gap mostly falls on the rare classes (SVC 0.832 vs Nyström 0.587).
- **At the full pool the approximations use the most memory** (about 13 GiB on Covertype). The
  n × 1000 feature matrix itself is 3.8 GiB in float64; the rest is most likely copies made by the
  linear solver. The SVC's memory stays flat because libsvm caps its kernel cache.
- **Feature scaling has to match γ**: with γ tuned on standardised features, dropping the scaling
  makes the RBF SVM fall to 0.49 on Covertype ([ablation](report/ablation_covtype.md)).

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
.\scripts\reproduce.ps1 -Mode quick     # ~4 min, trial run into results_local/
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
| Preprocessing and gamma ablations (F8, F9) | [`report/ablation_covtype.md`](report/ablation_covtype.md), [`report/ablation_fashion_mnist.md`](report/ablation_fashion_mnist.md) |
| Clean-checkout reproducibility check | [`report/reproducibility.md`](report/reproducibility.md) |

Timings are only comparable within one machine and one thread setting: the analysis refuses to
mix results from different hosts or different BLAS threads per job in one figure.

## Limitations

- **Hyperparameters are tuned once, at n = 10k** on the validation set, and reused for every n.
  At small n the SVC's C (32 on Covertype) is too large: at n = 1k it scores 0.656, below the
  linear SVM (0.692). RFF, Nyström and the MLP are not tuned yet.
- **Parallel jobs share the CPU.** Every job uses one BLAS thread, but jobs ran 4 at a time (2 for
  RFF, Nyström and the MLP on Covertype, for memory), so fit times include some contention; the
  pilots ran one job at a time. The fitted exponents are quoted from the pilots for this reason.
  The MLP's fit time is the noisiest.
- **The timeout is a budget, not a limit of the method**: the SVC on the full Covertype pool was
  stopped at 2 hours.
- **p-values are tiny because the test sets are large** (50k and 10k), so even small differences
  are significant; read the differences and their 95% confidence intervals. The SVC has 3 seeds
  (McNemar on seed 0); the other models have 5 seeds, and deterministic models run one seed at
  the full pool.
- **The γ ablation is evaluated on the test set** to describe sensitivity; it was not used to
  choose γ.
- Memory is the process's peak at the end of fit, including the loaded data.
- Fashion-MNIST ran at commit `8e736ff` and the Covertype RFF, Nyström and MLP rows at `36425cd`
  (the last two flagged `-dirty` only because the RFF rerun had rewritten tracked prediction
  files; the code was unchanged). The models' code is the same in both commits.

## Status

| Experiment | Covertype | Fashion-MNIST |
|---|---|---|
| Hyperparameter tuning (linear models, RBF SVM) | Done | Done |
| RBF SVM cost pilot | Done | Done |
| Scaling with n, all six models | Done | Done |
| Preprocessing and gamma ablation | Done | Done (gamma only) |
| Tuning of RFF, Nyström, MLP; kernel approximation error vs D/m (Long) | In progress | In progress |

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
