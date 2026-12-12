# SVM & kernel methods at scale

Compares linear SVM, RBF-kernel SVM, Random Fourier Features, Nyström, logistic regression and an
MLP on **accuracy, training time and memory** as the training set grows (Covertype,
Fashion-MNIST).

> Status: the code base is complete; Covertype hyperparameters are tuned
> ([`report/tuning_covtype.md`](report/tuning_covtype.md)). The main scaling runs have not been done yet.

## Installation

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .[dev]
pre-commit install
```

On Linux/macOS: `source .venv/bin/activate`.

## Data

Download and create the fixed pool / val / test split defined in `configs/dataset/*.yaml`. The
first run takes a few minutes and about 400 MB of disk:

```powershell
python -m svmscale.data.prepare --verify
```

| Dataset | Split | pool | val | test |
|---|---|---|---|---|
| Covertype | random, stratified, seed 0 | 511,012 | 20,000 | 50,000 |
| Fashion-MNIST | standard 10k test set kept | 50,000 | 10,000 | 10,000 |

## Running experiments

```powershell
python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
```

Preview the jobs without running them: add `dry_run=true`. Several models at once:
`-m "model=logreg,linear_svm,rbf_svm,rff_svm,nystroem_svm,mlp"`. Per-machine settings (parallel
jobs, machine name): copy `configs/local/example.yaml` to `configs/local/default.yaml`.
Details: [`docs/integration_guide.md`](docs/integration_guide.md).

## Analysing results

```powershell
python -m svmscale.analysis.plots --dataset covtype
```
```powershell
python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm
```

By default these read `results/` and the `scaling` protocol; add `--root results_local --protocol quick`
for trial runs and `--include-default` to include untuned models. Figures go to
`<root>/figures/<protocol>/<dataset>/`, test tables to `<root>/tables/<protocol>/<dataset>/`.

## Checks

```powershell
ruff check .
pytest
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Code architecture, layers, interfaces |
| [`docs/integration_guide.md`](docs/integration_guide.md) | Adding models, running experiments, getting results |
| [`report/`](report/) | Experimental outputs (e.g. tuned hyperparameters) |

## Reproducing the results

One command reruns everything: data preparation -> experiments -> figures -> statistical tests.

```powershell
.\scripts\reproduce.ps1 -Mode quick
```
```powershell
.\scripts\reproduce.ps1 -Mode full -Workers 4 -HostLabel <machine-name>
```

On Linux/macOS/Colab: `bash scripts/reproduce.sh quick` or `bash scripts/reproduce.sh full`.

| Mode | What it does | Writes to | Time (i7-9750H, 4 workers) |
|---|---|---|---|
| `quick` | n in {1k, 5k}, 1 seed, untuned models included | `results_local/reproduce/` | about 7 minutes |
| `full` | `scaling` protocol: n from 1k to the full pool, 3 seeds, 1-hour timeout | `results/` | hours (overnight) |

The script only calls the commands in the table below. Finished jobs are skipped, so rerunning
after an interruption is safe. Other options: `-Datasets covtype`, `-Models rbf_svm,logreg`,
`-SkipRun` (only redraw figures and rerun tests), `-IncludeDefault`.

### Figures and tables <-> commands

Paths are relative to the results directory (`results/` in full mode); `<ds>` is `covtype` or
`fashion_mnist`.

| In the report | File | Command |
|---|---|---|
| F1. Accuracy / macro-F1 vs n | `figures/scaling/<ds>/F1_acc_vs_n.pdf`, `F1_macro_f1_vs_n.pdf` | `python -m svmscale.analysis.plots --dataset <ds>` |
| F2. Training time vs n | `figures/scaling/<ds>/F2_t_fit_vs_n.pdf` | same |
| F3. Peak memory vs n | `figures/scaling/<ds>/F3_peak_mem_vs_n.pdf` | same |
| F4. Accuracy vs training time (Pareto) | `figures/scaling/<ds>/F4_acc_vs_t_fit.pdf` | same |
| F7. Prediction time, support vectors vs n | `figures/scaling/<ds>/F7_t_pred_vs_n.pdf`, `F7_n_sv_vs_n.pdf` | same |
| Numbers behind the figures | `figures/scaling/<ds>/summary.csv` | same |
| Tests against the RBF SVM | `tables/scaling/<ds>/compare_rbf_svm.csv` | `python -m svmscale.analysis.stats --dataset <ds> --reference rbf_svm` |
| Raw results | `scaling/<ds>/<model>.csv`, machine snapshots in `env/` | `python -m svmscale.run -m "model=..." dataset=<ds>` |
| Hyperparameter tuning (C x gamma heatmap, selection) | `figures/tuning/<ds>/tune_<model>.pdf`, `tables/tuning/<ds>/best.csv` | `python -m svmscale.analysis.tuning --dataset <ds>` (sweep commands: `configs/protocol/tuning.yaml`) |

Not yet covered (added when those experiments are fixed): the scaling ablation, gamma
sensitivity, and the kernel-approximation figures (F5, F6).
