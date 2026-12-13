# Integration guide: adding models, running experiments, getting results

> For every team member. Goal: **you can do your part from this document alone, without editing
> the runner or asking whoever wrote it.** If you had to ask someone to continue, the document is
> at fault: add the question to section 8 "Common errors" (or open an Issue) so it gets fixed.
>
> Code architecture: [`architecture.md`](architecture.md).

## 0. What to read

| You want to | Read |
|---|---|
| Run something for the first time | 1, 2 |
| Add or tune a model | 1, 3, 4 (scenarios B, C), 6, 8 |
| Train on a Colab GPU and bring the results back | 4 (scenario D) |
| Get tables, figures and numbers for the report; review code | 1, 5, 6 |
| Find which file does what | 7 |

---

## 1. The picture in one minute

```
configs/dataset/<ds>.yaml        configs/preprocess/<p>.yaml       configs/model/<m>.yaml
  (fixed split, shared gamma)       (e.g. StandardScaler)             (the model's steps)
            │                               │                                 │
            ▼                               └──────────────┬──────────────────┘
  subset of n samples (seed) ─────────────►  Pipeline = preprocess.steps + model.steps
                                                           │
                       configs/protocol/<p>.yaml ──► n grid, seeds, timeout
                                                           │
                                     fit in its own subprocess (time, memory, timeout)
                                                           │
                                       predict on test ──► 1 CSV row ──► plots / stats
```

Three things to remember:
1. **One command for everything:** `python -m svmscale.run <choices>`.
2. **The runner puts the preprocessing steps in front of your model.** Do not add a
   `StandardScaler` to your model.
3. **Every kernel model shares one gamma** taken from `configs/dataset/<ds>.yaml`
   (write `${dataset.gamma}`).

---

## 2. First-time setup (about 10 minutes)

```powershell
git clone https://github.com/ngaymai/svm-kernel-scaling.git
```
```powershell
cd svm-kernel-scaling; python -m venv .venv; .venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt; pip install -e .[dev]
```
```powershell
pre-commit install
```
```powershell
Copy-Item configs/local/example.yaml configs/local/default.yaml
```
Edit `configs/local/default.yaml`: machine name (`host_label`, replace `CHANGE-ME` with your
hardware) and number of parallel jobs (`n_workers`) that suit your machine. This file is not
committed. `python -m svmscale.data.prepare --verify` also checks that your split is identical to
the committed one (`split_sha256` in `configs/dataset/<name>.yaml`); every run refuses a
different split.
```powershell
python -m svmscale.data.prepare
```
```powershell
python -m svmscale.run model=logreg dataset=covtype protocol=quick
```

The last command takes about a minute and prints a summary. Rows marked `ok` mean the
environment works. On Linux or Colab, activate the venv with `source .venv/bin/activate`
(Colab needs no venv).

---

## 3. Hydra in 5 minutes: four things

The repo uses [Hydra](https://hydra.cc) for configuration. You only need:

| # | To | Syntax | Example |
|---|---|---|---|
| 1 | Pick a file from a config group | `<group>=<file name>` | `model=rff_svm dataset=fashion_mnist protocol=quick` |
| 2 | Change one value | `<dotted.path>=<value>` | `model.hparams.C=8` |
| 3 | Run several combinations | add `-m`, values separated by commas | `-m "model.hparams.C=1,4,16"` |
| 4 | Use a saved combination | `experiment=<name>` | `experiment=covtype_rbf_svm` |

**PowerShell quoting:** values containing commas, brackets, parentheses or `$` must have the
**whole `key=value` in double quotes**:
```powershell
python -m svmscale.run -m "experiment=glob(covtype_*)" "protocol.seeds=[0,1,2]"
```

**Preview the jobs** (n, seed, already done or not) without running anything:
```powershell
python -m svmscale.run experiment=covtype_rbf_svm dry_run=true
```

**Print the final config** without running anything (useful when unsure which value is used):
```powershell
python -m svmscale.run experiment=covtype_rbf_svm --cfg job
```

---

## 4. Scenarios for adding models

### Scenario A: run an existing model, untuned

No new files. Start with `protocol=quick` (minutes); without it the full scaling protocol runs
(hours on Covertype).
```powershell
python -m svmscale.run model=nystroem_svm dataset=covtype protocol=quick
```
The rows have `params_status=default`: the analysis hides them unless `--include-default` is
given, and then draws them dashed (see 5.3).

### Scenario B: tuning is done, record the official parameters

1. Copy `templates/experiment.yaml` to `configs/experiment/<dataset>_<model>.yaml`, e.g.
   `covtype_rff_svm.yaml`, keeping the first line `# @package _global_`.
2. Edit it:
   ```yaml
   # @package _global_
   # configs/experiment/covtype_rff_svm.yaml  (the @package line must be the FIRST line)
   defaults:
     - override /dataset: covtype       # dataset
     - override /model: rff_svm         # file name in configs/model/
   model:
     params_status: tuned               # REQUIRED, otherwise hidden from figures
     hparams:                           # only the tuned values; names must exist in the model's hparams
       C: 8.0
       n_components: 2000
   ```
3. Quick check, then the real run:
   ```powershell
   python -m svmscale.run experiment=covtype_rff_svm protocol=quick
   ```
   ```powershell
   python -m svmscale.run experiment=covtype_rff_svm
   ```
4. Open a PR (section 6).

Tuning rules: tune on the validation set at n_tune = 10k, with the same number of
configurations as the other models; write the search space under `search_space` in the model
config so it can be reported.

**How to tune** (grid sweep on val with `protocol=tuning`, then read the selection):
```powershell
python -m svmscale.run -m model=rff_svm dataset=covtype protocol=tuning "model.hparams.C=0.5,2,8,32" "model.hparams.n_components=1000,2000,4000"
```
```powershell
python -m svmscale.analysis.tuning --dataset covtype
```
The second command prints each model's best configuration (val accuracy; ties go to the faster
fit; timeouts and non-converged fits are excluded), writes `tables/tuning/<ds>/best.csv` and
heatmaps to `figures/tuning/<ds>/`. If it warns that **the best point is on the edge of the
grid**, extend the grid in that direction and sweep again (finished jobs are skipped). The
dataset's shared gamma is fixed by the RBF SVM tuning (`configs/dataset/<ds>.yaml`); do not sweep
`dataset.gamma` for a single model.

### Scenario C: a custom model

**Step 1. Write the class** in `src/svmscale/models/<name>.py`, starting from
`templates/model_class.py`:

```python
# src/svmscale/models/random_features.py
"""Random Fourier Features (Rahimi & Recht, 2007) for the RBF kernel.

Formula: z(x) = sqrt(2/D) * cos(W^T x + b), W ~ N(0, 2*gamma*I), b ~ U[0, 2*pi].
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class RandomFourierFeatures(BaseEstimator, TransformerMixin):
    # (1) Declare every parameter in __init__ with a default, and ONLY store it under the same name.
    # (2) Randomness needs a parameter named exactly `random_state`; the runner sets it from the seed.
    def __init__(self, gamma=1.0, n_components=1000, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    # (3) Middle pipeline step: fit(X, y) returns self, plus transform(X).
    #     Last pipeline step: fit(X, y) returns self, plus predict(X).
    def fit(self, X, y=None):
        rng = np.random.default_rng(self.random_state)
        d = X.shape[1]
        self.W_ = rng.normal(0.0, np.sqrt(2 * self.gamma), size=(d, self.n_components)).astype(
            np.float32
        )
        self.b_ = rng.uniform(0.0, 2 * np.pi, size=self.n_components).astype(np.float32)
        return self

    def transform(self, X):
        return np.sqrt(2.0 / self.n_components) * np.cos(X @ self.W_ + self.b_)
```

The class contract (checked by the runner before any job starts):

| Required | Why |
|---|---|
| Inherit `BaseEstimator` (plus `TransformerMixin` for a transform step, `ClassifierMixin` for the last step) | The runner reads the parameter list to validate the config and set `random_state` |
| Parameters declared in `__init__` and stored under the same name | scikit-learn convention; otherwise `clone` and parameter checks break |
| The random parameter is called `random_state` | Any other name (e.g. `seed`) is not set by the runner, so every seed gives the same result. The runner warns |
| No scaling inside the class | The runner already adds the preprocessing steps |
| Learned attributes end with `_` (`W_`, `b_`) | sklearn convention separating parameters from fitted state |

PyTorch models follow the same contract: wrap the training loop in `fit` and inference in
`predict`.

**Step 2. Write the model config** `configs/model/<name>.yaml`, starting from
`templates/model_config.yaml`:

```yaml
# configs/model/rff_custom.yaml
name: rff_custom                 # UNIQUE in configs/model/; CSV file name and figure label
params_status: default           # leave default; the experiment file (scenario B) sets tuned
hparams:                         # parameters to tune; the steps below refer to them
  C: 1.0
  n_components: 1000
search_space:                    # search space, reported in the write-up
  C: "2^[-5:15:2]"
  n_components: [500, 1000, 2000, 4000]
steps:                           # do NOT add StandardScaler here
  - _target_: svmscale.models.random_features.RandomFourierFeatures   # <package>.<file>.<Class>
    gamma: ${dataset.gamma}      # the dataset's shared gamma, never set by hand
    n_components: ${model.hparams.n_components}
  - _target_: sklearn.svm.LinearSVC
    C: ${model.hparams.C}
    dual: auto
```

Two optional keys control seeds (neither changes the config hash):
- `max_seeds: k` runs only the first k seeds of the protocol, for expensive models
  (`rbf_svm` uses 3 of the 5 scaling seeds).
- `deterministic: true` runs one seed at n = full pool, where every seed sees the same data.
  Use it only when the fit has no randomness (true for SVC, logistic regression, primal
  LinearSVC; false for RFF, Nyström, MLP).

**Step 3. Check, then run:**
```powershell
python -m svmscale.run model=rff_custom dataset=covtype --cfg job
```
```powershell
pytest tests/unit/test_configs.py
```
```powershell
python -m svmscale.run model=rff_custom dataset=covtype protocol=quick
```

**Step 4.** Once tuned, follow scenario B with `override /model: rff_custom`. Open a PR.

**Editing the class and rerunning:** the runner notices that a file in `src/svmscale/models/`
changed and reruns the affected jobs. To force a rerun for any other reason, add `rerun=true`.

**Memory:** a feature map builds an n x D matrix. At n = 500k, D = 4000 in float32 that is about
8 GB per job. Return `float32` and lower `n_workers` before running a large D.

### Scenario D: train elsewhere (Colab GPU), evaluate on the main machine

> **Not implemented yet:** `protocol=export` and `protocol=evaluate` are a design only. Ask the
> runner maintainer when you need them.

For models too heavy for the main machine's CPU. You **do not write separate training code**:
run the repo's runner with `protocol=export`.

**On Colab:**
```python
!git clone https://github.com/ngaymai/svm-kernel-scaling.git repo
%cd repo
!pip install -q -r requirements.txt && pip install -q -e .
!python -m svmscale.data.prepare --dataset fashion_mnist
!python -m svmscale.run experiment=fmnist_mlp_torch protocol=export
```
The runner trains on the same split, preprocessing and parameters as everywhere else, and writes:
- `checkpoints/fashion_mnist/mlp_torch/seed0.joblib` ... (the model, **not committed**)
- `checkpoints_meta/fashion_mnist/mlp_torch/seed0.json` ... (metadata: sha256 of the model file,
  `split_sha256`, n, seed, parameters, training time, GPU/CPU, library versions, commit;
  **committed**)

**Bringing them back:**
1. Upload the `.joblib` files to a GitHub Release (or a shared drive) and put the link in the
   `url` field of each `.json`.
2. Commit the `.json` files through a PR.

**On the main machine:** download the `.joblib` files into `checkpoints/<dataset>/<model>/`,
then run the same experiment with `protocol=evaluate`:
```powershell
python -m svmscale.run experiment=fmnist_mlp_torch protocol=evaluate
```
The runner finds the metadata, checks the file's sha256 and the data's `split_sha256` (blocking
models trained on another split, i.e. test leakage), then only predicts. Missing files are
reported with their name and `url`.

Rows get `status=pretrained`: they appear in accuracy tables and statistical tests, **not in
training-time or memory figures**, because they were measured on other hardware. Colab training
time goes to `t_fit_reported_s`.

Only load checkpoints created by team members: `joblib.load` can run arbitrary code.

---

## 5. For report writers and reviewers

### 5.1 Tables and figures

The committed figures and tables are regenerated, without running any model, by:
```powershell
.\scripts\reproduce.ps1 -Mode full -SkipRun
```
or one step at a time (`--include-default` keeps the untuned models, drawn dashed, as in the
committed figures):
```powershell
python -m svmscale.analysis.plots --dataset covtype --include-default
```
```powershell
python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm --include-default
```
```powershell
python -m svmscale.analysis.stats --dataset covtype --reference rff_svm --include-default
```
- `results/figures/<protocol>/<dataset>/`: F1-F4 and F7, `.pdf` for the report, `.png` for a
  quick look, plus `summary.csv` (the numbers behind every figure).
- `results/tables/<protocol>/<dataset>/compare_<ref>.csv`: tests against the reference model.
- `results/tables/tuning/<dataset>/best.csv`, `results/figures/tuning/<dataset>/`: tuning results.
- [`report/`](../report/): write-ups of finished experiments (e.g. tuned hyperparameters).

Neither command runs a model; both finish in seconds. Markdown/LaTeX table generation
(`analysis/report.py`) is planned, not implemented.

### 5.2 Which numbers are official

- `results/` = **official** numbers, committed. The report uses only this directory. Only the
  machine assigned to official runs writes here, by setting `paths.results` in
  `configs/local/default.yaml`. Everyone else running `reproduce.ps1 -Mode full` passes
  `-Results results_local/full`, otherwise their rows mix with the official machine's and the
  analysis refuses the directory.
- `results_local/` = the **default** for every other run (trials, unconfigured machines); not
  committed, never in the report.
- Each `results/<protocol>/<dataset>/` holds numbers from one machine only, and from one BLAS
  thread setting (`threads_per_job`, default 1); `plots` and `stats` raise if either is mixed,
  and warn when models ran with different `n_workers` (CPU contention).
- `status=pretrained` rows = models trained elsewhere (scenario D), accuracy only.

### 5.3 Why a model is missing from a figure

`plots` logs what it hides and why: `params_status: default` (no experiment file yet), or more
than one configuration of the same model (only the latest `config_hash` is kept). Add
`--include-default` to show untuned models as dashed lines.

### 5.4 CSV columns (the common ones)

| Column | Meaning |
|---|---|
| `model`, `dataset`, `protocol` | Model, data, kind of experiment |
| `n_train`, `seed` | Training-set size and seed of the run |
| `status` | `ok`, `timeout` (time limit exceeded), `skipped` (a smaller n already timed out), `error`. Reserved, not produced yet: `skipped_oom_budget`, `pretrained` |
| `acc`, `macro_f1`, `balanced_acc` | Measured on the fixed test set (val set under `protocol=tuning`) |
| `t_fit_s`, `t_pred_s` | Training and prediction time in seconds |
| `peak_fit_mem_mb`, `baseline_mem_mb` | Peak process memory at the end of training, and memory after loading data; training's own share is the difference (figure F3) |
| `peak_mem_mb` | Peak of the whole job, including predicting the test set (much larger for RFF/Nyström) |
| `n_sv` | Number of support vectors (SVC only) |
| `converged` | `false` when the solver hit its iteration limit |
| `params_status` | `tuned` or `default` |
| `config_hash`, `src_hash`, `git_commit`, `host` | Traceability: which config, code, commit and machine |
| `n_workers` | Parallel jobs during measurement (affects timing through contention; mention in Limitations) |
| `threads_per_job` | BLAS threads of the job (1 by default, so fit times compare at equal threads) |
| `timeout_s` | Time limit for fit and for predict when the job ran |

### 5.5 Reviewing a PR

- [ ] CI is green
- [ ] A new experiment file has `params_status: tuned` and values matching tuning on **val**
- [ ] Kernel models use `${dataset.gamma}`, never their own gamma
- [ ] A new class does not scale data and has `random_state` if it is random
- [ ] The formula in the code matches the paper (module docstring states formula and source)
- [ ] No data, `.joblib` checkpoints or `results_local/` committed

---

## 6. Contribution workflow

1. Branch from `main`: `git switch -c feat/rff-custom`.
2. Small commits in English: `feat: ...`, `fix: ...`, `exp: ...`, `docs: ...`.
3. Before pushing: `ruff check .` and `pytest`.
4. Push and open a PR into `main` with `Closes #<issue>`. Wait for green CI and one review.
5. Merge with **Rebase and merge** or **Create a merge commit**, not Squash (keeps each
   person's commits).

CI checks that every file in `configs/model/` and `configs/experiment/` builds a model and fits
it on toy data. If CI is red, read the log, fix, push again.

---

## 7. Code map

Layers and interfaces in detail: [`architecture.md`](architecture.md).

| File | Does | Edited by |
|---|---|---|
| `src/svmscale/run.py` | Entry point; calls the layers below | Runner maintainer |
| `src/svmscale/data/` | Download, split, subsample | Runner maintainer |
| `src/svmscale/models/builder.py` | Builds the Pipeline from config, validates before running | Runner maintainer |
| `src/svmscale/experiment/` | Jobs, parallel execution with timeouts, time and memory measurement | Runner maintainer |
| `src/svmscale/tracking/` | CSV results, environment snapshots | Runner maintainer |
| `src/svmscale/analysis/` | Figures, tests, tuning selection | Runner maintainer; report writer reviews |
| `src/svmscale/models/<name>.py` | Custom models | Whoever implements that model |
| `configs/model/*.yaml`, `configs/experiment/*.yaml` | Models and tuned parameters | Whoever owns that model |
| `configs/dataset/`, `preprocess/`, `protocol/` | Data, preprocessing, measurement protocol | Runner maintainer (changes need team agreement) |
| `templates/` | Files to copy | Runner maintainer |

To change a file outside your part, open an Issue describing the need instead of editing it.

---

## 8. Common errors

| Message or symptom | Cause | Fix |
|---|---|---|
| `Could not override 'model'. No match in the defaults list` | Misspelled file name in `configs/model/` | Check the name; do not type the `.yaml` extension |
| `unknown parameter 'x'` (with *did you mean ...* or *valid: ...*) | The config's parameter name differs from `__init__` | Fix the name in the config or the class |
| `cannot import: ...` | Wrong class path, missing file, or an import error inside the file | Run `python -c "import svmscale.models.<file>"` to see the original error |
| `gamma is null` | The dataset config has no gamma | Set `gamma` in `configs/dataset/<dataset>.yaml` |
| Finishes at once, every job `done, skipped` | These jobs already have results for this config and code | As designed. To rerun: `rerun=true`. After raising `timeout_s`, `retry_timeouts=true` reruns only the timed-out and skipped jobs |
| `the local split ... differs from split_sha256` | Your download or library version produced a different split | Run `python -m svmscale.data.prepare --verify` and compare library versions with `requirements.txt` |
| `MixedThreadsError` from `plots`/`stats` | Rows of one directory ran with different `threads_per_job` | Rerun the affected model with the same setting (default 1), or pass `--allow-mixed-threads` for a draft |
| Every seed gives identical results | The class has no `random_state` parameter | Rename the random parameter to `random_state` |
| Model missing from a figure | `params_status` is still `default`, or several configurations | See 5.3 |
| Results not in `results/` | No `configs/local/default.yaml` pointing `paths.results` at `results/`, so they went to `results_local/` | Look in `results_local/`; official numbers come from the assigned machine |
| PowerShell syntax error or Hydra reads a wrong value | Missing double quotes around a value with `,` `[` `(` `$` | Quote the whole `key=value` |
| `MemoryError` with a feature-map model | n x D too large for the current worker count | Lower `n_workers` (e.g. `n_workers=2` on the command line), return float32 |
| LinearSVC very slow, `converged=false` | C too large for this dataset | Use smaller C (the tuning grid goes down to 2^-15) |
