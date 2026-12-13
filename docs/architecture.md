# Source code architecture

> The reference for how the code is organised. [`integration_guide.md`](integration_guide.md)
> covers day-to-day usage and points back here.
>
> Attribution: parts of the design follow
> [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) **[LHT]**,
> [fast_krr](https://github.com/pratikrathore8/fast_krr) **[fast_krr]**,
> [Falkon](https://github.com/FalkonML/falkon) **[Falkon]** and
> [ReHLine-reproduce](https://github.com/softmin/ReHLine-reproduce) **[ReHLine]**.
> Untagged parts are this project's own design.

---

## 1. Goals and principles

| Goal | Design principle |
|---|---|
| Reproducible | Every choice lives in a committed config; each result row records the config hash, code hash, commit and machine |
| Correct time and memory measurements | Every fit runs in **its own child process**; the main process never fits |
| Long runs survive interruptions | Results are appended row by row; rerunning skips finished jobs |
| Others can add models without touching the runner | A model is a list of sklearn-style steps declared in YAML (`_target_`) |
| Easy to read and review | Clear layers; one job per module; type hints and docstrings |

Out of scope: a general framework, plugin systems, databases, web UIs. This repo serves one study.

---

## 2. Directory layout

**src-layout**: the code is a package installed with `pip install -e .`, so imports behave the
same everywhere (laptops, Colab, tests, CI).

```
svm-kernel-scaling/
├── pyproject.toml              # metadata, dependencies, ruff and pytest settings
├── requirements.txt            # pinned versions (pip freeze)
├── README.md
├── .gitignore
├── .pre-commit-config.yaml     # ruff before every commit [fast_krr]
├── .github/workflows/ci.yml
│
├── configs/                    # Hydra; see section 5
│   ├── config.yaml
│   ├── dataset/  preprocess/  model/  protocol/  experiment/
│   ├── paths/                  # every path [LHT]
│   └── local/                  # PER-MACHINE settings, not committed [LHT]
│
├── src/svmscale/
│   ├── run.py                  # main entry point: python -m svmscale.run ...
│   ├── config.py               # plain-dict conversion, hashing, schema validation
│   │
│   ├── data/                   # DATA LAYER
│   │   ├── datasets.py         # raw loaders: covtype, fashion_mnist, toy
│   │   ├── splits.py           # fixed test/val/pool split, .npy files, split_sha256
│   │   ├── sampling.py         # nested stratified subsets by (n, seed)
│   │   └── prepare.py          # CLI: python -m svmscale.data.prepare
│   │
│   ├── models/                 # MODEL LAYER
│   │   ├── builder.py          # build the Pipeline from config, set random_state, validate
│   │   └── ...                 # custom model implementations (empty for now)
│   │
│   ├── experiment/             # EXECUTION LAYER
│   │   ├── jobs.py             # Job, job list from config, ordering, skipping finished jobs
│   │   ├── executor.py         # N parallel child processes, timeouts, skip larger n
│   │   ├── worker.py           # runs INSIDE the child: load data, fit, predict, measure
│   │   ├── measure.py          # timers, peak RSS (Windows, Linux, macOS)
│   │   └── metrics.py          # accuracy, macro-F1, balanced accuracy; #SV, model size
│   │
│   ├── tracking/               # TRACKING LAYER
│   │   ├── results.py          # ResultStore: CSV schema, append, finished keys
│   │   └── env.py              # environment snapshot: CPU, RAM, versions, BLAS, commit
│   │
│   ├── analysis/               # ANALYSIS LAYER (reads results only, never runs models)
│   │   ├── ablation.py         # CLI: python -m svmscale.analysis.ablation (E5)
│   │   ├── load.py             # read and filter CSVs
│   │   ├── plots.py            # CLI: python -m svmscale.analysis.plots
│   │   ├── stats.py            # CLI: python -m svmscale.analysis.stats
│   │   └── tuning.py           # CLI: python -m svmscale.analysis.tuning
│   │
│   └── utils/
│       ├── hashing.py          # stable hashes for dicts and files
│       ├── issues.py           # Issue, ConfigError: readable config errors and warnings
│       └── logging.py          # shared logging setup
│
├── tests/
│   ├── unit/                   # per module, fast
│   └── integration/            # real child processes on toy data
│
├── scripts/
│   ├── reproduce.ps1           # the exact commands behind every report figure/table [fast_krr, ReHLine]
│   └── reproduce.sh            # Linux/Colab version
├── templates/                  # starting points for new experiment files and models
├── docs/
├── report/                     # experimental outputs written up for the report
├── data/                       # NOT committed: raw/, processed/
├── results/                    # committed: report results (CSV, figures/, tables/, env/)
└── results_local/              # NOT committed: trial runs, machines not assigned to official runs
```

**Dependency rules between layers** (arrow = may import):

```
run.py ─► experiment ─► models ─► (sklearn, numpy)
             │    └───► data
             └────────► tracking
analysis ─► tracking, data
utils ◄── every layer
```
- `data`, `models` and `tracking` **do not import each other** and never import `experiment`.
- `analysis` never imports `models` or `experiment`: analysis reads CSVs and never trains.
- No global mutable state; everything is passed as arguments.

---

## 3. What one command does

```
python -m svmscale.run experiment=covtype_rbf_svm
        │
        ▼
[run.py]  Hydra composes the config
        │  config.to_plain(cfg) -> plain dict (${...} resolved)
        ▼
[config.validate + models/builder.validate]  build every step without fitting
        │  any error -> stop and print the file, step and parameter at fault
        ▼
[experiment/jobs.plan]  (n, seed) jobs from the protocol
        │  drop jobs whose key is already finished in the ResultStore (unless rerun=true)
        │  order: increasing n, seeds interleaved (so a timeout at n can skip larger n)
        │  dry_run=true -> print the job table (n, seed, key, done or not) and exit [fast_krr]
        ▼
[experiment/executor.execute]  at most n_workers child processes at once
        │   each job: a freshly spawned process ──► [worker.run_job]
        │                                          load .npy, take the subset, baseline memory
        │                                          build pipeline, fit (timed), predict (timed)
        │                                          metrics, peak RSS, save predictions
        │                                          send the result dict through a Pipe
        │   fit timeout -> kill, status=timeout, larger n of the same seed -> skipped
        │   predict timeout -> kill, status=timeout, t_fit_s kept, nothing skipped
        ▼
[tracking/results.append]  one CSV row as soon as each job ends
        ▼
[run.py]  summary: ok / timeout / skipped / error, CSV path
```

**Why a fresh child process per job:**
- The measured peak RSS belongs to that fit alone, including libsvm's C++ memory.
- A timeout can kill the process; there is no safe way to stop a running `fit` in-process.
- A fit that runs out of memory does not bring down the whole run.

**Easy-to-miss details:**
- BLAS thread counts (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) must be set
  **in the environment before the child starts**, because numpy reads them at import time.
- Windows uses `spawn`: payloads are plain (picklable) dicts; no Hydra objects or large arrays
  are passed. The worker loads its data from disk.
- Data is stored as float32 `.npy` so the worker can use `np.load(..., mmap_mode="r")`.
- The fit timeout starts when the worker reports its data is loaded, so process start-up and
  imports (2-3 s on Windows) are not counted.

---

## 4. Module interfaces

Signatures and responsibilities only; this is the contract that code and tests follow.

### data

```python
# datasets.py
SPLIT_TYPE: dict[str, Literal["known", "random"]]   # [Falkon] KnownSplitDataset / RandomSplitDataset
    # fashion_mnist: "known" (keeps the standard 10k test set); covtype, toy: "random"
def load_raw(name: str, data_home: Path, **loader_options) -> RawData
    """RawData has X (float32), y (int64, labels 0..k-1) and, for split_type="known", X_test, y_test."""

# splits.py
@dataclass(frozen=True)
class SplitSpec:                       # every parameter that defines a split
    name, split_type, split_seed, val_size, test_size | None, options
    @classmethod
    def from_config(cls, cfg) -> SplitSpec    # from configs/dataset/<name>.yaml, validated
def make_split(spec: SplitSpec, root: Path, force: bool = False) -> Path
    """known: keep the test set, carve val out of train; random: stratified test and val.
    Writes root/processed/<name>/{X,y,idx}_{pool,val,test}.npy and meta.json (last).
    Same spec: no-op. Different spec: SplitMismatchError unless force=True."""
def load_part(name, part: Literal["pool", "val", "test"], root, mmap=True) -> tuple[X, y]
def split_sha256(name, root) -> str      # from meta.json
def verify_split(name, root) -> bool     # recompute from the files and compare with meta.json

# sampling.py
def nested_subsample(y_pool: np.ndarray, n: int | None, seed: int) -> np.ndarray
    """Indices of a stratified subset. Same seed: n1 < n2 => subsample(n1) ⊂ subsample(n2).
    n=None: the whole pool."""

# prepare.py  (CLI)
#   python -m svmscale.data.prepare [--dataset ...] [--check] [--verify] [--force]
```

### config and models

```python
# config.py  (package top level; lower layers never import Hydra)
def config_dir() -> Path                        # $SVMSCALE_CONFIG_DIR, ./configs, or the repo's configs/
def compose(overrides=()) -> DictConfig         # same as the command line; for tests and tools
def to_plain(cfg) -> dict                       # resolve ${...}, drop hydra, absolute paths
def validate(cfg) -> list[Issue]                # group schemas + unused hparams + builder.validate
def load(cfg) -> tuple[dict, list[Issue]]       # errors -> ConfigError listing all of them
def config_hash(plain) -> str                   # hash of dataset + preprocess + model
```

```python
# builder.py
def build_pipeline(preprocess_steps: list[dict], model_steps: list[dict], seed: int) -> Pipeline
    """Instantiate each step from _target_; set random_state = seed wherever it exists."""
def validate(cfg: dict) -> list[Issue]       # resolved dict; uses preprocess + model
    """Builds without fitting. Errors: class cannot be imported, unknown parameter (with a
    suggestion), invalid value, gamma is null, class not a BaseEstimator, missing
    predict/transform. Warnings: 'seed' without 'random_state', a scaler inside model.steps,
    random_state set in the config."""
def source_hash(*step_lists: list[dict]) -> str
    """Hash of the svmscale files that _target_ points to (empty for library classes only)."""
```

### experiment

```python
# jobs.py
@dataclass(frozen=True)
class Job:
    key: str        # hash(config_hash, src_hash, split_part, n_train, seed)
    n_train: int
    seed: int

def resolve_n_grid(n_grid, pool_size) -> tuple[list[int], list[int]]   # null -> pool; drop n > pool
def plan(*, config_hash, src_hash, split_part, n_values, seeds, done, rerun,
         max_seeds=None, deterministic=False, pool_size=None) -> tuple[todo, all_jobs]
def describe(all_jobs, todo) -> str                                    # table for dry_run=true

# executor.py
def execute(jobs, make_payload, on_result, *, n_workers, timeout_s, threads_per_job=None) -> Summary
    """One freshly spawned process per job, talking through a Pipe. Two limits, both timeout_s:
    fit counts from 'started' (data loaded), predict counts from 'fitted'. Fit timeout -> kill,
    status=timeout, jobs of the same seed with larger n (pending or already running) ->
    status=skipped. Predict
    timeout -> kill, status=timeout, t_fit_s kept, nothing skipped (the question is up to which
    n a model can be trained). A child that dies abnormally (e.g. out of memory) -> status=error.
    A child that has not loaded its data after START_TIMEOUT_S (900 s) is killed as an error.
    BLAS threads per job are set in the environment before spawning (threads_per_job,
    default 1 from config.yaml; null = physical cores / n_workers)."""

# worker.py
def run_job(payload: dict, conn: Connection) -> None
    """In the child: load .npy, subsample, build the pipeline, send 'started', fit, send
    'fitted' (t_fit, memory), predict, measure, save predictions, send 'result'.
    Never raises: failures become status=error with a shortened traceback."""

# measure.py   (called inside the job's child process)
class Timer: ...             # context manager: .elapsed (perf_counter), .cpu (process_time)
def peak_rss_mb() -> float   # Windows: psutil peak_wset; Linux: ru_maxrss (KB); macOS: ru_maxrss (B)
def current_rss_mb() -> float
class ConvergenceMonitor: ...  # captures sklearn ConvergenceWarning: .converged, .messages

# metrics.py
def classification_metrics(y_true, y_pred) -> dict      # acc, macro_f1, balanced_acc
def model_stats(model) -> dict    # n_sv, n_params, n_iter, D_or_m (n_components), model_bytes (pickle)
```

### tracking

```python
# results.py
SCHEMA: list[str]            # fixed column list
DONE_STATUSES = {ok, timeout, skipped, skipped_oom_budget, pretrained}   # error is retried;
                             # the last two are reserved, not produced yet
def result_path(root, protocol, dataset, model) -> Path   # <root>/<protocol>/<dataset>/<model>.csv
def preds_path(root, protocol, dataset, model, config_hash, n_train, seed) -> Path
def save_predictions(path, y_pred) -> None
class ResultStore:
    def __init__(self, path: Path): ...      # header differs from SCHEMA -> SchemaMismatchError
    def done_keys(self, retry_timeouts=False) -> set[str]  # latest status in DONE_STATUSES;
                                             # retry_timeouts reopens timeout/skipped jobs
    def hosts(self) -> set[str]
    def append(self, row: dict) -> None      # rejects unknown columns, appends, flush + fsync

# env.py
def snapshot(host_label=None) -> dict     # OS, CPU, RAM, GPU, library versions, BLAS, commit + dirty
def save_snapshot(snap, out_dir) -> Path  # env_<hash>.json; the same environment reuses the file
```

### analysis

```python
# load.py
def load_results(root, protocol, dataset, *, include_default=False, allow_mixed_hosts=False,
                 allow_mixed_threads=False) -> pd.DataFrame
    """Read every CSV in <root>/<protocol>/<dataset>/ and filter, logging each step:
    several hosts -> MixedHostsError; drop params_status=default (unless include_default);
    keep the latest config_hash per model; keep the latest row per key; several
    threads_per_job values -> MixedThreadsError; different n_workers -> warning."""
def summarize(df, metric, statuses=("ok",)) -> pd.DataFrame   # mean, std, count per (model, n)
def timeouts(df) -> pd.DataFrame                              # (model, n) with timed-out jobs
def machine_ram_gb(df, root) -> float | None                  # from env/<env_file>

# plots.py   CLI: python -m svmscale.analysis.plots --dataset covtype [--root --protocol --include-default]
MODEL_STYLE: dict          # fixed colour + marker per model (colour-blind-checked palette)
def plot_metric_vs_n(df, metric="acc") -> Figure     # F1 (hollow marker: mean over the seeds that finished)
def plot_time_vs_n(df, metric="t_fit_s") -> Figure   # F2 (log-log, n and n^2 guides, x = fit timeout); F7 t_pred
def plot_memory_vs_n(df, ram_gb=None) -> Figure      # F3 (horizontal line at machine RAM)
def plot_pareto(df, metric="acc") -> Figure          # F4 (accuracy vs t_fit, Pareto front)
def plot_n_sv_vs_n(df) -> Figure                     # F7 (#SV vs n)
def summary_table(df) -> pd.DataFrame                # numbers behind every figure -> summary.csv
# Writes <root>/figures/<protocol>/<dataset>/{F*.png,F*.pdf,summary.csv}

# stats.py   CLI: python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm
def mcnemar_test(y_true, pred_a, pred_b) -> dict     # exact when b+c<25; difference + 95% CI
def paired_ttest(acc_a, acc_b) -> dict               # only with >= 5 common seeds
def holm(pvalues) -> pd.Series
def compare_to_reference(df, reference, *, results_root, data_root, protocol, dataset,
                         mcnemar_seed=0) -> pd.DataFrame
# Writes <root>/tables/<protocol>/<dataset>/compare_<reference>.csv

# tuning.py  CLI: python -m svmscale.analysis.tuning --dataset covtype
def load_tuning(root, dataset, protocol="tuning") -> pd.DataFrame  # keeps EVERY grid point
def best_configs(df, metric="acc") -> pd.DataFrame  # best on val; ties -> faster fit; excludes
                                                    # timeouts and non-converged fits; at_edge column
def plot_heatmap(df, model) -> Figure               # C x gamma grid; plot_curve for 1-parameter grids
# Writes <root>/tables/tuning/<ds>/{best.csv, grid_<model>.csv}, <root>/figures/tuning/<ds>/tune_<model>.*
```

---

## 5. Configuration (Hydra)

```
configs/
├── config.yaml          # defaults list + top-level keys (threads_per_job, rerun, retry_timeouts, dry_run, ...)
├── paths/default.yaml   # root, data, results, checkpoints [LHT]
├── local/               # per-machine default.yaml, NOT committed; local/example.yaml to copy [LHT]
├── dataset/             # covtype.yaml, fashion_mnist.yaml, toy.yaml
├── preprocess/          # standard.yaml, none.yaml, minmax.yaml, standard_continuous.yaml (Covertype only)
├── model/               # logreg, linear_svm, rbf_svm, rff_svm, nystroem_svm, mlp
├── protocol/            # scaling, tuning, ablation, quick, smoke
└── experiment/          # <dataset>_<model>.yaml: tuned parameters
```

Minimal schema per group (checked by `config.py` at start-up):

| Group | Required keys |
|---|---|
| `dataset` | `name`, `split_type` (`known`/`random`), `split_seed`, `val_size`, `gamma`; `test_size` only for `random`; optional `gamma_status` (`default`/`tuned`), `loader_options`, `split_sha256` (reference hash of the split: `prepare --verify` and every run refuse a different one) |
| `paths` | `root`, `data`, `results`, `checkpoints` |
| `local` (optional) | `host_label`, `n_workers`; may override `paths.*` |
| `preprocess` | `name`, `steps` (list, may be empty) |
| `model` | `name`, `params_status` (`default`/`tuned`), `hparams` (dict), `steps` (list, each with `_target_`); optional `search_space`, `max_seeds` (run only the first k protocol seeds), `deterministic` (one seed at n = full pool) |
| `protocol` | `name`, `split_part` (`test` or `val`), `n_grid` (null = whole pool), `seeds`, `timeout_s` |
| top level (`config.yaml`) | `host_label`, `n_workers`, `threads_per_job` (default 1), `rerun`, `retry_timeouts`, `dry_run`, `save_predictions` |

`config_hash` = hash of what is actually fitted: the split keys of `dataset` (name, split type,
seed, sizes, loader options), the resolved `preprocess.steps` and the resolved `model.steps`.
Descriptive keys (`name`, `params_status`, `search_space`, `gamma_status`, ...) and `protocol` are
left out, so editing documentation never invalidates finished results. `dataset.gamma` reaches
the hash only through the steps of kernel models, so retuning gamma does not rerun the linear
baselines.

**Shared gamma.** Every kernel model reads `gamma: ${dataset.gamma}`. SVC, `RBFSampler` and
`Nystroem` have different default gammas, so passing it explicitly is what makes them
approximate the same kernel. The tuned value lives in `configs/dataset/<ds>.yaml` with
`gamma_status: tuned`.

**Per-machine settings [LHT].** `config.yaml` contains `- optional local: default`: Hydra loads
`configs/local/default.yaml` if the machine has one and skips it otherwise. `configs/local/` is
git-ignored except `example.yaml`:

```yaml
# @package _global_
# configs/local/example.yaml  -> copy to configs/local/default.yaml and edit
host_label: CHANGE-ME           # machine name by hardware, written to the CSV and report
n_workers: 4                    # parallel jobs suited to this machine's CPU/RAM
# paths:                        # optional, uncomment:
#   data: D:/datasets/svmscale  #   data on another drive
#   results: ${paths.root}/results   # only the machine assigned to official runs writes results/
```

```yaml
# configs/paths/default.yaml
root: ${oc.env:SVMSCALE_ROOT,.}       # working directory (repo root) unless SVMSCALE_ROOT is set
data: ${paths.root}/data
results: ${paths.root}/results_local   # SAFE default: trial runs never mix with report results
checkpoints: ${paths.root}/checkpoints
```
Worker count, paths and whether results count as official are explicit per-machine choices,
never guessed from the hostname.

Full examples of each file: [`integration_guide.md`](integration_guide.md), section 4.

---

## 6. Results storage

```
<paths.results>/              # results/ (official) or results_local/ (default), see section 5
├── <protocol>/<dataset>/<model.name>.csv                 # one row per job
├── preds/<protocol>/<dataset>/<model>_<config_hash>_n<n>_s<seed>.npy   # committed (int16, ~100 KB); McNemar
├── env/env_<hash>.json                                   # machine and environment snapshots
├── figures/<protocol>/<dataset>/
└── tables/<protocol>/<dataset>/
```
- One CSV per model, so two people running different models never conflict when merging.
- New columns are only appended at the end of the schema; `ResultStore` upgrades older files in
  place (new columns empty).
- Memory: `baseline_mem_mb` (before fit), `peak_fit_mem_mb` (peak at the end of fit, used for
  F3) and `peak_mem_mb` (whole job, including predict on the test set).
- Skip key: `key = hash(config_hash, src_hash, split_part, n_train, seed)`. Execution settings
  (`n_workers`, `threads_per_job`, `timeout_s`) are recorded per row but are not in the key;
  the analysis checks them instead (one thread setting per directory).
- Rows are appended and flushed after each job: a crash loses only the running jobs.
- **A `<protocol>/<dataset>/` directory holds results from one `host` only.** `analysis/load.py`
  raises if it finds several, because time and memory from different machines are not comparable.
- **Per-figure reproduction [fast_krr, ReHLine]:** `scripts/reproduce.ps1` (and `.sh`) runs the
  exact `svmscale.run` and `svmscale.analysis.*` commands behind the scaling results (runs,
  figures, tests against the RBF SVM and RFF). Tuning, pilot and ablation commands are written in
  their `report/*.md`. The README maps each output to its command.

---

## 7. Tests and CI

| Test | Checks |
|---|---|
| `unit/test_sampling.py` | Nested subsets; every class present; deterministic per seed |
| `unit/test_splits.py` | Test, val and pool are disjoint; re-running gives identical files (same hash) |
| `unit/test_builder.py` | `random_state` injection; `validate` catches wrong parameters, classes, extra scalers |
| `unit/test_tracking.py` | Appends with every column; correct `done_keys`; schema mismatches raise |
| `unit/test_configs.py` | **Every** file in `configs/model/` and `configs/experiment/` composes, validates and fits on toy data |
| `unit/test_jobs.py` | Job keys and order; `dry_run` table |
| `unit/test_analysis.py`, `unit/test_tuning.py` | Filtering, figures, statistical tests, hyperparameter selection |
| `integration/test_executor.py` | Fake slow models: fit timeout -> `timeout` and larger n `skipped`; predict timeout keeps `t_fit_s`; errors |
| `integration/test_run_cli.py` | The exact `python -m svmscale.run ...` command on toy data, skip on rerun, `dry_run` |

**On each machine [fast_krr]:** `pre-commit` runs `ruff check --fix` and `ruff format` on changed
files at every `git commit` and blocks the commit on errors. Install once: `pip install -e .[dev]`
then `pre-commit install`.

**CI** (`.github/workflows/ci.yml`, every PR and push to `main`, Ubuntu and Windows, about 2-3
minutes): `pip install -r requirements.txt` + `pip install -e . --no-deps` -> `ruff check .` ->
`ruff format --check .` -> `pytest`. CI runs ruff
again in case someone has not installed pre-commit.

---

## 8. Code conventions

- Python 3.10; type hints on every public function; short docstrings saying *what* and *why*.
- Custom models: the module docstring states **the formula and the source paper**, so reviewers
  can check it against the report.
- `ruff` for lint and format; line length 100.
- No `print` in library code; use `logging`. Only CLIs print.
- No hard-coded paths; every path comes from the config (`paths.data`, `paths.results`).
- No blanket `except Exception`, except in `worker.run_job` (where every failure must become a
  `status=error` row).
- Small commits in English, `feat|fix|exp|docs|test|refactor|chore: ...`.

---

## 9. Extension points (only these)

| To | Add | No changes to |
|---|---|---|
| Change parameters, record tuned values | `configs/experiment/<ds>_<model>.yaml` | Anything else |
| Add a model assembled from library classes | `configs/model/<name>.yaml` | Code |
| Add a custom model | `src/svmscale/models/<name>.py` + `configs/model/<name>.yaml` | `run.py`, `experiment/`, `tracking/` |
| Add a dataset | `data/datasets.py` (one loader function) + `configs/dataset/<name>.yaml` | The rest |

Templates for the first three are in `templates/`.

---

## 10. Planned additions

| Item | Purpose |
|---|---|
| `protocol=export` / `protocol=evaluate`, `tracking/checkpoints.py` | Evaluate models trained elsewhere (e.g. Colab) without retraining |
| `analysis/report.py` | Markdown/LaTeX tables for the report |
| Kernel-approximation commands | Kernel error vs D/m, figures F5 and F6 (experiment E2) |
