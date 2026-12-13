# Reproducibility check on a clean checkout

Can someone who clones the repository reproduce the committed results? Checked on
2026-12-13 from a fresh clone of `main` at commit `6f13ba6`, in a new folder with a new
virtual environment and no data, results or local config.

## Setup

| Item | Setting |
|---|---|
| Source | `git clone https://github.com/ngaymai/svm-kernel-scaling.git` (commit `6f13ba6`) |
| Environment | New venv, Python 3.10.11; `pip install -r requirements.txt` then `pip install -e .[dev]` (scikit-learn 1.7.2) |
| Machine | `laptop-i7-9750h` (Windows 11). No `configs/local/default.yaml`: every setting is the repository default |
| CI | The same commit passes on GitHub Actions (Ubuntu and Windows) |

## Steps and results

| Step | Command | Result |
|---|---|---|
| 1. Lint and tests | `ruff check .`, `ruff format --check .`, `pytest` | Clean; 188 tests passed |
| 2. Data | `python -m svmscale.data.prepare --verify` | Covertype and Fashion-MNIST downloaded and split in about 3 min (390 MB). Both splits are **identical to the committed `split_sha256`** |
| 3. Trial run | `.\scripts\reproduce.ps1 -Mode quick` | All 12 dataset × model combinations ran (24 jobs, all `ok`) and the figures and tests were written to `results_local/`, in 3.5 min |
| 4. Report figures and tables | `.\scripts\reproduce.ps1 -Mode full -SkipRun` (rebuilds every figure and test from the committed CSVs) | **Identical numbers**: the 6 regenerated CSV tables differ from the committed ones only in line endings (Windows CRLF; git stores LF). All PNGs are byte-identical; the 14 PDFs differ only in their `/CreationDate` timestamp |
| 5. Job keys | `python -m svmscale.run <experiment> dry_run=true` for all 12 combinations (on the main checkout) | Every combination reports **0 jobs to run**: the committed configs and code map exactly onto the committed results |

## What was not re-run

The full experiments (`-Mode full` without `-SkipRun`) take about 6 hours of computing per
machine and were not repeated. Re-running them would reproduce accuracies (fixed splits, seeds
and configs), but not timings: fit times depend on the machine and on the number of parallel
jobs, which is why every figure holds results from one machine only.

## Conclusion

A clean checkout installs, passes its tests, rebuilds byte-identical data splits and regenerates
every committed figure and table with identical numbers, using only the commands in the README.
