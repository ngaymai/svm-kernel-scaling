#!/usr/bin/env bash
# Final scaling benchmark of all six models on one 16 GB machine (Linux).
#
#   bash scripts/benchmark.sh                 # all models, both datasets, into results_ptl/
#   DRY_RUN=1 bash scripts/benchmark.sh       # only print the job lists
#   DATASETS=fashion_mnist bash scripts/benchmark.sh
#
# Same protocol as scripts/reproduce.sh full (protocol=scaling: n from 1k to the full pool,
# 5 seeds, 3 for the RBF SVM, 2 h limit per fit, test set), with every model taken from its tuned
# configs/experiment/<dataset>_<model>.yaml. Differences, all because of 16 GB of RAM:
#   * The heavy pairs (HEAVY) stop at n = 200k: the full pool does not fit (Covertype RFF/Nystroem
#     with D = m = 2000 measured 10.3 GiB at n = 200k; about 27 GB would be needed at 511k).
#     n <= 100k runs with 2 parallel jobs, n = 200k with 1 job at a time.
#   * Fashion-MNIST RFF/Nystroem (D = m = 4000, ~5-6 GiB per job at 50k) run 2 jobs at a time.
#   * Every other model runs 4 jobs at a time, one BLAS thread per job (as in the earlier runs).
# The runner skips finished jobs, so an interrupted benchmark can simply be restarted.
#
# Environment variables (defaults in brackets):
#   DATASETS [covtype fashion_mnist]   MODELS [logreg linear_svm rbf_svm rff_svm nystroem_svm mlp]
#   RESULTS [results_ptl]   PYTHON [python]   DRY_RUN [0]   SKIP_RUN [0] (figures and tests only)
#   HEAVY ["covtype:rff_svm covtype:nystroem_svm"]   dataset:model pairs capped at N_HIGH
#   N_LOW ["[1000,2000,5000,10000,20000,50000,100000]"]   N_HIGH ["[200000]"]
#   WORKERS_LIGHT [4]   WORKERS_MEDIUM [2]
#   INCLUDE_DEFAULT [0]  1 = also plot models without a tuned config (drawn dashed)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS="${DATASETS:-covtype fashion_mnist}"
MODELS="${MODELS:-logreg linear_svm rbf_svm rff_svm nystroem_svm mlp}"
RESULTS="${RESULTS:-results_ptl}"
PYTHON="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
HEAVY="${HEAVY:-covtype:rff_svm covtype:nystroem_svm}"
N_LOW="${N_LOW:-[1000,2000,5000,10000,20000,50000,100000]}"
N_HIGH="${N_HIGH:-[200000]}"
WORKERS_LIGHT="${WORKERS_LIGHT:-4}"
WORKERS_MEDIUM="${WORKERS_MEDIUM:-2}"

run() {
  local args=(-m svmscale.run protocol=scaling "paths.results=$RESULTS" "$@")
  [[ "$DRY_RUN" == "1" ]] && args+=(dry_run=true)
  echo; echo "==> $PYTHON ${args[*]}"
  "$PYTHON" "${args[@]}"
}

model_args() {  # tuned experiment file if it exists, else the default model config
  if [[ -f "configs/experiment/$1_$2.yaml" ]]; then echo "experiment=$1_$2"
  else echo "model=$2 dataset=$1"; echo "WARNING: no tuned config for $1/$2, using defaults" >&2; fi
}

START=$SECONDS
if [[ "${SKIP_RUN:-0}" != "1" ]]; then
  for ds in $DATASETS; do
    "$PYTHON" -m svmscale.data.prepare --dataset "$ds" --verify
    for m in $MODELS; do
      # shellcheck disable=SC2046  # model_args returns space-separated overrides
      if [[ " $HEAVY " == *" $ds:$m "* ]]; then
        run $(model_args "$ds" "$m") "protocol.n_grid=$N_LOW" "n_workers=$WORKERS_MEDIUM"
        run $(model_args "$ds" "$m") "protocol.n_grid=$N_HIGH" n_workers=1
      elif [[ "$m" == rff_svm || "$m" == nystroem_svm ]]; then
        run $(model_args "$ds" "$m") "n_workers=$WORKERS_MEDIUM"
      else
        run $(model_args "$ds" "$m") "n_workers=$WORKERS_LIGHT"
      fi
    done
  done
fi

if [[ "$DRY_RUN" != "1" ]]; then
  for ds in $DATASETS; do
    base=(--root "$RESULTS" --protocol scaling --dataset "$ds")
    [[ "${INCLUDE_DEFAULT:-0}" == "1" ]] && base+=(--include-default)
    echo; echo "==> Figures and tests: $ds"
    "$PYTHON" -m svmscale.analysis.plots "${base[@]}"
    "$PYTHON" -m svmscale.analysis.stats --reference rbf_svm "${base[@]}"
    "$PYTHON" -m svmscale.analysis.stats --reference rff_svm "${base[@]}"
  done
  echo; echo "Done in $(( (SECONDS - START) / 60 )) min."
  echo "Raw results: $RESULTS/scaling/   Figures: $RESULTS/figures/scaling/   Tables: $RESULTS/tables/scaling/"
fi
